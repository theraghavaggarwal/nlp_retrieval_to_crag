
import os
import re
import json
import time
import numpy as np
import pandas as pd

# -------------------------------------------------
# Config
# -------------------------------------------------
RAW_WIKI_DIR = os.path.join("data", "raw_wiki")
CHUNKS_DIR   = os.path.join("data", "chunks")
os.makedirs(CHUNKS_DIR, exist_ok=True)

STRATEGIES = ["fixed_overlap", "sentence_window", "recursive", "semantic"]

# Article files to process
ARTICLE_FILES = [f for f in os.listdir(RAW_WIKI_DIR)
                 if f.endswith(".txt") and os.path.isfile(os.path.join(RAW_WIKI_DIR, f))]


# =============================================================================
# HELPER: load & clean article text
# =============================================================================
def load_article(filepath: str) -> tuple[str, str, str]:
    """Returns (title, source_url, clean_body_text)."""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    title  = lines[0].replace("Title: ", "").strip() if lines else ""
    source = lines[1].replace("Source: ", "").strip() if len(lines) > 1 else ""
    # Skip first 4 header lines (Title, Source, ===, blank)
    body   = "".join(lines[4:]).strip()
    return title, source, body


# =============================================================================
# STRATEGY 1: Fixed-Size Overlap
# =============================================================================
def chunk_fixed_overlap(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    Split text into fixed-size character windows with overlap.
    Tries to break at the nearest sentence boundary within the last 80 chars.
    Always guarantees forward progress to prevent infinite loops.
    """
    chunks = []
    start  = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)

        # Try to snap end to nearest sentence boundary.
        # Only search AFTER start + overlap so snapping never puts end behind next start.
        snap_start = max(start + overlap + 1, end - 80)
        if end < length and snap_start < end:
            snap_region = text[snap_start: end]
            last_period = snap_region.rfind(". ")
            if last_period != -1:
                end = snap_start + last_period + 2  # include the ". "

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        next_start = end - overlap
        # Guarantee we always advance forward — never revisit same position
        if next_start <= start:
            next_start = start + max(1, chunk_size - overlap)
        start = next_start

    return chunks


# =============================================================================
# STRATEGY 2: Sentence-Window Chunking
# =============================================================================
def split_sentences(text: str) -> list[str]:
    """Simple sentence splitter on '. ', '? ', '! '."""
    sents = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sents if len(s.strip()) > 20]


def chunk_sentence_window(text: str, window: int = 5, stride: int = 2) -> list[str]:
    """
    Groups sentences into windows of `window` sentences.
    Advances by `stride` sentences to create overlapping chunks.
    """
    sentences = split_sentences(text)
    chunks    = []

    for i in range(0, len(sentences), stride):
        window_sents = sentences[i: i + window]
        chunk        = " ".join(window_sents).strip()
        if len(chunk) > 50:  # skip tiny chunks
            chunks.append(chunk)

    return chunks


# =============================================================================
# STRATEGY 3: Recursive Character Splitting
# =============================================================================
def chunk_recursive(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    """
    Hierarchically splits text using paragraph → sentence → word separators.
    Mimics LangChain's RecursiveCharacterTextSplitter logic.
    """
    separators = ["\n\n", "\n", ". ", "? ", "! ", " "]

    def _split(text: str, seps: list[str]) -> list[str]:
        if not seps or len(text) <= chunk_size:
            return [text] if text.strip() else []

        sep   = seps[0]
        parts = text.split(sep)
        result = []
        buffer = ""

        for part in parts:
            if not part.strip():
                continue
            candidate = (buffer + sep + part).strip() if buffer else part.strip()
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    result.append(buffer)
                # If part itself is too long, recurse with next separator
                if len(part) > chunk_size:
                    result.extend(_split(part, seps[1:]))
                    buffer = ""
                else:
                    buffer = part.strip()

        if buffer:
            result.append(buffer)

        return result

    raw_chunks = _split(text, separators)

    # Add overlap: stitch tail of previous chunk onto head of next
    if overlap == 0 or len(raw_chunks) <= 1:
        return raw_chunks

    final = [raw_chunks[0]]
    for i in range(1, len(raw_chunks)):
        prev_tail = raw_chunks[i - 1][-overlap:]
        final.append(prev_tail + " " + raw_chunks[i])

    return final


# =============================================================================
# STRATEGY 4: Semantic Chunking (MiniLM cosine-distance split)
# =============================================================================
_sbert_model = None

def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        import os as _os
        _os.environ["HF_HUB_OFFLINE"] = "1"
        from sentence_transformers import SentenceTransformer
        print("  [SEM] Loading all-MiniLM-L6-v2 for semantic chunking...")
        _sbert_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _sbert_model


def chunk_semantic(text: str, threshold: float = 0.35, min_chunk_size: int = 3,
                   max_chunk_size: int = 10) -> list[str]:
    """
    Splits text at points where cosine distance between adjacent sentence
    embeddings exceeds `threshold` (indicating a topic shift).

    min_chunk_size / max_chunk_size are in sentences.
    """
    model     = _get_sbert()
    sentences = split_sentences(text)

    if len(sentences) < 4:
        return [" ".join(sentences)]

    # Encode all sentences at once
    embeddings = model.encode(sentences, batch_size=64, show_progress_bar=False,
                               normalize_embeddings=True)

    # Cosine similarity between consecutive sentences
    # (since embeddings are L2-normalized, dot product = cosine similarity)
    sim_scores = [float(np.dot(embeddings[i], embeddings[i + 1]))
                  for i in range(len(embeddings) - 1)]

    # Identify split points where similarity drops (topic shift)
    chunks       = []
    current      = [sentences[0]]

    for i, score in enumerate(sim_scores):
        next_sent = sentences[i + 1]
        is_break  = (score < (1.0 - threshold)) and (len(current) >= min_chunk_size)
        force_break = len(current) >= max_chunk_size

        if is_break or force_break:
            chunks.append(" ".join(current))
            current = [next_sent]
        else:
            current.append(next_sent)

    if current:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c.strip()) > 40]


# =============================================================================
# CORE: Process one article through all strategies
# =============================================================================
def process_article(filepath: str) -> list[dict]:
    """Runs all 4 chunking strategies on a single article, saves JSONs, returns stats."""
    stem  = os.path.splitext(os.path.basename(filepath))[0]
    title, source, body = load_article(filepath)

    print(f"\n  Article: {title}  ({len(body):,} chars | {len(body.split()):,} words)")

    all_stats = []

    strategy_fns = {
        "fixed_overlap":    lambda t: chunk_fixed_overlap(t, chunk_size=500, overlap=100),
        "sentence_window":  lambda t: chunk_sentence_window(t, window=5, stride=2),
        "recursive":        lambda t: chunk_recursive(t, chunk_size=600, overlap=80),
        "semantic":         lambda t: chunk_semantic(t, threshold=0.35),
    }

    for strategy, fn in strategy_fns.items():
        out_dir = os.path.join(CHUNKS_DIR, strategy)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{stem}.json")

        t0     = time.time()
        chunks = fn(body)
        elapsed = (time.time() - t0) * 1000

        # Build chunk records
        records = []
        for idx, chunk_text in enumerate(chunks):
            records.append({
                "chunk_id":    f"{stem}__{strategy}__{idx:04d}",
                "article":     title,
                "source":      source,
                "strategy":    strategy,
                "chunk_index": idx,
                "text":        chunk_text,
                "char_count":  len(chunk_text),
                "word_count":  len(chunk_text.split()),
            })

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        # Stats
        char_lens  = [len(c) for c in chunks]
        word_lens  = [len(c.split()) for c in chunks]
        avg_chars  = int(np.mean(char_lens)) if char_lens else 0
        avg_words  = int(np.mean(word_lens)) if word_lens else 0
        min_words  = int(np.min(word_lens))  if word_lens else 0
        max_words  = int(np.max(word_lens))  if word_lens else 0

        print(f"    [{strategy:<18}] {len(chunks):>4} chunks | "
              f"avg {avg_words:>4} words ({min_words}-{max_words}) | {elapsed:.0f}ms → {out_path}")

        all_stats.append({
            "article":        title,
            "stem":           stem,
            "strategy":       strategy,
            "num_chunks":     len(chunks),
            "avg_chars":      avg_chars,
            "avg_words":      avg_words,
            "min_words":      min_words,
            "max_words":      max_words,
            "elapsed_ms":     round(elapsed, 1),
            "saved_to":       out_path,
        })

    return all_stats


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 70)
    print("CHUNKING STRATEGY BENCHMARK")
    print(f"Input  : {os.path.abspath(RAW_WIKI_DIR)}")
    print(f"Output : {os.path.abspath(CHUNKS_DIR)}")
    print(f"Articles found : {len(ARTICLE_FILES)}")
    print("=" * 70)

    all_stats = []
    total_t0  = time.time()

    for filename in sorted(ARTICLE_FILES):
        filepath   = os.path.join(RAW_WIKI_DIR, filename)
        stats      = process_article(filepath)
        all_stats.extend(stats)

    # Save comparison CSV
    df          = pd.DataFrame(all_stats)
    report_path = os.path.join(CHUNKS_DIR, "chunking_comparison.csv")
    df.to_csv(report_path, index=False)

    # Print overall summary table
    print("\n" + "=" * 70)
    print("STRATEGY SUMMARY (averaged across all articles)")
    print("=" * 70)
    summary = (df.groupby("strategy")
                 .agg(total_chunks=("num_chunks",  "sum"),
                      avg_words    =("avg_words",   "mean"),
                      min_words    =("min_words",   "min"),
                      max_words    =("max_words",   "max"),
                      avg_ms       =("elapsed_ms",  "mean"))
                 .round(1)
                 .reset_index())

    print(f"\n  {'Strategy':<20} {'Total Chunks':>13} {'Avg Words/Chunk':>16} "
          f"{'Min Words':>10} {'Max Words':>10} {'Avg ms/article':>15}")
    print("  " + "-" * 85)
    for _, row in summary.iterrows():
        print(f"  {row['strategy']:<20} {int(row['total_chunks']):>13,} "
              f"{row['avg_words']:>16.0f} {int(row['min_words']):>10} "
              f"{int(row['max_words']):>10} {row['avg_ms']:>15.1f}")

    total_elapsed = time.time() - total_t0
    print(f"\n  Comparison report : {os.path.abspath(report_path)}")
    print(f"  Total time        : {total_elapsed:.1f}s")
    print("=" * 70)
    print("\nNext step: hybrid_retriever.py — index all chunks and run BM25 + MiniLM + RRF")


if __name__ == "__main__":
    main()
