

import os
import re
import json
import time
import requests

# -------------------------------------------------
# Config
# -------------------------------------------------
OUTPUT_DIR = os.path.join("data", "raw_wiki")
META_DIR   = os.path.join(OUTPUT_DIR, "metadata")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(META_DIR,   exist_ok=True)

# Wikipedia REST API endpoint
WIKI_API = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": "NLPResearchBot/1.0 (sentence-matching-nlp research project)",
    "Accept":     "application/json",
}

# -------------------------------------------------
# Articles to download (title: safe filename stem)
# -------------------------------------------------
ARTICLES = {
    "Artificial intelligence":       "artificial_intelligence",
    "Quantum computing":             "quantum_computing",
    "Climate change":                "climate_change",
    "Solar System":                  "solar_system",
    "Machine learning":              "machine_learning",
    "Natural language processing":   "natural_language_processing",
    "Renewable energy":              "renewable_energy",
    "Human brain":                   "human_brain",
    "History of the Internet":       "history_of_internet",
    "DNA":                           "dna",
}


def clean_text(raw: str) -> str:
    """Remove wiki markup remnants and tidy up the plain text."""
    # Remove == Section == headers artifacts
    raw = re.sub(r"={2,}[^=]+=+", "", raw)
    # Collapse multiple blank lines to max 2
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def fetch_article(title: str) -> dict | None:
    """Fetch article text via the MediaWiki API (extracts, plain text)."""
    params = {
        "action":       "query",
        "format":       "json",
        "titles":       title,
        "prop":         "extracts|info",
        "explaintext":  True,       # plain text, no HTML
        "exsectionformat": "plain",
        "inprop":       "url",
        "redirects":    1,
    }
    try:
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        pages = data.get("query", {}).get("pages", {})
        page  = next(iter(pages.values()))

        if "missing" in page:
            print(f"  [✖] Page not found on Wikipedia: '{title}'")
            return None

        content = clean_text(page.get("extract", ""))
        url     = page.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")

        # Grab first paragraph as summary (up to first blank line)
        summary = content.split("\n\n")[0] if "\n\n" in content else content[:500]

        return {
            "title":   page.get("title", title),
            "url":     url,
            "summary": summary,
            "content": content,
        }

    except requests.exceptions.RequestException as e:
        print(f"  [✖] Network error fetching '{title}': {e}")
        return None
    except Exception as e:
        print(f"  [✖] Unexpected error for '{title}': {e}")
        return None


def save_article(stem: str, data: dict) -> tuple[str, str]:
    """Saves article text and metadata JSON, returns (txt_path, meta_path)."""
    txt_path  = os.path.join(OUTPUT_DIR, f"{stem}.txt")
    meta_path = os.path.join(META_DIR,   f"{stem}.json")

    # Save clean text
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"Title: {data['title']}\n")
        f.write(f"Source: {data['url']}\n")
        f.write("=" * 70 + "\n\n")
        f.write(data["content"])

    # Save metadata JSON
    meta = {
        "title":        data["title"],
        "url":          data["url"],
        "summary":      data["summary"],
        "char_count":   len(data["content"]),
        "word_count":   len(data["content"].split()),
        "saved_as":     f"{stem}.txt",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return txt_path, meta_path


def main():
    print("=" * 70)
    print("WIKIPEDIA ARTICLE INGESTION")
    print(f"Output directory : {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 70)

    summary_rows = []
    total_start  = time.time()

    for title, stem in ARTICLES.items():
        txt_path = os.path.join(OUTPUT_DIR, f"{stem}.txt")

        # Skip if already downloaded
        if os.path.exists(txt_path):
            size_kb = os.path.getsize(txt_path) / 1024
            print(f"  [SKIP] '{title}' already exists ({size_kb:.1f} KB)")
            summary_rows.append({"title": title, "file": f"{stem}.txt",
                                  "status": "skipped", "size_kb": round(size_kb, 1)})
            continue

        print(f"\n  [↓] Downloading '{title}' ...")
        t0   = time.time()
        data = fetch_article(title)

        if data is None:
            summary_rows.append({"title": title, "file": f"{stem}.txt",
                                  "status": "FAILED", "size_kb": 0})
            continue

        txt_path, meta_path = save_article(stem, data)
        elapsed   = time.time() - t0
        size_kb   = os.path.getsize(txt_path) / 1024
        word_cnt  = len(data["content"].split())

        print(f"     ✔  Saved  → {txt_path}  ({size_kb:.1f} KB | {word_cnt:,} words | {elapsed:.1f}s)")
        print(f"     📋 Meta   → {meta_path}")

        summary_rows.append({
            "title":    data["title"],
            "file":     f"{stem}.txt",
            "status":   "downloaded",
            "size_kb":  round(size_kb, 1),
            "words":    word_cnt,
        })

        # Be polite to the Wikipedia API
        time.sleep(1.0)

    # -------------------------------------------------
    # Print final summary table
    # -------------------------------------------------
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print("DOWNLOAD SUMMARY")
    print("=" * 70)
    print(f"{'Title':<45} {'File':<35} {'Status':<12} {'KB':>6} {'Words':>8}")
    print("-" * 70)
    total_kb    = 0
    total_words = 0
    for r in summary_rows:
        kb    = r.get("size_kb", 0)
        words = r.get("words", 0)
        total_kb    += kb
        total_words += words
        print(f"  {r['title']:<43} {r['file']:<35} {r['status']:<12} {kb:>6.1f} {words:>8,}")
    print("-" * 70)
    print(f"  {'TOTAL':<43} {'':<35} {'':<12} {total_kb:>6.1f} {total_words:>8,}")
    print(f"\nAll files saved in : {os.path.abspath(OUTPUT_DIR)}")
    print(f"Total time         : {total_elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
