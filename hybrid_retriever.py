
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import glob
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


STOP_WORDS = {
    "the", "is", "a", "an", "and", "or", "to", "of", "in", "on", "at",
    "for", "it", "i", "am", "are", "was", "were", "my", "me", "that",
    "this", "with", "as", "by", "from", "be", "has", "have", "had"
}


def tokenize_bm25(text: str) -> list[str]:
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    filtered = [w for w in tokens if w not in STOP_WORDS]
    return filtered if filtered else tokens


class HybridRetriever:
    """
    Indexes a chunked corpus using TF-IDF, BM25, and MiniLM-L6-v2,
    and performs Reciprocal Rank Fusion (RRF) hybrid retrieval.
    """

    def __init__(self, strategy: str = "recursive", chunks_root: str = os.path.join("data", "chunks")):
        self.strategy = strategy
        self.strategy_dir = os.path.join(chunks_root, strategy)
        if not os.path.exists(self.strategy_dir):
            raise FileNotFoundError(f"Chunk directory not found: {self.strategy_dir}")

        self.chunks = self._load_chunks()
        self.texts = [c["text"] for c in self.chunks]

        # Retrieval indices
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.bm25 = None
        self.dense_model = None
        self.dense_embeddings = None

        self._build_indices()

    def _load_chunks(self) -> list[dict]:
        all_chunks = []
        json_files = sorted(glob.glob(os.path.join(self.strategy_dir, "*.json")))
        for jf in json_files:
            with open(jf, "r", encoding="utf-8") as f:
                all_chunks.extend(json.load(f))
        return all_chunks

    def _build_indices(self):
        t0 = time.time()
        print(f"[HybridRetriever:{self.strategy}] Indexing {len(self.chunks)} chunks...")

        # 1. TF-IDF Index
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.texts)

        # 2. BM25 Index
        tokenized_corpus = [tokenize_bm25(t) for t in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)

        # 3. Dense MiniLM-L6-v2 Index (with disk cache)
        self.dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        cache_path = os.path.join(self.strategy_dir, "minilm_embeddings.npy")
        if os.path.exists(cache_path):
            cached = np.load(cache_path)
            if len(cached) == len(self.texts):
                self.dense_embeddings = cached
                print(f"  -> Loaded cached MiniLM embeddings ({cached.shape}) in {(time.time() - t0):.2f}s")
                return

        self.dense_embeddings = self.dense_model.encode(
            self.texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        np.save(cache_path, self.dense_embeddings)
        print(f"  -> Built & cached TF-IDF + BM25 + MiniLM indices in {(time.time() - t0):.2f}s")

    def retrieve_tfidf(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_vec = self.tfidf_vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_idx if scores[idx] > 0]

    def retrieve_bm25(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_tokens = tokenize_bm25(query)
        scores = self.bm25.get_scores(q_tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_idx if scores[idx] > 0]

    def retrieve_dense(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_emb = self.dense_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = np.dot(self.dense_embeddings, q_emb)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_idx]

    def retrieve_hybrid(
        self,
        queries: str | list[str],
        top_k: int = 15,
        mode: str = "full",
        rrf_k: int = 60,
        weights: dict | None = None
    ) -> list[dict]:
        """
        Performs Reciprocal Rank Fusion (RRF) across one or more queries (for query expansion).
        modes:
          - 'lexical': TF-IDF + BM25 only
          - 'dense':   MiniLM-L6-v2 only
          - 'full':    TF-IDF + BM25 + MiniLM-L6-v2 (default)
        """
        if isinstance(queries, str):
            queries = [queries]

        if weights is None:
            weights = {"tfidf": 0.8, "bm25": 1.0, "dense": 1.5}

        rrf_scores = {}
        signal_ranks = {}

        fetch_k = max(top_k * 2, 30)

        for q in queries:
            runs = {}
            if mode in ("lexical", "full"):
                runs["tfidf"] = self.retrieve_tfidf(q, top_k=fetch_k)
                runs["bm25"] = self.retrieve_bm25(q, top_k=fetch_k)
            if mode in ("dense", "full"):
                runs["dense"] = self.retrieve_dense(q, top_k=fetch_k)

            for signal_name, ranked_list in runs.items():
                w = weights.get(signal_name, 1.0)
                for rank, (doc_idx, raw_score) in enumerate(ranked_list, start=1):
                    rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (w / (rrf_k + rank))
                    if doc_idx not in signal_ranks:
                        signal_ranks[doc_idx] = {}
                    # Keep best rank seen across expanded queries
                    prev = signal_ranks[doc_idx].get(signal_name)
                    if prev is None or rank < prev:
                        signal_ranks[doc_idx][signal_name] = rank

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for rank, (doc_idx, score) in enumerate(sorted_docs, start=1):
            chunk = dict(self.chunks[doc_idx])
            chunk["hybrid_rank"] = rank
            chunk["rrf_score"] = round(score, 5)
            chunk["signal_ranks"] = signal_ranks.get(doc_idx, {})
            results.append(chunk)

        return results


class CrossEncoderReranker:
    """
    Stage-2 Reranker using cross-encoder/ms-marco-MiniLM-L-6-v2.
    Scores (query, chunk_text) jointly using full cross-attention.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print(f"[Reranker] Loading Cross-Encoder '{model_name}'...")
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_n: int = 4) -> list[dict]:
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        logits = self.model.predict(pairs, show_progress_bar=False)

        reranked = []
        for cand, logit in zip(candidates, logits):
            item = dict(cand)
            item["rerank_logit"] = round(float(logit), 4)
            # Sigmoid confidence score
            item["rerank_score"] = round(float(1.0 / (1.0 + np.exp(-logit))), 4)
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_logit"], reverse=True)
        for idx, item in enumerate(reranked[:top_n], start=1):
            item["final_rank"] = idx

        return reranked[:top_n]


def main():
    print("=" * 80)
    print("HYBRID RETRIEVAL (TF-IDF + BM25 + MiniLM-L6-v2) + CROSS-ENCODER RERANKER DEMO")
    print("=" * 80)

    retriever = HybridRetriever(strategy="recursive")
    reranker = CrossEncoderReranker()

    test_queries = [
        "How do greenhouse gases trap heat in the atmosphere?",
        "What is the difference between a classical bit and a qubit?",
        "How did ARPANET contribute to the early history of the Internet?",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        print("-" * 80)
        t0 = time.time()
        hybrid_hits = retriever.retrieve_hybrid(q, top_k=15, mode="full")
        t_ret = (time.time() - t0) * 1000

        t1 = time.time()
        top_reranked = reranker.rerank(q, hybrid_hits, top_n=3)
        t_rer = (time.time() - t1) * 1000

        print(f"  Retrieval (15 candidates): {t_ret:.1f}ms | Reranking: {t_rer:.1f}ms")
        for r in top_reranked:
            snippet = r["text"][:160].replace("\n", " ")
            print(f"  [{r['final_rank']}] Article: {r['article']} | Rerank: {r['rerank_score']:.4f} "
                  f"| RRF: {r['rrf_score']:.4f} (signals={r['signal_ranks']})")
            print(f"      \"{snippet}...\"")


if __name__ == "__main__":
    main()
