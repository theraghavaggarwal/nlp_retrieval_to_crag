"""
=============================================================================
BM25 (Best Matching 25 / Okapi BM25) Sentence Matching
=============================================================================
Technique:
  - Probabilistic retrieval function based on document length normalization
    and non-linear term frequency saturation.
  - Parameters:
      k1 = 1.5 (controls term frequency saturation limit)
      b  = 0.75 (controls degree of document length penalization)

Strengths:
  - Gold standard for lexical search and search engines (Elasticsearch / Lucene).
  - Handles variations in document length much better than raw TF-IDF.

Limitations:
  - Purely lexical: unable to capture synonyms, morphological shifts, or deep semantics.
  - Returns 0 for queries with no exact token overlap.
=============================================================================
"""

import os
import pandas as pd
import numpy as np
import re
import time
from rank_bm25 import BM25Okapi

class BM25Matcher:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.reference_df = None
        self.bm25 = None
        self.stop_words = {
            "the", "is", "a", "an", "and", "or", "to",
            "of", "in", "on", "at", "for", "it", "i",
            "am", "are", "was", "were", "my", "me"
        }

    def tokenize(self, text):
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9]+\b", text)
        return [w for w in tokens if w not in self.stop_words]

    def fit(self, reference_df):
        self.reference_df = reference_df
        sentences = reference_df["sentence"].tolist()
        t0 = time.time()
        tokenized_corpus = [self.tokenize(s) for s in sentences]
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        return (time.time() - t0) * 1000

    def match(self, queries, top_k=5):
        t0 = time.time()
        results = []
        for query in queries:
            tokenized_query = self.tokenize(query)
            scores = np.array(self.bm25.get_scores(tokenized_query))
            top_indices = scores.argsort()[::-1][:top_k]
            ranked = []
            for rank, idx in enumerate(top_indices, 1):
                ranked.append({
                    "rank": rank,
                    "sentence_id": self.reference_df.iloc[idx]["sentence_id"],
                    "sentence": self.reference_df.iloc[idx]["sentence"],
                    "score": float(scores[idx])
                })
            results.append({
                "query": query,
                "matches": ranked,
                "all_scores": scores
            })
        latency = ((time.time() - t0) * 1000) / len(queries)
        return results, latency

def main():
    print("=" * 70)
    print("RUNNING BM25 (OKAPI BM25) SENTENCE MATCHING")
    print("=" * 70)

    # Load data
    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    matcher = BM25Matcher()
    idx_time = matcher.fit(ref_df)
    results, latency = matcher.match(query_df["query"].tolist(), top_k=5)

    print(f"Indexing Time: {idx_time:.2f} ms")
    print(f"Average Query Latency: {latency:.4f} ms/query\n")

    flat_results = []
    for r in results:
        query = r["query"]
        print(f"\nQuery: {query}")
        print("-" * 60)
        has_match = False
        for m in r["matches"]:
            if m["score"] > 0:
                has_match = True
                print(f"  [{m['rank']}] {m['sentence_id']} | Score: {m['score']:.4f} | {m['sentence']}")
                flat_results.append({
                    "query": query,
                    "rank": m["rank"],
                    "sentence_id": m["sentence_id"],
                    "sentence": m["sentence"],
                    "score": round(m["score"], 4)
                })
        if not has_match:
            print("  [!] No lexical match found (Score: 0.0000)")
            flat_results.append({
                "query": query,
                "rank": 1,
                "sentence_id": "None",
                "sentence": "No lexical match found",
                "score": 0.0
            })

    # Save to CSV in result_csv folder
    os.makedirs("result_csv", exist_ok=True)
    out_path = os.path.join("result_csv", "bm25_results.csv")
    out_df = pd.DataFrame(flat_results)
    out_df.to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"BM25 results saved to '{out_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()
