import os
import pandas as pd
import numpy as np
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class TFIDFMatcher:
    def __init__(self, stop_words="english", ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            stop_words=stop_words,
            ngram_range=ngram_range,
            sublinear_tf=True
        )
        self.reference_df = None
        self.reference_vectors = None

    def fit(self, reference_df):
        self.reference_df = reference_df
        sentences = reference_df["sentence"].tolist()
        t0 = time.time()
        self.reference_vectors = self.vectorizer.fit_transform(sentences)
        return (time.time() - t0) * 1000

    def match(self, queries, top_k=5):
        t0 = time.time()
        query_vectors = self.vectorizer.transform(queries)
        similarity_matrix = cosine_similarity(query_vectors, self.reference_vectors)
        latency = ((time.time() - t0) * 1000) / len(queries)

        results = []
        for i, query in enumerate(queries):
            scores = similarity_matrix[i]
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
        return results, latency

def main():
    print("=" * 70)
    print("RUNNING TF-IDF SENTENCE MATCHING")
    print("=" * 70)

    # Load data
    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    matcher = TFIDFMatcher()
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
    out_path = os.path.join("result_csv", "tfidf_results.csv")
    out_df = pd.DataFrame(flat_results)
    out_df.to_csv(out_path, index=False)
    print(f"\n[+] TF-IDF results saved to '{out_path}'")
    

if __name__ == "__main__":
    main()

