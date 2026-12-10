import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util

class SBERTMatcher:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        print(f"Loading SentenceTransformer '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        self.reference_df = None
        self.reference_embeddings = None

    def fit(self, reference_df):
        self.reference_df = reference_df
        sentences = reference_df["sentence"].tolist()
        t0 = time.time()
        self.reference_embeddings = self.model.encode(
            sentences,
            convert_to_tensor=True,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return (time.time() - t0) * 1000

    def match(self, queries, top_k=5):
        t0 = time.time()
        query_embeddings = self.model.encode(
            queries,
            convert_to_tensor=True,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        # Dot product of normalized embeddings = cosine similarity
        cos_scores = util.cos_sim(query_embeddings, self.reference_embeddings).cpu().numpy()
        latency = ((time.time() - t0) * 1000) / len(queries)

        results = []
        for i, query in enumerate(queries):
            scores = cos_scores[i]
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
    print("RUNNING SENTENCE-TRANSFORMERS (SBERT: all-MiniLM-L6-v2) MATCHING")
    print("=" * 70)

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    matcher = SBERTMatcher()
    embed_time = matcher.fit(ref_df)
    results, latency = matcher.match(query_df["query"].tolist(), top_k=5)

    print(f"Corpus Encoding Time: {embed_time:.2f} ms")
    print(f"Average Query Latency: {latency:.4f} ms/query\n")

    flat_results = []
    for r in results:
        query = r["query"]
        print(f"\nQuery: {query}")
        print("-" * 60)
        for m in r["matches"]:
            print(f"  [{m['rank']}] {m['sentence_id']} | Score: {m['score']:.4f} | {m['sentence']}")
            flat_results.append({
                "query": query,
                "rank": m["rank"],
                "sentence_id": m["sentence_id"],
                "sentence": m["sentence"],
                "score": round(m["score"], 4)
            })

    os.makedirs("result_csv", exist_ok=True)
    out_path = os.path.join("result_csv", "sbert_results.csv")
    out_df = pd.DataFrame(flat_results)
    out_df.to_csv(out_path, index=False)
    print(f"\n[+] SBERT results saved to '{out_path}'")
   

if __name__ == "__main__":
    main()

