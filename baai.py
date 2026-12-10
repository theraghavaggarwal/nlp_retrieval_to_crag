import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


class BAAIMatcher:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", use_query_instruction=True):
        self.model_name = model_name
        self.use_query_instruction = use_query_instruction
        self.query_instruction = "Represent this sentence for searching relevant passages: "
        self.device =  "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading BAAI BGE model '{self.model_name}' on {self.device}...")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.reference_df = None
        self.corpus_embeddings = None

    def fit(self, reference_df):
        """
        Pre-computes and normalizes embeddings for all reference sentences.
        """
        self.reference_df = reference_df.copy()
        sentences = self.reference_df["sentence"].tolist()

        t0 = time.time()
        self.corpus_embeddings = self.model.encode(
            sentences,
            batch_size=32,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True
        )
        elapsed_ms = (time.time() - t0) * 1000
        print(f"BAAI pre-computed {len(sentences)} sentence embeddings in {elapsed_ms:.2f} ms")
        return elapsed_ms

    def match(self, queries, top_k=5):
        """
        Matches a list of queries against the corpus embeddings using cosine similarity.
        """
        if self.corpus_embeddings is None:
            raise ValueError("Corpus not fitted. Call fit() first.")

        if self.use_query_instruction:
            formatted_queries = [self.query_instruction + q for q in queries]
        else:
            formatted_queries = queries

        t0 = time.time()
        query_embeddings = self.model.encode(
            formatted_queries,
            batch_size=32,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True
        )

        # Dot product of normalized vectors = Cosine similarity
        similarity_matrix = torch.mm(query_embeddings, self.corpus_embeddings.T).cpu().numpy()
        total_time_ms = (time.time() - t0) * 1000
        avg_latency = total_time_ms / len(queries)

        results = []
        for i, query in enumerate(queries):
            scores = similarity_matrix[i]
            top_indices = np.argsort(scores)[::-1][:top_k]

            matches = []
            for rank, idx in enumerate(top_indices, 1):
                row = self.reference_df.iloc[idx]
                matches.append({
                    "rank": rank,
                    "sentence_id": row["sentence_id"],
                    "sentence": row["sentence"],
                    "score": float(scores[idx])
                })
            results.append({"query": query, "matches": matches})

        return results, avg_latency


def main():
    print("=" * 75)
    print("RUNNING BAAI BGE SENTENCE MATCHING (BAAI/bge-small-en-v1.5)")
    print("=" * 75)

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")
    gt_df = pd.read_csv("ground_truth.csv")
    queries = query_df["query"].tolist()

    matcher = BAAIMatcher()
    embed_time = matcher.fit(ref_df)
    results, latency = matcher.match(queries, top_k=5)

    from compare import compute_metrics
    metrics = compute_metrics(results, gt_df)

    print(f"Corpus Embedding Time: {embed_time:.2f} ms")
    print(f"Average Query Latency: {latency:.4f} ms/query\n")
    print("BAAI BGE Evaluation on 20 Queries vs. 100 Reference Sentences:")
    print(f"  Hit@1 : {metrics['Hit@1']}%")
    print(f"  Hit@3 : {metrics['Hit@3']}%")
    print(f"  Hit@5 : {metrics['Hit@5']}%")
    print(f"  MRR   : {metrics['MRR']:.4f}\n")

    flat_results = []
    for r in results:
        query = r["query"]
        for m in r["matches"]:
            flat_results.append({
                "query": query,
                "rank": m["rank"],
                "sentence_id": m["sentence_id"],
                "sentence": m["sentence"],
                "score": round(m["score"], 4)
            })

    os.makedirs("result_csv", exist_ok=True)
    out_path = os.path.join("result_csv", "baai_results.csv")
    pd.DataFrame(flat_results).to_csv(out_path, index=False)
    print(f"[+] Saved BAAI predictions to '{out_path}'")


if __name__ == "__main__":
    main()
