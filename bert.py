import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

class BERTMatcher:
    def __init__(self, model_name="bert-base-uncased", pooling="mean", batch_size=32):
        self.model_name = model_name
        self.pooling = pooling
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading BERT model '{model_name}' on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

        self.reference_df = None
        self.reference_vectors = None

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0] # First element contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def encode(self, texts):
        all_embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i : i + self.batch_size]
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**encoded)

                if self.pooling == "mean":
                    pooled = self._mean_pooling(outputs, encoded["attention_mask"])
                elif self.pooling == "cls":
                    pooled = outputs[0][:, 0, :]  # CLS token
                else:
                    raise ValueError(f"Unknown pooling method: {self.pooling}")

                # L2 normalize embeddings for standard cosine distance
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                all_embeddings.append(normed.cpu().numpy())

        return np.vstack(all_embeddings)

    def fit(self, reference_df):
        self.reference_df = reference_df
        sentences = reference_df["sentence"].tolist()
        t0 = time.time()
        self.reference_vectors = self.encode(sentences)
        return (time.time() - t0) * 1000

    def match(self, queries, top_k=5):
        t0 = time.time()
        query_vectors = self.encode(queries)
        sim_matrix = cosine_similarity(query_vectors, self.reference_vectors)
        latency = ((time.time() - t0) * 1000) / len(queries)

        results = []
        for i, query in enumerate(queries):
            scores = sim_matrix[i]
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
    print("RUNNING BERT (bert-base-uncased with Mean Pooling) SENTENCE MATCHING")
    print("=" * 70)

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    matcher = BERTMatcher(model_name="bert-base-uncased", pooling="mean")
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
    out_path = os.path.join("result_csv", "bert_results.csv")
    out_df = pd.DataFrame(flat_results)
    out_df.to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"BERT results saved to '{out_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()

