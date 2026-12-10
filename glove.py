import os
import re
import time
import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity

class GloVeMatcher:
    def __init__(self, model_path=None):
        if model_path is None:
            self.model_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "gensim-data",
                "glove-wiki-gigaword-50",
                "glove-wiki-gigaword-50.gz"
            )
        else:
            self.model_path = model_path

        self.model = None
        self.reference_df = None
        self.reference_vectors = None
        self.vector_dim = 50
        self.stop_words = {
            "the", "is", "a", "an", "and", "or", "to",
            "of", "in", "on", "at", "for", "it", "i",
            "am", "are", "was", "were", "my", "me"
        }

    def load_model(self):
        if self.model is None:
            print("Loading pre-trained GloVe vectors (400,000 words)...")
            t0 = time.time()
            self.model = KeyedVectors.load_word2vec_format(self.model_path)
            self.vector_dim = self.model.vector_size
            print(f"GloVe loaded in {(time.time() - t0):.2f}s!")

    def tokenize(self, text):
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9]+\b", text)
        filtered = [w for w in tokens if w not in self.stop_words]
        return filtered if filtered else tokens

    def get_sentence_vector(self, tokens):
        vectors = [self.model[w] for w in tokens if w in self.model]
        if not vectors:
            return np.zeros(self.vector_dim)
        return np.mean(vectors, axis=0)

    def fit(self, reference_df):
        self.load_model()
        self.reference_df = reference_df
        sentences = reference_df["sentence"].tolist()
        t0 = time.time()
        ref_tokens = [self.tokenize(s) for s in sentences]
        self.reference_vectors = np.array([self.get_sentence_vector(toks) for toks in ref_tokens])
        return (time.time() - t0) * 1000

    def match(self, queries, top_k=5):
        t0 = time.time()
        query_vectors = np.array([self.get_sentence_vector(self.tokenize(q)) for q in queries])
        sim_matrix = cosine_similarity(query_vectors, self.reference_vectors)
        sim_matrix = np.nan_to_num(sim_matrix, nan=0.0)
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
    print("RUNNING GLOVE PRE-TRAINED EMBEDDINGS SENTENCE MATCHING")
    print("=" * 70)

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    matcher = GloVeMatcher()
    embed_time = matcher.fit(ref_df)
    results, latency = matcher.match(query_df["query"].tolist(), top_k=5)

    print(f"Embedding Reference Corpus Time: {embed_time:.2f} ms")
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
    out_path = os.path.join("result_csv", "glove_results.csv")
    out_df = pd.DataFrame(flat_results)
    out_df.to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"GloVe results saved to '{out_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()

