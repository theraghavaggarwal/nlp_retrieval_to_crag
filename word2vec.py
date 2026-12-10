
import os
import pandas as pd
import numpy as np
import re
import time
from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

class Word2VecMatcher:
    def __init__(self, vector_size=100, window=5, min_count=1, epochs=100, sg=1):
       
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.sg = sg
        self.model = None
        self.reference_df = None
        self.reference_vectors = None
        self.stop_words = {
            "the", "is", "a", "an", "and", "or", "to",
            "of", "in", "on", "at", "for", "it", "i",
            "am", "are", "was", "were", "my", "me"
        }

    def tokenize(self, text):
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9]+\b", text)
        filtered = [w for w in tokens if w not in self.stop_words]
        return filtered if filtered else tokens

    def get_sentence_vector(self, tokens):
        vectors = [self.model.wv[w] for w in tokens if w in self.model.wv]
        if not vectors:
            return np.zeros(self.vector_size)
        return np.mean(vectors, axis=0)

    def fit(self, reference_df, extra_sentences=None):
        self.reference_df = reference_df
        sentences = reference_df["sentence"].tolist()
        all_sentences = sentences + (extra_sentences or [])

        tokenized_corpus = [self.tokenize(s) for s in all_sentences]
        t0 = time.time()
        self.model = Word2Vec(
            sentences=tokenized_corpus,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            epochs=self.epochs,
            sg=self.sg,
            seed=42
        )
        # Compute vectors for all reference sentences
        ref_tokens = [self.tokenize(s) for s in sentences]
        self.reference_vectors = np.array([self.get_sentence_vector(toks) for toks in ref_tokens])
        return (time.time() - t0) * 1000

    def match(self, queries, top_k=5):
        t0 = time.time()
        query_vectors = np.array([self.get_sentence_vector(self.tokenize(q)) for q in queries])
        
        # Avoid division by zero for all-zero vectors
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
    print("RUNNING WORD2VEC (AVERAGE EMBEDDING) SENTENCE MATCHING")
    print("=" * 70)

    # Load data
    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    matcher = Word2VecMatcher(vector_size=100, epochs=150, sg=1)
    # Train on reference sentences and queries to ensure full vocabulary coverage
    train_time = matcher.fit(ref_df, extra_sentences=query_df["query"].tolist())
    results, latency = matcher.match(query_df["query"].tolist(), top_k=5)

    print(f"Training & Embedding Time: {train_time:.2f} ms")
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
    out_path = os.path.join("result_csv", "word2vec_results.csv")
    out_df = pd.DataFrame(flat_results)
    out_df.to_csv(out_path, index=False)
    print(f"\n[+] Word2Vec results saved to '{out_path}'")
    

if __name__ == "__main__":
    main()

