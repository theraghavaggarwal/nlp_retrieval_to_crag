

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import torch
import numpy as np
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForQuestionAnswering,
)


class BERTQACrossEncoderMatcher:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size=64):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading BERT-QA Cross-Encoder '{model_name}' on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

        self.reference_df = None
        self.reference_sentences = []

    def fit(self, reference_df):
        # Cross-encoders cannot pre-compute independent sentence embeddings
        t0 = time.time()
        self.reference_df = reference_df
        self.reference_sentences = reference_df["sentence"].tolist()
        return (time.time() - t0) * 1000

    def _score_pairs(self, query, candidates):
        scores = []
        with torch.no_grad():
            for i in range(0, len(candidates), self.batch_size):
                batch_cand = candidates[i : i + self.batch_size]
                batch_queries = [query] * len(batch_cand)
                encoded = self.tokenizer(
                    batch_queries,
                    batch_cand,
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt"
                ).to(self.device)
                logits = self.model(**encoded).logits.squeeze(-1)
                scores.extend(logits.cpu().numpy().tolist())
        return np.array(scores)

    def match(self, queries, top_k=5):
        t0 = time.time()
        results = []
        for query in queries:
            scores = self._score_pairs(query, self.reference_sentences)
            # Apply sigmoid to map raw logits into [0, 1] confidence for display,
            # while preserving exact rank order of logits
            probs = 1.0 / (1.0 + np.exp(-scores))
            top_indices = scores.argsort()[::-1][:top_k]
            ranked = []
            for rank, idx in enumerate(top_indices, 1):
                ranked.append({
                    "rank": rank,
                    "sentence_id": self.reference_df.iloc[idx]["sentence_id"],
                    "sentence": self.reference_df.iloc[idx]["sentence"],
                    "score": float(probs[idx]),
                    "raw_logit": float(scores[idx]),
                })
            results.append({
                "query": query,
                "matches": ranked,
                "all_scores": probs
            })
        latency = ((time.time() - t0) * 1000) / len(queries)
        return results, latency


class BERTQASQuADMatcher:
    """
    Extractive BertForQuestionAnswering matcher using SQuAD 2.0 null-answer margin.
    """
    def __init__(self, model_name="deepset/bert-base-cased-squad2", batch_size=64):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading Extractive BERT-QA SQuAD2 '{model_name}' on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

        self.reference_df = None
        self.reference_sentences = []

    def fit(self, reference_df):
        t0 = time.time()
        self.reference_df = reference_df
        self.reference_sentences = reference_df["sentence"].tolist()
        return (time.time() - t0) * 1000

    def _score_pairs(self, query, candidates):
        scores = []
        with torch.no_grad():
            for i in range(0, len(candidates), self.batch_size):
                batch_cand = candidates[i : i + self.batch_size]
                batch_queries = [query] * len(batch_cand)
                encoded = self.tokenizer(
                    batch_queries,
                    batch_cand,
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt"
                ).to(self.device)
                outputs = self.model(**encoded)
                start_logits = outputs.start_logits  # (B, L)
                end_logits = outputs.end_logits      # (B, L)

                # Mask out question tokens & CLS/SEP so answer span comes from context
                for b_idx in range(start_logits.size(0)):
                    seq_ids = encoded.sequence_ids(b_idx)
                    null_score = (start_logits[b_idx, 0] + end_logits[b_idx, 0]).item()

                    # Context positions correspond to sequence_id == 1
                    ctx_mask = torch.tensor(
                        [0.0 if sid == 1 else -1e9 for sid in seq_ids],
                        device=self.device
                    )
                    s_ctx = start_logits[b_idx] + ctx_mask
                    e_ctx = end_logits[b_idx] + ctx_mask

                    # Best valid span where start <= end
                    # Compute outer sum matrix s_i + e_j and take upper triangle
                    span_matrix = s_ctx.unsqueeze(1) + e_ctx.unsqueeze(0)
                    upper_mask = torch.triu(torch.ones_like(span_matrix), diagonal=0)
                    span_matrix = span_matrix.masked_fill(upper_mask == 0, -1e9)
                    best_span_score = span_matrix.max().item()

                    # Answerability margin: positive => context answers query; negative => unanswerable
                    margin = best_span_score - null_score
                    scores.append(margin)
        return np.array(scores)

    def match(self, queries, top_k=5):
        t0 = time.time()
        results = []
        for query in queries:
            scores = self._score_pairs(query, self.reference_sentences)
            probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -20, 20)))
            top_indices = scores.argsort()[::-1][:top_k]
            ranked = []
            for rank, idx in enumerate(top_indices, 1):
                ranked.append({
                    "rank": rank,
                    "sentence_id": self.reference_df.iloc[idx]["sentence_id"],
                    "sentence": self.reference_df.iloc[idx]["sentence"],
                    "score": float(probs[idx]),
                    "raw_margin": float(scores[idx]),
                })
            results.append({
                "query": query,
                "matches": ranked,
                "all_scores": probs
            })
        latency = ((time.time() - t0) * 1000) / len(queries)
        return results, latency


def main():
    print("=" * 70)
    print("RUNNING BERT-QA SENTENCE MATCHING")
    print("=" * 70)

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")
    queries = query_df["query"].tolist()

    # 1. Cross-Encoder QA (MS-MARCO)
    ce_matcher = BERTQACrossEncoderMatcher()
    idx_time = ce_matcher.fit(ref_df)
    results, latency = ce_matcher.match(queries, top_k=5)

    print(f"\n[BERT-QA Cross-Encoder] Indexing Time: {idx_time:.2f} ms")
    print(f"[BERT-QA Cross-Encoder] Average Query Latency: {latency:.2f} ms/query\n")

    flat_results = []
    for r in results:
        query = r["query"]
        print(f"\nQuery: {query}")
        print("-" * 60)
        for m in r["matches"]:
            print(f"  [{m['rank']}] {m['sentence_id']} | Conf: {m['score']:.4f} (logit {m['raw_logit']:.2f}) | {m['sentence']}")
            flat_results.append({
                "query": query,
                "rank": m["rank"],
                "sentence_id": m["sentence_id"],
                "sentence": m["sentence"],
                "score": round(m["score"], 4)
            })

    os.makedirs("result_csv", exist_ok=True)
    out_path = os.path.join("result_csv", "bert_qa_results.csv")
    pd.DataFrame(flat_results).to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"BERT-QA Cross-Encoder results saved to '{out_path}'")
    print("=" * 70)


if __name__ == "__main__":
    main()
