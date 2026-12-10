
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import pandas as pd
import numpy as np

from tfidf import TFIDFMatcher
from bm25 import BM25Matcher
from word2vec import Word2VecMatcher
from glove import GloVeMatcher
from bert import BERTMatcher
from sbert import SBERTMatcher
from baai import BAAIMatcher
from compare import compute_metrics


def main():
    print("=" * 95)
    print("RUNNING SCALED BENCHMARK: 500 REFERENCE SENTENCES & 50 TEST QUERIES")
    print("=" * 95)

    ref_df = pd.read_csv("reference_sentences_500.csv")
    query_df = pd.read_csv("queries_50.csv")
    gt_df = pd.read_csv("ground_truth_50.csv")
    queries = query_df["query"].tolist()

    bert_ft_path = "models/bert_finetuned_meanpool"
    qa_ft_path = "models/bert_qa_finetuned_meanpool"

    models = [
        ("TF-IDF", lambda: TFIDFMatcher(), lambda m: m.fit(ref_df)),
        ("BM25", lambda: BM25Matcher(), lambda m: m.fit(ref_df)),
        ("Word2Vec", lambda: Word2VecMatcher(vector_size=100, epochs=150, sg=1), lambda m: m.fit(ref_df, extra_sentences=queries)),
        ("GloVe", lambda: GloVeMatcher(), lambda m: m.fit(ref_df)),
        ("BERT (Mean Pool - Pretrained)", lambda: BERTMatcher(model_name="bert-base-uncased", pooling="mean"), lambda m: m.fit(ref_df)),
        ("BERT (Mean Pool - Fine-tuned)", lambda: BERTMatcher(model_name=bert_ft_path, pooling="mean"), lambda m: m.fit(ref_df)),
        ("BERT-QA (Mean Pool - Fine-tuned)", lambda: BERTMatcher(model_name=qa_ft_path, pooling="mean"), lambda m: m.fit(ref_df)),
        ("BAAI BGE (bge-small-en-v1.5)", lambda: BAAIMatcher(model_name="BAAI/bge-small-en-v1.5"), lambda m: m.fit(ref_df)),
        ("Sentence-Transformers (all-MiniLM-L6-v2)", lambda: SBERTMatcher(), lambda m: m.fit(ref_df))
    ]

    benchmark_summary = []
    query_predictions = {q: {} for q in queries}

    for name, matcher_factory, fit_func in models:
        print(f"\nEvaluating: {name} on 500 sentences...")
        matcher = matcher_factory()
        t_fit = fit_func(matcher)
        results, latency = matcher.match(queries, top_k=5)
        metrics = compute_metrics(results, gt_df)

        metrics["Model"] = name
        metrics["Indexing/Fit (ms)"] = round(t_fit, 2)
        metrics["Latency (ms/query)"] = round(latency, 4)
        benchmark_summary.append(metrics)

        # Record top-1 prediction for side-by-side view
        for r in results:
            top_1 = r["matches"][0]
            query_predictions[r["query"]][name] = f"{top_1['sentence_id']} ({top_1['score']:.2f})"

        # Free model memory immediately before loading the next model
        del matcher
        gc.collect()

    summary_df = pd.DataFrame(benchmark_summary)
    summary_df = summary_df[["Model", "Hit@1", "Hit@3", "Hit@5", "MRR", "Latency (ms/query)", "Indexing/Fit (ms)"]]

    print("\n" + "=" * 95)
    print("SCALED BENCHMARK METRICS SUMMARY (500 SENTENCES, 50 QUERIES)")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    os.makedirs("result_csv", exist_ok=True)
    out_metrics = os.path.join("result_csv", "model_comparison_metrics_500.csv")
    summary_df.to_csv(out_metrics, index=False)
    print(f"\n[+] Saved scaled metrics summary to '{out_metrics}'")

    # Build detailed side-by-side query comparison table
    side_by_side = []
    for _, row in gt_df.iterrows():
        q = row["query"]
        entry = {
            "query_id": row["query_id"],
            "query": q,
            "category": row["category"],
            "gold_primary": row["primary_gold_id"],
            "gold_sentence": row["primary_gold_sentence"]
        }
        for name, _, _ in models:
            entry[name] = query_predictions.get(q, {}).get(name, "N/A")
        side_by_side.append(entry)

    sbs_df = pd.DataFrame(side_by_side)
    out_sbs = os.path.join("result_csv", "query_level_comparison_500.csv")
    sbs_df.to_csv(out_sbs, index=False)
    print(f"[+] Saved scaled query-level comparison to '{out_sbs}'")
    print("=" * 95)


if __name__ == "__main__":
    main()
