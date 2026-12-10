import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import pandas as pd
import numpy as np

# Import matchers from separate algorithm files
from tfidf import TFIDFMatcher
from bm25 import BM25Matcher
from word2vec import Word2VecMatcher
from glove import GloVeMatcher
from bert import BERTMatcher
from bert_qa import BERTQACrossEncoderMatcher, BERTQASQuADMatcher
from sbert import SBERTMatcher
from llm_baseline import LLMBaselineMatcher

def compute_metrics(results, ground_truth_df):
   
    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_5 = 0
    reciprocal_ranks = []

    # Map queries to acceptable gold sentence IDs
    gt_map = {}
    for _, row in ground_truth_df.iterrows():
        acceptable = [s.strip() for s in str(row["acceptable_gold_ids"]).split(",")]
        gt_map[row["query"]] = acceptable

    for r in results:
        query = r["query"]
        acceptable_ids = gt_map.get(query, [])
        matches = r["matches"]

        # Check ranks
        found_rank = None
        for m in matches:
            if m["sentence_id"] in acceptable_ids:
                found_rank = m["rank"]
                break

        if found_rank == 1:
            hit_at_1 += 1
        if found_rank is not None and found_rank <= 3:
            hit_at_3 += 1
        if found_rank is not None and found_rank <= 5:
            hit_at_5 += 1

        if found_rank is not None:
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)

    n = len(results)
    return {
        "Hit@1": round((hit_at_1 / n) * 100, 1),
        "Hit@3": round((hit_at_3 / n) * 100, 1),
        "Hit@5": round((hit_at_5 / n) * 100, 1),
        "MRR": round(float(np.mean(reciprocal_ranks)), 4)
    }

def main():
    print("=" * 95)
    print("RUNNING COMPREHENSIVE BENCHMARK: 10 NLP SENTENCE MATCHING CONFIGURATIONS")
    print("=" * 95)

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")
    gt_df = pd.read_csv("ground_truth.csv")
    queries = query_df["query"].tolist()

    finetuned_path = "models/bert_finetuned_meanpool"
    if not os.path.exists(os.path.join(finetuned_path, "config.json")):
        print("Fine-tuned BERT model not found locally. Running finetune_bert.finetune()...")
        from finetune_bert import finetune
        finetune(output_dir=finetuned_path)

    qa_finetuned_path = "models/bert_qa_finetuned_meanpool"
    if not os.path.exists(os.path.join(qa_finetuned_path, "config.json")):
        print("Fine-tuned BERT-QA model not found locally. Running finetune_bert_qa.finetune_bert_qa()...")
        from finetune_bert_qa import finetune_bert_qa
        finetune_bert_qa(output_dir=qa_finetuned_path)

    models = [
        ("TF-IDF", lambda: TFIDFMatcher(), lambda m: m.fit(ref_df)),
        ("BM25", lambda: BM25Matcher(), lambda m: m.fit(ref_df)),
        ("Word2Vec", lambda: Word2VecMatcher(vector_size=100, epochs=150, sg=1), lambda m: m.fit(ref_df, extra_sentences=queries)),
        ("GloVe", lambda: GloVeMatcher(), lambda m: m.fit(ref_df)),
        ("BERT (Mean Pool - Pretrained)", lambda: BERTMatcher(model_name="bert-base-uncased", pooling="mean"), lambda m: m.fit(ref_df)),
        ("BERT (Mean Pool - Fine-tuned)", lambda: BERTMatcher(model_name=finetuned_path, pooling="mean"), lambda m: m.fit(ref_df)),
        ("BERT-QA (Mean Pool - Pretrained SQuAD2)", lambda: BERTMatcher(model_name="deepset/bert-base-cased-squad2", pooling="mean"), lambda m: m.fit(ref_df)),
        ("BERT-QA (Mean Pool - Fine-tuned)", lambda: BERTMatcher(model_name=qa_finetuned_path, pooling="mean"), lambda m: m.fit(ref_df)),
        ("BERT-QA (Cross-Encoder MS-MARCO)", lambda: BERTQACrossEncoderMatcher(), lambda m: m.fit(ref_df)),
        ("Sentence-Transformers", lambda: SBERTMatcher(), lambda m: m.fit(ref_df)),
        ("LLM Baseline (Claude/ChatGPT Zero-Shot)", lambda: LLMBaselineMatcher(), lambda m: m.fit(ref_df))
    ]

    benchmark_summary = []
    query_predictions = {q: {} for q in queries}

    for name, matcher_factory, fit_func in models:
        print(f"\nEvaluating: {name}...")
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

    # Format Benchmark Summary Table
    summary_df = pd.DataFrame(benchmark_summary)
    summary_df = summary_df[["Model", "Hit@1", "Hit@3", "Hit@5", "MRR", "Latency (ms/query)", "Indexing/Fit (ms)"]]

    print("\n" + "=" * 95)
    print("BENCHMARK METRICS SUMMARY (AGAINST GOLD STANDARD GROUND TRUTH)")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    # Highlight Improvements
    pre_row = summary_df[summary_df["Model"] == "BERT (Mean Pool - Pretrained)"].iloc[0]
    ft_row = summary_df[summary_df["Model"] == "BERT (Mean Pool - Fine-tuned)"].iloc[0]
    qa_pre_row = summary_df[summary_df["Model"] == "BERT-QA (Mean Pool - Pretrained SQuAD2)"].iloc[0]
    qa_ft_row = summary_df[summary_df["Model"] == "BERT-QA (Mean Pool - Fine-tuned)"].iloc[0]

    print("\n" + "-" * 95)
    print("1. BERT MEAN POOLING IMPROVEMENT (PRE-TRAINED vs CONTRASTIVE FINE-TUNED):")
    print(f"   Hit@1 : {pre_row['Hit@1']}% -> {ft_row['Hit@1']}% ({ft_row['Hit@1'] - pre_row['Hit@1']:+.1f}%)")
    print(f"   Hit@3 : {pre_row['Hit@3']}% -> {ft_row['Hit@3']}% ({ft_row['Hit@3'] - pre_row['Hit@3']:+.1f}%)")
    print(f"   Hit@5 : {pre_row['Hit@5']}% -> {ft_row['Hit@5']}% ({ft_row['Hit@5'] - pre_row['Hit@5']:+.1f}%)")
    print(f"   MRR   : {pre_row['MRR']:.4f} -> {ft_row['MRR']:.4f} ({ft_row['MRR'] - pre_row['MRR']:+.4f})")
    print("\n2. SQUAD2 BERT-QA MEAN POOLING IMPROVEMENT (PRE-TRAINED vs DOMAIN FINE-TUNED):")
    print(f"   Hit@1 : {qa_pre_row['Hit@1']}% -> {qa_ft_row['Hit@1']}% ({qa_ft_row['Hit@1'] - qa_pre_row['Hit@1']:+.1f}%)")
    print(f"   Hit@3 : {qa_pre_row['Hit@3']}% -> {qa_ft_row['Hit@3']}% ({qa_ft_row['Hit@3'] - qa_pre_row['Hit@3']:+.1f}%)")
    print(f"   Hit@5 : {qa_pre_row['Hit@5']}% -> {qa_ft_row['Hit@5']}% ({qa_ft_row['Hit@5'] - qa_pre_row['Hit@5']:+.1f}%)")
    print(f"   MRR   : {qa_pre_row['MRR']:.4f} -> {qa_ft_row['MRR']:.4f} ({qa_ft_row['MRR'] - qa_pre_row['MRR']:+.4f})")
    print("-" * 95)

    os.makedirs("result_csv", exist_ok=True)
    out_metrics = os.path.join("result_csv", "model_comparison_metrics.csv")
    summary_df.to_csv(out_metrics, index=False)
    print(f"\n[+] Saved metrics summary to '{out_metrics}'")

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
    out_sbs = os.path.join("result_csv", "query_level_comparison.csv")
    sbs_df.to_csv(out_sbs, index=False)
    print(f"[+] Saved query-level comparison to '{out_sbs}'")
    print("=" * 95)

if __name__ == "__main__":
    main()

