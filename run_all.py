import os
import sys
import time
import shutil
import argparse
import subprocess
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

RESULTS_DIR = os.path.join(BASE_DIR, "result_csv")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Enforce offline mode for Hugging Face
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PYTHON_EXE = sys.executable

ALL_RESULT_FILES = [
    # Standalone model predictions (100 sentences)
    "tfidf_results.csv",
    "bm25_results.csv",
    "word2vec_results.csv",
    "glove_results.csv",
    "bert_results.csv",
    "sbert_results.csv",
    "baai_results.csv",
    "bert_qa_results.csv",
    "bert_finetuned_results.csv",
    "bert_qa_finetuned_results.csv",
    "llm_baseline_results.csv",
    # Master comparison metrics (100 sentences)
    "model_comparison_metrics.csv",
    "query_level_comparison.csv",
    # Scaled benchmark metrics (500 sentences)
    "model_comparison_metrics_500.csv",
    "query_level_comparison_500.csv",
    # Phase 2 Local RAG deliverables
    "rag_chunking_comparison.csv",
    "rag_qa_results.csv",
    "rag_ablation_metrics.csv",
    "rag_ablation_details.csv",
]


def print_banner(text, char="="):
    line = char * 85
    print(f"\n{line}\n{text}\n{line}", flush=True)


def sync_results_to_folder():
  
    moved_count = 0
    for filename in ALL_RESULT_FILES:
        src_path = os.path.join(BASE_DIR, filename)
        dst_path = os.path.join(RESULTS_DIR, filename)
        if os.path.exists(src_path):
            if os.path.exists(dst_path):
                os.remove(dst_path)
            shutil.move(src_path, dst_path)
            moved_count += 1
    return moved_count


def run_step(step_name, command_args, allow_failure=False):
    print(f"\n>>> [RUNNING] {step_name}...", flush=True)
    t0 = time.time()
    try:
        proc = subprocess.run(
            [PYTHON_EXE] + command_args,
            check=True,
            text=True,
            cwd=BASE_DIR
        )
        elapsed = time.time() - t0
        print(f"✔ [COMPLETED] {step_name} in {elapsed:.2f}s", flush=True)
        # Sync any newly generated CSV into result_csv immediately
        sync_results_to_folder()
        return True, elapsed
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - t0
        print(f"✖ [FAILED] {step_name} (Exit code: {e.returncode}) after {elapsed:.2f}s", flush=True)
        if not allow_failure:
            print("\nAborting automated pipeline due to failure above.", flush=True)
            sys.exit(1)
        return False, elapsed


def main():
    parser = argparse.ArgumentParser(description="Automate all NLP sentence-matching experiments.")
    parser.add_argument("--quick", action="store_true", help="Run only master benchmarks (100 and 500 sentences).")
    parser.add_argument("--retrain", action="store_true", help="Force re-training fine-tuned BERT models.")
    parser.add_argument("--rag", action="store_true", help="Also run Phase 2 Local RAG benchmarks (requires Ollama).")
    args = parser.parse_args()

    total_t0 = time.time()
    print_banner("AUTOMATED NLP SENTENCE MATCHING BENCHMARK PIPELINE")
    print(f"Python Interpreter : {PYTHON_EXE}")
    print(f"Working Directory  : {BASE_DIR}")
    print(f"Results Directory  : {RESULTS_DIR}")
    print(f"Mode               : {'QUICK' if args.quick else 'FULL'} | Retrain: {args.retrain}")

    # Initial sync of any pre-existing results into result_csv
    pre_synced = sync_results_to_folder()
    if pre_synced > 0:
        print(f"✔ Synchronized {pre_synced} pre-existing result CSVs into '{RESULTS_DIR}'.")

    step_timings = {}

    # -------------------------------------------------------------------------
    # Stage 1: Dataset Verification & Generation
    # -------------------------------------------------------------------------
    print_banner("STAGE 1: DATASET VERIFICATION & GENERATION", "-")
    if not os.path.exists("reference_sentences.csv") or not os.path.exists("queries.csv"):
        ok, elapsed = run_step("Generate 100-Sentence Base Dataset (main.py)", ["main.py"])
        step_timings["Base Dataset Generation"] = elapsed
    else:
        print("✔ 100-Sentence base dataset (reference_sentences.csv, queries.csv) verified.")

    if not os.path.exists("reference_sentences_500.csv") or not os.path.exists("queries_50.csv") or not os.path.exists("ground_truth_50.csv"):
        ok, elapsed = run_step("Generate Scaled 500-Sentence Dataset", ["generate_scaled_dataset.py"])
        step_timings["Dataset Generation (500 Sentences)"] = elapsed
    else:
        print("✔ 500-Sentence scaled dataset (reference_sentences_500.csv, queries_50.csv) verified.")

    if not os.path.exists("ground_truth.csv"):
        if os.path.exists("ground_truth_50.csv"):
            pd.read_csv("ground_truth_50.csv").head(20).to_csv("ground_truth.csv", index=False)
            print("✔ Created 'ground_truth.csv' from 'ground_truth_50.csv'.")
        else:
            run_step("Generate Scaled 500-Sentence Dataset", ["generate_scaled_dataset.py"])
    else:
        print("✔ 20-Query ground truth (ground_truth.csv) verified.")

    # -------------------------------------------------------------------------
    # Stage 2: Fine-Tuning Checkpoints (BERT & BERT-QA)
    # -------------------------------------------------------------------------
    print_banner("STAGE 2: CONTRASTIVE FINE-TUNING CHECKPOINTS", "-")
    bert_ft_dir = "models/bert_finetuned_meanpool"
    qa_ft_dir = "models/bert_qa_finetuned_meanpool"

    if args.retrain or not os.path.exists(os.path.join(bert_ft_dir, "config.json")):
        ok, elapsed = run_step("Fine-Tune Vanilla BERT (STS-B + Mean Pool)", ["finetune_bert.py"])
        step_timings["Fine-Tune BERT"] = elapsed
    else:
        print(f"✔ Fine-tuned BERT model found at '{bert_ft_dir}'. (Skipping training)")

    if args.retrain or not os.path.exists(os.path.join(qa_ft_dir, "config.json")):
        ok, elapsed = run_step("Fine-Tune SQuAD2 BERT-QA (Domain + Mean Pool)", ["finetune_bert_qa.py"])
        step_timings["Fine-Tune BERT-QA"] = elapsed
    else:
        print(f"✔ Fine-tuned BERT-QA model found at '{qa_ft_dir}'. (Skipping training)")

    # -------------------------------------------------------------------------
    # Stage 3: Individual Standalone Algorithm Executions
    # -------------------------------------------------------------------------
    if not args.quick:
        print_banner("STAGE 3: EXECUTING INDIVIDUAL STANDALONE ALGORITHMS", "-")
        standalone_scripts = [
            ("TF-IDF Retrieval", "tfidf.py"),
            ("Okapi BM25", "bm25.py"),
            ("Word2Vec (Skip-Gram)", "word2vec.py"),
            ("GloVe (Wikipedia 50d)", "glove.py"),
            ("Vanilla BERT (Mean Pool)", "bert.py"),
            ("Sentence-Transformers (MiniLM)", "sbert.py"),
            ("BAAI BGE (bge-small-en-v1.5)", "baai.py"),
            ("BERT-QA (Cross-Encoder & SQuAD2)", "bert_qa.py"),
            ("LLM Baseline (Claude/ChatGPT)", "llm_baseline.py")
        ]

        for label, script in standalone_scripts:
            ok, elapsed = run_step(label, [script])
            step_timings[label] = elapsed

    # -------------------------------------------------------------------------
    # Stage 4: Master Benchmark (100 Sentences & 20 Queries)
    # -------------------------------------------------------------------------
    print_banner("STAGE 4: MASTER BENCHMARK (100 SENTENCES, 20 QUERIES)", "-")
    ok, elapsed = run_step("Run compare.py (100 Sentences, 11 Models)", ["compare.py"])
    step_timings["Master Benchmark (100 Sentences)"] = elapsed

    # -------------------------------------------------------------------------
    # Stage 5: Scaled Benchmark (500 Sentences & 50 Queries)
    # -------------------------------------------------------------------------
    print_banner("STAGE 5: SCALED BENCHMARK (500 SENTENCES, 50 QUERIES)", "-")
    ok, elapsed = run_step("Run compare_scaled.py (500 Sentences, 9 Models)", ["compare_scaled.py"])
    step_timings["Scaled Benchmark (500 Sentences)"] = elapsed

    # -------------------------------------------------------------------------
    # Stage 6 (Optional --rag): Phase 2 Local RAG Benchmarks
    # -------------------------------------------------------------------------
    if args.rag:
        print_banner("STAGE 6: PHASE 2 LOCAL RAG & ABLATION BENCHMARKS", "-")
        ok, elapsed = run_step("Run rag_pipeline.py (Chunking + Local RAG)", ["rag_pipeline.py"])
        step_timings["Local RAG Pipeline"] = elapsed
        ok, elapsed = run_step("Run rag_ablation.py (5-Config Ablation Study)", ["rag_ablation.py"])
        step_timings["RAG Ablation Study"] = elapsed

    # -------------------------------------------------------------------------
    # Stage 6: Final Consolidated Summary & Deliverables Verification
    # -------------------------------------------------------------------------
    # Ensure final sync
    final_count = sync_results_to_folder()

    total_elapsed = time.time() - total_t0
    print_banner("PIPELINE COMPLETED SUCCESSFULLY! ALL DELIVERABLES GENERATED")

    print(f"Total Execution Time : {total_elapsed:.2f} seconds ({total_elapsed / 60:.1f} minutes)")
    print(f"Results Storage Path : {RESULTS_DIR}\n")

    print("Execution Timing Summary:")
    for step, dur in step_timings.items():
        print(f"  - {step:<40} : {dur:.2f}s")

    print(f"\nVerified CSV Deliverables inside '{RESULTS_DIR}':")
    for f in ALL_RESULT_FILES:
        target_path = os.path.join(RESULTS_DIR, f)
        exists = "✔" if os.path.exists(target_path) else "✖"
        size = f"({os.path.getsize(target_path) / 1024:.1f} KB)" if os.path.exists(target_path) else "(Missing)"
        print(f"  [{exists}] {f:<35} {size}")

    # Show 100-sentence metrics summary from result_csv
    metrics_100_path = os.path.join(RESULTS_DIR, "model_comparison_metrics.csv")
    if os.path.exists(metrics_100_path):
        print("\n" + "=" * 85)
        print("SUMMARY: 100-SENTENCE BENCHMARK SCORECARD")
        print("=" * 85)
        df_100 = pd.read_csv(metrics_100_path)
        print(df_100.to_string(index=False))

    # Show 500-sentence metrics summary from result_csv
    metrics_500_path = os.path.join(RESULTS_DIR, "model_comparison_metrics_500.csv")
    if os.path.exists(metrics_500_path):
        print("\n" + "=" * 85)
        print("SUMMARY: 500-SENTENCE BENCHMARK SCORECARD (SCALED)")
        print("=" * 85)
        df_500 = pd.read_csv(metrics_500_path)
        print(df_500.to_string(index=False))

    print("\n" + "=" * 85)
    print(f"ALL DELIVERABLES SAFELY SAVED IN: {RESULTS_DIR}")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()
