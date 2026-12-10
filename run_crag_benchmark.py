
import os
import sys
import bz2
import json
import re
import time
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CRAG_DIR = os.path.join(BASE_DIR, "CRAG-main", "CRAG-main")
RESULTS_DIR = os.path.join(BASE_DIR, "crag_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Allow importing from CRAG-main/CRAG-main
sys.path.insert(0, CRAG_DIR)

from importlib import import_module

local_crag_models = import_module("models.local_crag_models")
VanillaOllamaModel = local_crag_models.VanillaOllamaModel
LocalHybridCRAGModel = local_crag_models.LocalHybridCRAGModel
_ollama_generate = local_crag_models._ollama_generate
crag_templates = import_module("prompts.templates")
INSTRUCTIONS = crag_templates.INSTRUCTIONS
IN_CONTEXT_EXAMPLES = crag_templates.IN_CONTEXT_EXAMPLES

DATASET_PATH = os.path.join(CRAG_DIR, "example_data", "dev_data.jsonl.bz2")


def load_crag_dataset(path: str) -> list[dict]:
    records = []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def judge_prediction(question: str, ground_truths: list[str], prediction: str) -> tuple[int, str]:
    """
    Grades a prediction using Meta CRAG rules:
      returns (grade, explanation) where grade is:
         1 = Correct
         0 = Missing ("i don't know")
        -1 = Hallucination / Incorrect
    """
    pred_lower = prediction.lower().strip()
    if not pred_lower or "i don't know" in pred_lower or "i do not know" in pred_lower:
        return 0, "Model abstained ('i don't know')."

    pred_norm = normalize_text(prediction)

    for gt in ground_truths:
        gt_norm = normalize_text(gt)
        if not gt_norm:
            continue
        if pred_norm == gt_norm:
            return 1, f"Exact normalized match with ground truth '{gt}'."
        if "invalid" in pred_norm and "invalid" in gt_norm:
            return 1, "Correctly identified invalid premise."
        # Yes/No short match
        if gt_norm in ("yes", "no") and pred_norm.startswith(gt_norm):
            return 1, f"Matches yes/no ground truth '{gt}'."

    # LLM Judge using Meta's official CRAG INSTRUCTIONS + IN_CONTEXT_EXAMPLES
    system_msg = INSTRUCTIONS + "\n" + IN_CONTEXT_EXAMPLES
    for gt in ground_truths:
        user_msg = f"Question: {question}\nGround truth: {gt}\nPrediction: {prediction}\nOutput JSON:"
        try:
            resp = _ollama_generate(user_msg, system=system_msg, temperature=0.0, max_tokens=120)
            m = re.search(r'"score"\s*:\s*([01])', resp)
            exp_m = re.search(r'"explanation"\s*:\s*"([^"]*)"', resp)
            explanation = exp_m.group(1) if exp_m else resp[:120]
            if m and int(m.group(1)) == 1:
                return 1, f"LLM Judge: {explanation}"
        except Exception as e:
            return -1, f"Judge error: {e}"

    return -1, "Prediction did not match ground truth (hallucination/incorrect)."


def evaluate_model(model_label: str, model_obj, dataset: list[dict]) -> tuple[dict, list[dict]]:
    print(f"\n{'=' * 80}")
    print(f"EVALUATING ON META CRAG: {model_label} ({len(dataset)} queries)")
    print(f"{'=' * 80}", flush=True)

    detail_rows = []
    n_correct, n_miss, n_hallucination = 0, 0, 0
    latencies = []

    for idx, item in enumerate(dataset, 1):
        batch = {
            "interaction_id": [item["interaction_id"]],
            "query": [item["query"]],
            "search_results": [item.get("search_results", [])],
            "query_time": [item.get("query_time", "")],
        }

        t0 = time.time()
        preds = model_obj.batch_generate_answer(batch)
        elapsed_ms = (time.time() - t0) * 1000
        latencies.append(elapsed_ms)
        pred = preds[0]

        gts = [item["answer"]] + [a for a in item.get("alternative_answers", []) if a]
        grade, reason = judge_prediction(item["query"], gts, pred)

        if grade == 1:
            n_correct += 1
            label = "CORRECT (+1)"
        elif grade == 0:
            n_miss += 1
            label = "MISSING (0)"
        else:
            n_hallucination += 1
            label = "HALLUCINATION (-1)"

        print(f"  [{idx}/{len(dataset)}] ({item['question_type']}) {label} | {elapsed_ms:.0f}ms", flush=True)
        print(f"     Q   : {item['query']}", flush=True)
        print(f"     Gold: {item['answer']} | Pred: {pred}", flush=True)

        detail_rows.append({
            "model": model_label,
            "interaction_id": item["interaction_id"],
            "domain": item.get("domain", ""),
            "question_type": item.get("question_type", ""),
            "static_or_dynamic": item.get("static_or_dynamic", ""),
            "query": item["query"],
            "ground_truth": item["answer"],
            "prediction": pred,
            "crag_grade": grade,
            "grade_label": label,
            "judge_explanation": reason,
            "latency_ms": round(elapsed_ms, 1),
        })

    n = len(dataset)
    crag_score = (2 * n_correct + n_miss) / n - 1.0  # Official Meta CRAG formula
    summary = {
        "Model": model_label,
        "Total Queries": n,
        "Correct (+1)": n_correct,
        "Missing (0)": n_miss,
        "Hallucination (-1)": n_hallucination,
        "Accuracy (%)": round((n_correct / n) * 100, 1),
        "Missing (%)": round((n_miss / n) * 100, 1),
        "Hallucination (%)": round((n_hallucination / n) * 100, 1),
        "CRAG Score (-1 to +1)": round(crag_score, 4),
        "Avg Latency (ms)": round(sum(latencies) / n, 1),
    }
    return summary, detail_rows


def main():
    dataset = load_crag_dataset(DATASET_PATH)
    print(f"Loaded {len(dataset)} CRAG dev queries from '{DATASET_PATH}'.")

    vanilla = VanillaOllamaModel()
    hybrid_crag = LocalHybridCRAGModel()

    all_summaries = []
    all_details = []

    for label, model_obj in [
        ("1. Vanilla Ollama (llama3.2:3b Zero-Shot)", vanilla),
        ("2. Local Hybrid CRAG (TF-IDF+BM25+MiniLM+Reranker+llama3.2:3b)", hybrid_crag),
    ]:
        summary, details = evaluate_model(label, model_obj, dataset)
        all_summaries.append(summary)
        all_details.extend(details)

    df_sum = pd.DataFrame(all_summaries)
    df_det = pd.DataFrame(all_details)

    sum_csv = os.path.join(RESULTS_DIR, "crag_benchmark_summary.csv")
    det_csv = os.path.join(RESULTS_DIR, "crag_predictions_details.csv")
    rep_txt = os.path.join(RESULTS_DIR, "crag_final_report.txt")

    df_sum.to_csv(sum_csv, index=False)
    df_det.to_csv(det_csv, index=False)

    with open(rep_txt, "w", encoding="utf-8") as f:
        f.write("=" * 85 + "\n")
        f.write("META CRAG BENCHMARK — FINAL EVALUATION REPORT\n")
        f.write(f"Dataset : {DATASET_PATH} ({len(dataset)} queries)\n")
        f.write("Formula : CRAG Score = (2 * Correct + Missing) / Total - 1\n")
        f.write("=" * 85 + "\n\n")
        f.write(df_sum.to_string(index=False) + "\n\n")
        f.write("-" * 85 + "\n")
        f.write("QUERY-BY-QUERY PREDICTIONS\n")
        f.write("-" * 85 + "\n")
        for _, r in df_det.iterrows():
            f.write(f"[{r['model']}] ({r['question_type']}) -> {r['grade_label']}\n")
            f.write(f"  Q   : {r['query']}\n")
            f.write(f"  Gold: {r['ground_truth']}\n")
            f.write(f"  Pred: {r['prediction']}\n")
            f.write(f"  Note: {r['judge_explanation']}\n\n")

    print("\n" + "=" * 85)
    print("FINAL META CRAG BENCHMARK SCORECARD")
    print("=" * 85)
    print(df_sum.to_string(index=False))
    print(f"\n[+] Saved summary CSV  : {sum_csv}")
    print(f"[+] Saved details CSV  : {det_csv}")
    print(f"[+] Saved text report  : {rep_txt}")
    print("=" * 85)


if __name__ == "__main__":
    main()
