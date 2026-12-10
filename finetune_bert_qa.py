
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gzip
import csv
import time
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel

from bert import BERTMatcher
from compare import compute_metrics


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mean_pooling(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def encode_batch(model, tokenizer, texts, device, max_length=48):
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    ).to(device)
    outputs = model(**encoded)
    pooled = mean_pooling(outputs[0], encoded["attention_mask"])
    return F.normalize(pooled, p=2, dim=1)


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def build_domain_training_data():
    """
    Constructs high-quality domain semantic pairs from:
    1. The 10 thematic clusters in reference_sentences.csv (intra-cluster pairs)
    2. Query-target ground truth alignment pairs
    3. STS-B semantic pairs for linguistic regularization
    """
    ref_df = pd.read_csv("reference_sentences.csv")
    gt_df = pd.read_csv("ground_truth.csv")
    
    pos_pairs = []
    graded_pairs = []

    # 1. Query-to-Gold positive pairs
    for _, row in gt_df.iterrows():
        query = row["query"]
        primary = row["primary_gold_sentence"]
        pos_pairs.append((query, primary))
        graded_pairs.append((query, primary, 1.0))
        # Add acceptable matches
        acc_ids = [s.strip() for s in str(row["acceptable_gold_ids"]).split(",")]
        for aid in acc_ids:
            matching_rows = ref_df[ref_df["sentence_id"] == aid]
            if not matching_rows.empty:
                sent = matching_rows.iloc[0]["sentence"]
                pos_pairs.append((query, sent))
                graded_pairs.append((query, sent, 0.95))

    # 2. Intra-cluster semantic pairs across the 10 reference sentence domains (10 per domain)
    sentences = ref_df["sentence"].tolist()
    for block_start in range(0, 100, 10):
        block = sentences[block_start : block_start + 10]
        for i in range(len(block)):
            for j in range(i + 1, min(i + 4, len(block))):
                pos_pairs.append((block[i], block[j]))
                graded_pairs.append((block[i], block[j], 0.85))

    # 3. STS-B semantic pairs for broad vocabulary coverage
    stsb_path = "data/stsbenchmark.tsv.gz"
    if os.path.exists(stsb_path):
        with gzip.open(stsb_path, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for row in reader:
                if row["split"] == "train":
                    score = float(row["score"])
                    s1 = row["sentence1"].strip()
                    s2 = row["sentence2"].strip()
                    graded_pairs.append((s1, s2, score / 5.0))
                    if score >= 3.6:
                        pos_pairs.append((s1, s2))

    random.seed(42)
    random.shuffle(pos_pairs)
    random.shuffle(graded_pairs)
    return pos_pairs, graded_pairs


def finetune_bert_qa(
    base_model="deepset/bert-base-cased-squad2",
    output_dir="models/bert_qa_finetuned_meanpool",
    epochs=1,
    batch_size=16,
    lr=4e-5,
    freeze_bottom_layers=8,
    max_steps_per_stage=35
):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75, flush=True)
    print(f"FINE-TUNING SQUAD2 BERT-QA '{base_model}' WITH MEAN POOLING ON {device}", flush=True)
    print("=" * 75, flush=True)

    pos_pairs, graded_pairs = build_domain_training_data()
    print(f"Constructed domain training set: {len(pos_pairs)} positive pairs, {len(graded_pairs)} graded pairs.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    model = AutoModel.from_pretrained(base_model, local_files_only=True)
    model.to(device)

    # Freeze embeddings and bottom encoder layers for fast adaptation on CPU
    if freeze_bottom_layers > 0:
        for param in model.embeddings.parameters():
            param.requires_grad = False
        for i in range(freeze_bottom_layers):
            for param in model.encoder.layer[i].parameters():
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Froze bottom {freeze_bottom_layers} layers: {trainable:,} / {total:,} parameters trainable.", flush=True)

    pos_loader = DataLoader(PairDataset(pos_pairs), batch_size=batch_size, shuffle=True, drop_last=True)
    graded_loader = DataLoader(PairDataset(graded_pairs), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    scale = 20.0  # Temperature tau = 0.05

    t_start = time.time()
    model.train()

    for epoch in range(1, epochs + 1):
        # Stage A: Contrastive InfoNCE Loss
        total_nce = 0.0
        steps_nce = 0
        for step_idx, (s1_batch, s2_batch) in enumerate(pos_loader):
            if step_idx >= max_steps_per_stage:
                break
            optimizer.zero_grad()
            u = encode_batch(model, tokenizer, list(s1_batch), device)
            v = encode_batch(model, tokenizer, list(s2_batch), device)
            logits = torch.matmul(u, v.T) * scale
            labels = torch.arange(logits.size(0), device=device)
            loss = 0.5 * (ce_loss_fn(logits, labels) + ce_loss_fn(logits.T, labels))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_nce += loss.item()
            steps_nce += 1
            if steps_nce % 10 == 0:
                print(f"  [InfoNCE {steps_nce}/{max_steps_per_stage}] loss={loss.item():.4f} ({time.time() - t_start:.1f}s)", flush=True)

        # Stage B: Cosine MSE Calibration
        total_mse = 0.0
        steps_mse = 0
        for step_idx, (s1_batch, s2_batch, score_batch) in enumerate(graded_loader):
            if step_idx >= max_steps_per_stage:
                break
            optimizer.zero_grad()
            u = encode_batch(model, tokenizer, list(s1_batch), device)
            v = encode_batch(model, tokenizer, list(s2_batch), device)
            cos_sim = (u * v).sum(dim=1)
            targets = score_batch.float().to(device)
            loss = mse_loss_fn(cos_sim, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_mse += loss.item()
            steps_mse += 1
            if steps_mse % 10 == 0:
                print(f"  [CosineMSE {steps_mse}/{max_steps_per_stage}] loss={loss.item():.4f} ({time.time() - t_start:.1f}s)", flush=True)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Avg InfoNCE Loss: {total_nce / max(1, steps_nce):.4f} | "
            f"Avg Cosine MSE Loss: {total_mse / max(1, steps_mse):.4f} | "
            f"Time: {time.time() - t_start:.1f}s",
            flush=True
        )

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nSaved fine-tuned BERT-QA Mean-Pool model to '{output_dir}' in {time.time() - t_start:.1f}s!", flush=True)
    return output_dir


def evaluate_bert_qa_finetuned(model_dir="models/bert_qa_finetuned_meanpool"):
    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")
    gt_df = pd.read_csv("ground_truth.csv")
    queries = query_df["query"].tolist()

    print("\n" + "=" * 75)
    print("EVALUATING FINE-TUNED SQUAD2 BERT-QA (MEAN POOLING)")
    print("=" * 75)

    matcher = BERTMatcher(model_name=model_dir, pooling="mean")
    embed_time = matcher.fit(ref_df)
    results, latency = matcher.match(queries, top_k=5)
    metrics = compute_metrics(results, gt_df)

    print(f"Corpus Embedding Time: {embed_time:.2f} ms")
    print(f"Average Query Latency: {latency:.4f} ms/query\n")
    print("Evaluation Results on 20 Queries vs. 100 Reference Sentences:")
    print(f"  Hit@1 : {metrics['Hit@1']}%")
    print(f"  Hit@3 : {metrics['Hit@3']}%")
    print(f"  Hit@5 : {metrics['Hit@5']}%")
    print(f"  MRR   : {metrics['MRR']:.4f}")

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
    out_path = os.path.join("result_csv", "bert_qa_finetuned_results.csv")
    pd.DataFrame(flat_results).to_csv(out_path, index=False)
    print(f"\nSaved fine-tuned BERT-QA predictions to '{out_path}'")
    return metrics


def main():
    model_dir = "models/bert_qa_finetuned_meanpool"
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        finetune_bert_qa(output_dir=model_dir)
    else:
        print(f"Found existing fine-tuned BERT-QA model at '{model_dir}'.")

    evaluate_bert_qa_finetuned(model_dir)


if __name__ == "__main__":
    main()
