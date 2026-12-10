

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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_stsb_train(path="data/stsbenchmark.tsv.gz", min_pos_score=3.5):
    """Load STS-B training split: returns all pairs (s1, s2, norm_score) and positive pairs."""
    all_pairs = []
    pos_pairs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if row["split"] == "train":
                score = float(row["score"])
                s1 = row["sentence1"].strip()
                s2 = row["sentence2"].strip()
                all_pairs.append((s1, s2, score / 5.0))
                if score >= min_pos_score:
                    pos_pairs.append((s1, s2))
    return all_pairs, pos_pairs


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def mean_pooling(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def encode_batch(model, tokenizer, texts, device, max_length=40):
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


def finetune(
    base_model="bert-base-uncased",
    output_dir="models/bert_finetuned_meanpool",
    epochs=1,
    batch_size=16,
    lr=5e-5,
    freeze_bottom_layers=8,
    max_steps_per_stage=25
):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70, flush=True)
    print(f"FINE-TUNING '{base_model}' WITH MEAN POOLING ON {device}", flush=True)
    print("=" * 70, flush=True)

    all_pairs, pos_pairs = load_stsb_train()
    print(f"Loaded STS-B train split: {len(all_pairs)} graded pairs, {len(pos_pairs)} strong positive pairs.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    model = AutoModel.from_pretrained(base_model, local_files_only=True)
    model.to(device)

    # Freeze embeddings and bottom encoder layers for fast, stable adaptation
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
    all_loader = DataLoader(PairDataset(all_pairs), batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()
    scale = 20.0  # 1 / temperature (tau = 0.05)

    t_start = time.time()
    model.train()

    for epoch in range(1, epochs + 1):
        # Stage A: Contrastive InfoNCE (MultipleNegativesRankingLoss) to fix anisotropy
        total_nce = 0.0
        steps_nce = 0
        for step_idx, (s1_batch, s2_batch) in enumerate(pos_loader):
            if step_idx >= max_steps_per_stage:
                break
            optimizer.zero_grad()
            u = encode_batch(model, tokenizer, list(s1_batch), device)
            v = encode_batch(model, tokenizer, list(s2_batch), device)
            # Symmetric cross-entropy over similarity matrix
            logits = torch.matmul(u, v.T) * scale
            labels = torch.arange(logits.size(0), device=device)
            loss = 0.5 * (ce_loss_fn(logits, labels) + ce_loss_fn(logits.T, labels))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_nce += loss.item()
            steps_nce += 1
            if steps_nce % 5 == 0:
                print(f"  [Epoch {epoch} InfoNCE {steps_nce}/{max_steps_per_stage}] loss={loss.item():.4f} ({time.time() - t_start:.1f}s)", flush=True)

        # Stage B: Cosine Similarity MSE calibration on graded STS-B scores
        total_mse = 0.0
        steps_mse = 0
        for step_idx, (s1_batch, s2_batch, score_batch) in enumerate(all_loader):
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
            if steps_mse % 5 == 0:
                print(f"  [Epoch {epoch} CosineMSE {steps_mse}/{max_steps_per_stage}] loss={loss.item():.4f} ({time.time() - t_start:.1f}s)", flush=True)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"InfoNCE Loss: {total_nce / max(1, steps_nce):.4f} | "
            f"Cosine MSE Loss: {total_mse / max(1, steps_mse):.4f} | "
            f"Elapsed: {time.time() - t_start:.1f}s"
        )

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nSaved fine-tuned BERT Mean-Pool model to '{output_dir}' in {time.time() - t_start:.1f}s!")
    return output_dir


def main():
    model_dir = "models/bert_finetuned_meanpool"
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        finetune(output_dir=model_dir)
    else:
        print(f"Found existing fine-tuned BERT model at '{model_dir}'. Skipping training.")
        print("(Delete the folder if you want to retrain from scratch.)")

    ref_df = pd.read_csv("reference_sentences.csv")
    query_df = pd.read_csv("queries.csv")

    print("\nRunning fine-tuned BERT (Mean Pool) on 100 reference sentences & 20 queries...")
    matcher = BERTMatcher(model_name=model_dir, pooling="mean")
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
    out_path = os.path.join("result_csv", "bert_finetuned_results.csv")
    pd.DataFrame(flat_results).to_csv(out_path, index=False)
    print("\n" + "=" * 70)
    print(f"Fine-tuned BERT results saved to '{out_path}'")
    print("=" * 70)


if __name__ == "__main__":
    main()
