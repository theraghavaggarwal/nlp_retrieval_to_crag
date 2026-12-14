# MARIA — Multi-workspace Adaptive Retrieval Intelligent Agent

**MARIA** (**M**ulti-workspace **A**daptive **R**etrieval **I**ntelligent **A**gent) is an offline RAG platform, control plane, and 3-phase NLP benchmark suite:
1. **Phase 1 — Semantic Sentence Matching & Contrastive Fine-Tuning**: Benchmarks 11 lexical, static-embedding, and transformer retrieval paradigms on 100-sentence and 500-sentence (20-domain) corpora.
2. **Phase 2 — Offline Local Hybrid RAG**: Ingests 10 Wikipedia articles, benchmarks 4 chunking strategies, combines `TF-IDF + BM25 + all-MiniLM-L6-v2` via Reciprocal Rank Fusion (RRF), adds a Cross-Encoder reranker (`ms-marco-MiniLM-L-6-v2`), query expansion, and grounded answer generation using local Ollama (`llama3.2:3b`), validated with a 5-configuration ablation study.
3. **Phase 3 — Meta CRAG Benchmark**: Evaluates `VanillaOllamaModel` vs. `LocalHybridCRAGModel` on Meta's CRAG `dev_data.jsonl.bz2` sample using `+1` (Correct) / `0` (Missing) / `-1` (Hallucination) scoring.

All results are visualized in a local **5-tab Interactive Dashboard** ([`app.py`](app.py)).

---

## Requirements & Setup (Windows PowerShell)

- **Python 3.11** (`.venv`) with packages from [`requirements.txt`](requirements.txt)
- **Ollama** installed locally with `llama3.2:3b` pulled (`ollama pull llama3.2:3b`) and running (`ollama serve` on `127.0.0.1:11434`) for Phase 2, Phase 3, and the Live RAG tab.
- **Hugging Face Cache**: Base models (`bert-base-uncased`, `deepset/bert-base-cased-squad2`, `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) cached locally so scripts run offline.

```powershell
# 1. Create & activate virtual environment (first-time setup)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Pull local SLM for Phase 2 & Phase 3
ollama pull llama3.2:3b
```

---

## How to Run Each Phase

### Phase 1: Semantic Sentence Matching (11 Models, 100 & 500 Sentences)

**What it does**: Generates datasets (`main.py`, `generate_scaled_dataset.py`), fine-tunes BERT & BERT-QA with Attention-Masked Mean Pooling + InfoNCE/Cosine MSE loss (`finetune_bert.py`, `finetune_bert_qa.py`), and benchmarks all models (`compare.py`, `compare_scaled.py`).

```powershell
# Quick run: 100-sentence & 500-sentence benchmarks (uses existing checkpoints)
.\.venv\Scripts\python.exe run_all.py --quick

# Full Phase 1 run: executes all standalone model scripts + both benchmarks
.\.venv\Scripts\python.exe run_all.py

# Force retraining of BERT & BERT-QA checkpoints from scratch
.\.venv\Scripts\python.exe run_all.py --quick --retrain
```

**Outputs saved in `result_csv/`**:
- `model_comparison_metrics.csv`, `query_level_comparison.csv` (100-sentence benchmark)
- `model_comparison_metrics_500.csv`, `query_level_comparison_500.csv` (500-sentence, 20-domain benchmark)
- Individual standalone prediction CSVs (`tfidf_results.csv`, `bm25_results.csv`, `baai_results.csv`, etc.)

---

### Phase 2: Offline Local Hybrid RAG & Ablation Study

**What it does**: Downloads 10 Wikipedia articles (`ingest_wiki.py`), compares 4 chunking strategies (`chunking_bench.py`: `fixed_overlap`, `sentence_window`, `recursive`, `semantic`), indexes chunks with `TF-IDF + BM25 + all-MiniLM-L6-v2` RRF + Cross-Encoder reranking (`hybrid_retriever.py`), runs end-to-end RAG with `llama3.2:3b` (`rag_pipeline.py`), and runs the 5-config ablation study (`rag_ablation.py`).

```powershell
# Step 1 (if rebuilding corpus/chunks from scratch)
.\.venv\Scripts\python.exe ingest_wiki.py
.\.venv\Scripts\python.exe chunking_bench.py

# Step 2: Run Phase 1 + Phase 2 RAG & Ablation benchmarks together
.\.venv\Scripts\python.exe run_all.py --quick --rag

# Or run Phase 2 scripts directly:
.\.venv\Scripts\python.exe rag_pipeline.py
.\.venv\Scripts\python.exe rag_ablation.py

# Interactive terminal Q&A or single-query mode:
.\.venv\Scripts\python.exe rag_pipeline.py --interactive
.\.venv\Scripts\python.exe rag_pipeline.py --query "How does a qubit differ from a classical bit?"
```

**Outputs saved in `result_csv/`**:
- `rag_chunking_comparison.csv`, `rag_qa_results.csv`
- `rag_ablation_metrics.csv`, `rag_ablation_details.csv`

---

### Phase 3: Meta CRAG Benchmark

**What it does**: Evaluates `VanillaOllamaModel` (No-RAG baseline) vs. `LocalHybridCRAGModel` (HTML extraction + recursive chunking + Hybrid RRF + Cross-Encoder reranker + corrective `"i don't know"` abstention guard + `llama3.2:3b`) on `CRAG-main/CRAG-main/example_data/dev_data.jsonl.bz2` using Meta's official `+1 / 0 / -1` CRAG scoring formula.

```powershell
.\.venv\Scripts\python.exe run_crag_benchmark.py
```

**Outputs saved in `crag_results/`**:
- `crag_benchmark_summary.csv`
- `crag_predictions_details.csv`
- `crag_final_report.txt`

---

### Interactive 5-Tab Dashboard (`app.py`)

Launches a local web UI (`http://127.0.0.1:8000`) covering **Overview**, **Phase 1: Models**, **Phase 2: Chunking & Ablation**, **Meta CRAG Benchmark**, and **Live Local RAG** (requires Ollama running for live queries):

```powershell
.\.venv\Scripts\python.exe app.py
```

Open **http://localhost:8000** in your browser (`Ctrl+C` to stop).

---

## Architecture: From Product to Generalized Platform (`rag_platform/`)

Originally built as a 3-phase benchmark product, the codebase now exposes a **generalized, multi-workspace RAG Platform** ([`rag_platform/`](rag_platform/__init__.py)) so any user or developer can bring their own documents and swap pipeline components:

- **Multi-Workspace Isolation**: Create independent knowledge bases (`workspaces/<name>/`) alongside the default `wikipedia_10` workspace.
- **Pluggable Registry (`rag_platform/registry.py`)**: Register custom chunkers (`@register_chunker`), retrievers (`@register_retriever`), rerankers (`@register_reranker`), or LLM providers (`@register_llm`).
- **Universal Ingestion (`rag_platform/ingestion.py`)**: Ingest raw text or `.txt`, `.md`, `.csv`, `.json`, and `.pdf` files.
- **Platform Studio UI & REST API (`app.py`)**: `GET /api/workspaces`, `POST /api/workspaces`, `POST /api/workspaces/ingest`, and `POST /api/ask`.

```python
from rag_platform import RAGPlatform, PipelineConfig

plat = RAGPlatform()
ws = plat.create_workspace("my_docs", PipelineConfig(chunking_strategy="recursive"))
ws.ingest_file("notes.md")
result = ws.query("Summarize the key findings")
print(result["answer"])
```

---

## Project Map

- `tfidf.py`, `bm25.py`, `word2vec.py`, `glove.py`, `bert.py`, `sbert.py`, `baai.py`, `bert_qa.py`, `llm_baseline.py`: Phase 1 retrieval implementations.
- `finetune_bert.py`, `finetune_bert_qa.py`: Contrastive InfoNCE + Cosine MSE encoder fine-tuning.
- `compare.py`, `compare_scaled.py`: 100-sentence and 500-sentence multi-model benchmarks.
- `run_all.py`, `run_all.bat`, `run_all.ps1`: Automated Phase 1 + optional Phase 2 (`--rag`) runners.
- `ingest_wiki.py`, `chunking_bench.py`, `hybrid_retriever.py`, `rag_pipeline.py`, `rag_ablation.py`: Phase 2 local RAG pipeline and ablation study.
- `run_crag_benchmark.py`, `CRAG-main/CRAG-main/models/local_crag_models.py`: Phase 3 Meta CRAG integration.
- `app.py`: Local 5-tab interactive dashboard.
- `result_csv/` & `crag_results/`: Isolated output directories keeping the root code directory clean.

---

## Evaluation Caveats

- **Small local evaluations**: The 500-sentence benchmark (50 queries), Wikipedia RAG evaluation (10–15 queries), and Meta CRAG `dev_data` sample (10 queries) are local prototypes; latency and generative outputs vary by hardware and model run.
- **BERT-QA fine-tuning overlap**: `finetune_bert_qa.py` includes domain pairs from the benchmark dataset, so its scores are not an independent held-out test estimate.
- **LLM Baseline (`llm_baseline.py`)**: Uses predefined rankings and simulated latency rather than calling an external cloud API.
- **CRAG Judge**: Non-exact answers in `run_crag_benchmark.py` are graded by local `llama3.2:3b` rather than GPT-4, which introduces minor run-to-run variance.
- **Local-only Dashboard**: `app.py` binds to `127.0.0.1` without authentication and is intended solely for local demonstration.
