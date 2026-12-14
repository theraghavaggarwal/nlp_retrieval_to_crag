
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import argparse
import pandas as pd
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rag_platform import (
    RAGPlatform,
    PipelineConfig,
    CHUNKER_REGISTRY,
    RERANKER_REGISTRY,
    LLM_REGISTRY,
)

RESULTS_DIR = "result_csv"
CRAG_RESULTS_DIR = "crag_results"

PLATFORM: RAGPlatform | None = None


def get_platform() -> RAGPlatform:
    global PLATFORM
    if PLATFORM is None:
        PLATFORM = RAGPlatform()
    return PLATFORM


def load_csv_records(filename: str, directory: str = RESULTS_DIR) -> list[dict]:
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    return df.fillna("N/A").to_dict(orient="records")


def get_dashboard_data() -> dict:
    return {
        "metrics_500": load_csv_records("model_comparison_metrics_500.csv"),
        "queries_500": load_csv_records("query_level_comparison_500.csv"),
        "chunking": load_csv_records("rag_chunking_comparison.csv"),
        "ablation": load_csv_records("rag_ablation_metrics.csv"),
        "rag_qa": load_csv_records("rag_qa_results.csv"),
        "crag_summary": load_csv_records("crag_benchmark_summary.csv", CRAG_RESULTS_DIR),
        "crag_details": load_csv_records("crag_predictions_details.csv", CRAG_RESULTS_DIR),
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NLP Sentence Matching &amp; Local RAG Dashboard</title>
<style>
  :root {
    --bg: #f8fafc; --surface: #ffffff; --card: #ffffff; --border: #e2e8f0;
    --text: #0f172a; --muted: #475569; --accent: #2563eb; --accent2: #7c3aed;
    --green: #059669; --amber: #d97706; --red: #dc2626;
  }
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  .topbar {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 60%, #4f46e5 100%);
    border-bottom: 1px solid #1d4ed8; box-shadow: 0 4px 12px rgba(30, 58, 138, 0.14);
    padding: 16px 28px; display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 14px; position: sticky; top: 0; z-index: 20;
  }
  .brand h1 { margin: 0; font-size: 20px; color: #ffffff; letter-spacing: -0.3px; }
  .brand p { margin: 2px 0 0; font-size: 12.5px; color: #dbeafe; }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .tab-btn {
    background: rgba(255, 255, 255, 0.14); color: #eff6ff; border: 1px solid rgba(255, 255, 255, 0.25);
    padding: 8px 16px; border-radius: 8px; font-size: 13.5px; font-weight: 600; cursor: pointer;
    transition: all 0.15s;
  }
  .tab-btn:hover { background: rgba(255, 255, 255, 0.25); color: #ffffff; }
  .tab-btn.active { background: #ffffff; color: #1e3a8a; border-color: #ffffff; box-shadow: 0 2px 6px rgba(0,0,0,0.12); }
  .container { max-width: 1280px; margin: 0 auto; padding: 24px; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; animation: fadeIn 0.22s ease-out; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
  .studio-hero {
    background: linear-gradient(135deg, #eff6ff 0%, #f5f3ff 100%);
    border: 1px solid #bfdbfe; border-left: 5px solid var(--accent);
    border-radius: 14px; padding: 18px 22px; margin-bottom: 20px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;
  }
  .studio-hero h2 { margin: 0 0 4px; font-size: 18px; color: #1e3a8a; }
  .studio-hero p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.5; max-width: 740px; }
  .phase-banner {
    background: #ffffff; border: 1px solid var(--border); border-left: 5px solid var(--accent2);
    border-radius: 12px; padding: 14px 18px; margin-bottom: 18px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  }
  .phase-banner h3 { margin: 0 0 4px; font-size: 15px; color: #1e3a8a; }
  .phase-banner p { margin: 0; font-size: 13px; color: var(--muted); line-height: 1.5; }
  .grid-studio { display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; align-items: start; }
  @media (max-width: 980px) { .grid-studio { grid-template-columns: 1fr; } }

  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 22px; }
  .kpi {
    background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px;
    border-top: 4px solid var(--accent); box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
  }
  .kpi:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(37, 99, 235, 0.10); }
  .kpi.green { border-top-color: var(--green); }
  .kpi.amber { border-top-color: var(--amber); }
  .kpi.purple { border-top-color: var(--accent2); }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 700; letter-spacing: 0.6px; }
  .kpi-val { font-size: 30px; font-weight: 800; margin: 6px 0 4px; color: var(--text); letter-spacing: -0.5px; }
  .kpi-sub { font-size: 12.5px; color: var(--muted); }
  .status-strip {
    background: #ffffff; border-bottom: 1px solid var(--border); padding: 8px 28px;
    display: flex; gap: 20px; align-items: center; font-size: 12.5px; color: var(--muted); flex-wrap: wrap;
  }
  .dot-live {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10b981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2); margin-right: 6px;
  }
  .ws-pills { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
  .ws-pill {
    padding: 6px 12px; border-radius: 8px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    border: 1px solid #cbd5e1; background: #f8fafc; color: #334155; transition: all 0.15s;
  }
  .ws-pill:hover { border-color: #2563eb; color: #1d4ed8; }
  .ws-pill.active { background: #2563eb; color: #ffffff; border-color: #2563eb; }
  .cite-tag {
    display: inline-block; background: #dbeafe; color: #1e40af; font-weight: 700;
    font-size: 12px; padding: 1px 6px; border-radius: 5px; margin: 0 1px;
  }

  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 20px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04); transition: border-color 0.2s, box-shadow 0.2s;
  }
  .card:hover { border-color: #cbd5e1; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07); }
  .card h2 { margin: 0 0 14px; font-size: 16.5px; color: #1e3a8a; display: flex; justify-content: space-between; align-items: center; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }

  .bar-row { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; font-size: 13px; }
  .bar-label { width: 220px; flex-shrink: 0; color: var(--text); font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar-track { flex: 1; height: 22px; background: #f1f5f9; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #2563eb, #38bdf8); border-radius: 5px; transition: width 0.4s ease; }
  .bar-fill.green { background: linear-gradient(90deg, #059669, #34d399); }
  .bar-fill.purple { background: linear-gradient(90deg, #7c3aed, #a78bfa); }
  .bar-val { width: 95px; text-align: right; font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }
  th { background: #f1f5f9; color: #334155; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.4px; font-weight: 700; }
  tr:hover td { background: #f8fafc; }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
  .pill.ok { background: #d1fae5; color: #065f46; }
  .pill.bad { background: #fee2e2; color: #991b1b; }
  .pill.info { background: #dbeafe; color: #1e40af; }

  .controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 14px; }
  label.lbl { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; font-weight: 700; text-transform: uppercase; }
  select, input[type="text"], textarea {
    width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid #cbd5e1;
    background: #ffffff; color: var(--text); font-size: 14px; transition: border-color 0.15s, box-shadow 0.15s;
  }
  select:focus, input[type="text"]:focus, textarea:focus {
    outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14);
  }
  .toggles { display: flex; gap: 20px; flex-wrap: wrap; margin-bottom: 14px; }
  .toggle-item { display: flex; align-items: center; gap: 8px; font-size: 13.5px; cursor: pointer; font-weight: 500; }
  .query-row { display: flex; gap: 10px; }
  .query-row input { flex: 1; font-size: 14.5px; padding: 11px 14px; }
  button.primary {
    background: linear-gradient(135deg, #2563eb, #4f46e5); color: #ffffff; font-weight: 700; border: none;
    border-radius: 8px; padding: 10px 22px; font-size: 14px; cursor: pointer; box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
  }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
  .chip {
    background: #eff6ff; border: 1px solid #bfdbfe; color: #1d4ed8;
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .chip:hover { background: #dbeafe; border-color: #3b82f6; }
  .chunk-card { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 12px; margin-bottom: 10px; font-size: 13px; line-height: 1.5; }
  .answer-box { line-height: 1.65; font-size: 14.5px; white-space: pre-wrap; color: var(--text); }
  .hidden { display: none; }
  .scroll-x { overflow-x: auto; }
  .qa-card { background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid var(--green); border-radius: 8px; padding: 14px; margin-bottom: 12px; }
  .qa-q { font-weight: 700; color: #1e3a8a; margin-bottom: 6px; font-size: 14px; }
  .qa-a { color: var(--text); font-size: 13.5px; line-height: 1.55; }
  .funnel { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-top: 8px; }
  .funnel-step {
    background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid var(--accent);
    border-radius: 8px; padding: 12px 14px;
  }
  .funnel-step h4 { margin: 0 0 4px; font-size: 13.5px; color: var(--accent); }
  .funnel-step p { margin: 0; font-size: 12.5px; color: var(--muted); line-height: 1.45; }
  .stacked-bar { display: flex; height: 22px; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); background: #f1f5f9; flex: 1; }
  .seg-ok { background: #10b981; }
  .seg-miss { background: #3b82f6; }
  .seg-bad { background: #ef4444; }
  .spinner {
    display: inline-block; width: 14px; height: 14px; border: 2px solid #cbd5e1;
    border-top-color: var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite; vertical-align: middle; margin-right: 6px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .btn-sm {
    background: rgba(255, 255, 255, 0.92); color: #1e3a8a; border: 1px solid #cbd5e1; border-radius: 6px;
    padding: 5px 11px; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  .btn-sm:hover { background: #ffffff; border-color: #2563eb; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <h1>RAG Platform Studio &amp; NLP Benchmark Suite</h1>
    <p>Live Multi-Workspace Hybrid RAG (Ollama llama3.2:3b) &bull; Phase 1: 11-Model Study &bull; Phase 2: Chunking &amp; Ablation &bull; Meta CRAG</p>
  </div>
  <div class="tabs">
    <button class="tab-btn active" data-tab="rag" onclick="switchTab('rag', this)">Live RAG Studio</button>
    <button class="tab-btn" data-tab="overview" onclick="switchTab('overview', this)">Overview</button>
    <button class="tab-btn" data-tab="phase1" onclick="switchTab('phase1', this)">Phase 1: Models</button>
    <button class="tab-btn" data-tab="phase2" onclick="switchTab('phase2', this)">Phase 2: Chunking &amp; Ablation</button>
    <button class="tab-btn" data-tab="crag" onclick="switchTab('crag', this)">Meta CRAG Benchmark</button>
    <button class="btn-sm" onclick="initDashboard()" title="Reload CSV metrics from disk">&#x21bb; Refresh</button>
  </div>
</div>

<div class="status-strip">
  <span><span class="dot-live"></span><b>RAG Platform Online</b></span>
  <span>SLM Engine: <b>Ollama llama3.2:3b</b> (Local Offline)</span>
  <span>Active Workspaces: <b id="strip-ws-count">1</b></span>
  <span>Pipeline: <b>TF-IDF + BM25 + MiniLM (RRF) &rarr; Cross-Encoder Reranker</b></span>
</div>

<div class="container">
  <div id="tab-overview" class="tab-panel">
    <div class="phase-banner">
      <h3>Architecture &amp; End-to-End Research Summary</h3>
      <p>How this project evolved from a 11-model sentence-matching benchmark (Phase 1) into a chunked Hybrid RRF + Cross-Encoder RAG pipeline (Phase 2), validated on Meta's CRAG benchmark (Phase 3), and generalized into a multi-workspace RAG Platform.</p>
    </div>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Phase 1 Best Hit@1 (500-Set)</div>
        <div class="kpi-val" id="kpi-p1-hit1">74.0%</div>
        <div class="kpi-sub">SBERT &amp; Contrastive Fine-Tuned BERT</div>
      </div>
      <div class="kpi green">
        <div class="kpi-label">Fine-Tuning Lift vs Raw BERT</div>
        <div class="kpi-val">+22.0%</div>
        <div class="kpi-sub">52.0% &rarr; 74.0% Hit@1 (MRR 0.614 &rarr; 0.787)</div>
      </div>
      <div class="kpi purple">
        <div class="kpi-label">Phase 2 Best Chunking</div>
        <div class="kpi-val" id="kpi-chunk-best">100.0%</div>
        <div class="kpi-sub">Recursive Splitting (1,798 chunks, 0.997 Conf)</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-label">Full Local RAG Accuracy</div>
        <div class="kpi-val" id="kpi-rag-acc">100.0%</div>
        <div class="kpi-sub">Passage Hit@4: 100% &bull; Citation Rate: 93.3%</div>
      </div>
      <div class="kpi green">
        <div class="kpi-label">Meta CRAG Score</div>
        <div class="kpi-val" id="kpi-crag-score">0.30</div>
        <div class="kpi-sub">+50% vs Vanilla (0.20) &bull; Hallucinations halved</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Phase 1 Highlights (500 Sentences, 20 Domains)</h2>
        <div id="ov-p1-bars"></div>
      </div>
      <div class="card">
        <h2>Phase 2 Ablation Lift (Passage Hit@1 vs Hit@4)</h2>
        <div id="ov-abl-bars"></div>
      </div>
    </div>

    <div class="card">
      <h2>3-Stage Hybrid RAG &amp; CRAG Architecture Funnel</h2>
      <div class="funnel">
        <div class="funnel-step">
          <h4>1. Ingestion &amp; Chunking</h4>
          <p>10 Wikipedia articles (97,024 words) split via <b>Recursive</b> chunking (1,798 chunks, <b>100% Art Hit@1</b>).</p>
        </div>
        <div class="funnel-step" style="border-left-color:var(--accent2)">
          <h4 style="color:var(--accent2)">2. Hybrid Retrieval (RRF)</h4>
          <p>Fuses <b>TF-IDF + BM25</b> (exact terms) + <b>MiniLM-L6-v2</b> (semantics) in ~37 ms to pull Top-15 candidates.</p>
        </div>
        <div class="funnel-step" style="border-left-color:var(--green)">
          <h4 style="color:var(--green)">3. Cross-Encoder Reranker</h4>
          <p><b>ms-marco-MiniLM-L-6-v2</b> filters Top-15 &rarr; Top-4, lifting Passage Hit@1 to <b>86.7%</b> &amp; Hit@4 to <b>100%</b>.</p>
        </div>
        <div class="funnel-step" style="border-left-color:var(--amber)">
          <h4 style="color:var(--amber)">4. CRAG Guard + Ollama SLM</h4>
          <p><b>llama3.2:3b</b> expands queries, abstains on low confidence (<b>-50% hallucinations</b>), &amp; cites <code>[Doc X]</code>.</p>
        </div>
      </div>
    </div>
  </div>

  <div id="tab-phase1" class="tab-panel">
    <div class="phase-banner">
      <h3>Phase 1: 11-Model Sentence Retrieval Benchmark (500 Sentences &bull; 50 Queries)</h3>
      <p>Evaluated lexical baselines (TF-IDF, BM25), raw &amp; contrastive fine-tuned BERT variants, Sentence-Transformers (MiniLM, BGE-small), and an LLM baseline across 20 domains. Contrastive fine-tuning lifted BERT Hit@1 by +22.0% (52.0% &rarr; 74.0%), while MiniLM-L6-v2 delivered the best speed-accuracy sweet spot.</p>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>
          500-Sentence Benchmark
          <select id="p1-metric-sel" style="width:165px;font-size:13px" onchange="renderPhase1Bars()">
            <option value="Hit@1">Sort by Hit@1 (%)</option>
            <option value="Hit@3">Sort by Hit@3 (%)</option>
            <option value="Hit@5">Sort by Hit@5 (%)</option>
            <option value="MRR">Sort by MRR</option>
          </select>
        </h2>
        <div id="p1-bars"></div>
      </div>
      <div class="card">
        <h2>Speed vs. Accuracy Sweet Spot (Latency vs. Hit@1)</h2>
        <div id="p1-scatter"></div>
      </div>
    </div>

    <div class="card scroll-x">
      <h2>Full 500-Sentence Scorecard</h2>
      <table id="p1-table"></table>
    </div>

    <div class="card scroll-x">
      <h2>
        Query-by-Query Match Explorer (50 Queries)
        <input type="text" id="q-search" placeholder="Filter queries or category..." style="width:260px;font-size:13px" oninput="renderQueryExplorer()" />
      </h2>
      <table id="q-table"></table>
    </div>
  </div>

  <div id="tab-phase2" class="tab-panel">
    <div class="phase-banner">
      <h3>Phase 2: Document Chunking &amp; Hybrid RAG Ablation (10 Wikipedia Articles &bull; 97,024 Words)</h3>
      <p>Compared 4 chunking strategies (Recursive, Fixed Overlap, Sentence Window, Semantic) and ran a 5-configuration ablation study proving that combining Query Expansion + Hybrid RRF (TF-IDF + BM25 + MiniLM) + Cross-Encoder Reranking reaches 100.0% Passage Hit@4.</p>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>4 Chunking Strategies Comparison</h2>
        <div id="chunk-bars"></div>
        <div class="scroll-x" style="margin-top:14px"><table id="chunk-table"></table></div>
      </div>
      <div class="card">
        <h2>5-Config RAG Ablation Study (15 Diverse Queries)</h2>
        <div id="abl-bars"></div>
        <div class="scroll-x" style="margin-top:14px"><table id="abl-table"></table></div>
      </div>
    </div>

    <div class="card">
      <h2>Verified Local RAG Q&amp;A Outputs (Ollama llama3.2:3b)</h2>
      <div id="qa-cards"></div>
    </div>
  </div>

  <div id="tab-crag" class="tab-panel">
    <div class="phase-banner">
      <h3>Phase 3: Meta CRAG Benchmark &amp; False-Premise Guard (+1 / 0 / -1 Scoring)</h3>
      <p>Evaluated on Meta's Comprehensive RAG Benchmark (dev_data.jsonl.bz2), where hallucinations are penalized (-1) and honest abstention is neutral (0). Adding our Cross-Encoder confidence guard cut hallucinations by 50% and boosted the net CRAG score from 0.20 to 0.30.</p>
    </div>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Vanilla Ollama CRAG Score</div>
        <div class="kpi-val" id="crag-van-score">0.20</div>
        <div class="kpi-sub">Correct: 4 &bull; Missing: 4 &bull; Hallucination: 2</div>
      </div>
      <div class="kpi green">
        <div class="kpi-label">Local Hybrid CRAG Score</div>
        <div class="kpi-val" id="crag-hyb-score">0.30</div>
        <div class="kpi-sub">Correct: 4 &bull; Missing: 5 &bull; Hallucination: 1</div>
      </div>
      <div class="kpi purple">
        <div class="kpi-label">Hallucination Reduction</div>
        <div class="kpi-val">-50%</div>
        <div class="kpi-sub">20.0% &rarr; 10.0% (False-premise guard worked)</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-label">Dataset Evaluated</div>
        <div class="kpi-val">10 Qs</div>
        <div class="kpi-sub">Meta CRAG dev_data.jsonl.bz2 (+1 / 0 / -1)</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>CRAG Net Score Comparison (-1 to +1)</h2>
        <div id="crag-bars"></div>
      </div>
      <div class="card scroll-x">
        <h2>Official CRAG Benchmark Scorecard</h2>
        <table id="crag-table"></table>
      </div>
    </div>

    <div class="card scroll-x">
      <h2>
        Meta CRAG Query-by-Query Predictions
        <div style="display:flex;gap:8px">
          <select id="crag-model-filter" style="width:210px;font-size:13px" onchange="renderCRAGDetails()">
            <option value="ALL">All Models</option>
            <option value="Vanilla">Vanilla Ollama (No-RAG)</option>
            <option value="Hybrid">Local Hybrid CRAG</option>
          </select>
          <select id="crag-grade-filter" style="width:170px;font-size:13px" onchange="renderCRAGDetails()">
            <option value="ALL">All Grades</option>
            <option value="CORRECT">CORRECT (+1)</option>
            <option value="MISSING">MISSING (0)</option>
            <option value="HALLUCINATION">HALLUCINATION (-1)</option>
          </select>
        </div>
      </h2>
      <table id="crag-details-table"></table>
    </div>
  </div>

  <div id="tab-rag" class="tab-panel active">
    <div class="studio-hero">
      <div>
        <h2>Live Hybrid RAG Platform Studio</h2>
        <p>Ask grounded questions across any workspace using <b>TF-IDF + BM25 + MiniLM (RRF)</b>, <b>Cross-Encoder Reranking</b>, and local <b>Ollama llama3.2:3b</b>, or ingest custom documents into an isolated workspace. Want to see how the pipeline was benchmarked? Explore the phases below.</p>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="btn-sm" onclick="switchTabById('overview')">Overview</button>
        <button class="btn-sm" onclick="switchTabById('phase1')">Phase 1: Models</button>
        <button class="btn-sm" onclick="switchTabById('phase2')">Phase 2: Chunking</button>
        <button class="btn-sm" onclick="switchTabById('crag')">Meta CRAG</button>
      </div>
    </div>

    <div class="grid-studio">
      <div class="card">
        <h2>1. Query Any Workspace (Hybrid RRF + Reranker + SLM)</h2>
        <div id="ws-pills" class="ws-pills"></div>
        <div class="controls">
          <div>
            <label class="lbl">Active Workspace</label>
            <select id="ws-select"></select>
          </div>
          <div>
            <label class="lbl">Retrieval Mode</label>
            <select id="mode">
              <option value="full" selected>Hybrid (TF-IDF + BM25 + MiniLM RRF)</option>
              <option value="dense">Dense Only (MiniLM-L6-v2)</option>
              <option value="lexical">Lexical Only (TF-IDF + BM25)</option>
            </select>
          </div>
        </div>

        <div class="toggles">
          <label class="toggle-item"><input type="checkbox" id="expand" checked /> Query Expansion (SLM)</label>
          <label class="toggle-item"><input type="checkbox" id="rerank" checked /> Cross-Encoder Reranker (ms-marco-MiniLM)</label>
        </div>

        <div class="query-row">
          <input type="text" id="query" placeholder="Ask any question against the selected workspace..." />
          <button class="primary" id="askBtn" onclick="askRAG()">Ask Platform</button>
        </div>

        <div class="presets">
          <span class="chip" onclick="setQ('Why did global temperatures stay mostly flat before 1970?')">Climate dimming pre-1970</span>
          <span class="chip" onclick="setQ('How does a qubit differ from a classical bit?')">Qubit vs Classical bit</span>
          <span class="chip" onclick="setQ('What role did ARPANET play in the history of the Internet?')">ARPANET &amp; Internet</span>
          <span class="chip" onclick="setQ('What are the four terrestrial planets in the Solar System?')">Terrestrial Planets</span>
        </div>
      </div>

      <div class="card">
        <h2>2. Workspace &amp; Custom Document Ingestion</h2>
        <div class="controls">
          <div>
            <label class="lbl">New Workspace Name</label>
            <input type="text" id="new-ws-name" placeholder="e.g. company_policies" />
          </div>
          <div>
            <label class="lbl">Chunker Plugin</label>
            <select id="new-ws-chunker">
              <option value="recursive" selected>recursive</option>
              <option value="semantic">semantic</option>
              <option value="sentence_window">sentence_window</option>
              <option value="fixed_overlap">fixed_overlap</option>
            </select>
          </div>
        </div>
        <div style="margin-bottom:10px">
          <label class="lbl">Document Title</label>
          <input type="text" id="ingest-title" placeholder="e.g. HR Leave Policy 2026" />
        </div>
        <div style="margin-bottom:10px">
          <label class="lbl">Paste Text or Local File Path (.txt, .md, .csv, .json, .pdf)</label>
          <textarea id="ingest-body" rows="4" placeholder="Paste any custom knowledge base text here..."></textarea>
        </div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
          <button class="primary" onclick="createAndIngest()">Create / Ingest into Workspace</button>
          <span id="ingest-status" style="font-size:13px;color:var(--green);font-weight:600"></span>
        </div>
      </div>
    </div>

    <div id="status" class="hidden" style="color:var(--amber);margin-bottom:14px;font-weight:600">
      <span class="spinner"></span>Running Hybrid Retrieval + Cross-Encoder Reranker + Ollama llama3.2:3b...
    </div>

    <div id="rag-results" class="grid-2 hidden">
      <div class="card">
        <h2 style="color:var(--green)">
          <span>SLM Grounded Answer (llama3.2:3b) <span id="confBadge" class="pill ok" style="margin-left:6px"></span></span>
          <button class="btn-sm" onclick="copyAnswer()">Copy Answer</button>
        </h2>
        <div id="expandedBox" style="margin-bottom:10px;font-size:12.5px;color:var(--muted)"></div>
        <div id="answerBox" class="answer-box"></div>
        <div id="timingsBox" style="display:flex;gap:8px;flex-wrap:wrap;margin-top:14px"></div>
      </div>
      <div class="card">
        <h2>Retrieved &amp; Reranked Context [Top-4]</h2>
        <div id="chunksBox"></div>
      </div>
    </div>
  </div>
</div>

<script>
let DASH = null;

function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}
function switchTabById(id) {
  const btn = document.querySelector(`.tab-btn[data-tab="${id}"]`);
  switchTab(id, btn);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function initDashboard() {
  const res = await fetch('/api/dashboard-data');
  DASH = await res.json();
  renderOverview();
  renderPhase1Bars();
  renderPhase1Scatter();
  renderPhase1Table();
  renderQueryExplorer();
  renderPhase2();
  renderCRAG();
  await loadWorkspaces();
}

async function loadWorkspaces() {
  const res = await fetch('/api/workspaces');
  const data = await res.json();
  const list = data.workspaces || [];
  document.getElementById('strip-ws-count').textContent = list.length;
  const sel = document.getElementById('ws-select');
  sel.innerHTML = list.map(w =>
    `<option value="${w.name}">${w.name} (${w.num_chunks} chunks | ${w.config.chunking_strategy})</option>`
  ).join('') || '<option value="">No workspaces yet</option>';
  renderWorkspacePills(list);
}

function renderWorkspacePills(list) {
  const cur = document.getElementById('ws-select').value;
  document.getElementById('ws-pills').innerHTML = list.map(w =>
    `<span class="ws-pill ${w.name === cur ? 'active' : ''}" onclick="selectWs('${w.name}')">${w.name} &bull; ${w.num_chunks} chunks</span>`
  ).join('');
}

function selectWs(name) {
  document.getElementById('ws-select').value = name;
  document.querySelectorAll('.ws-pill').forEach(p => {
    p.classList.toggle('active', p.textContent.startsWith(name + ' '));
  });
}

async function createAndIngest() {
  const wsName = document.getElementById('new-ws-name').value.trim();
  const chunker = document.getElementById('new-ws-chunker').value;
  const title = document.getElementById('ingest-title').value.trim() || 'Custom Document';
  const body = document.getElementById('ingest-body').value.trim();
  const st = document.getElementById('ingest-status');
  if (!wsName || !body) { alert('Enter both a workspace name and text/file path.'); return; }
  st.textContent = 'Creating workspace & indexing chunks...';
  try {
    await fetch('/api/workspaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: wsName, chunking_strategy: chunker })
    });
    const ing = await fetch('/api/workspaces/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace: wsName, title, text: body })
    });
    const res = await ing.json();
    if (res.error) throw new Error(res.error);
    st.textContent = `Indexed ${res.chunks_added} chunks into '${res.workspace}'!`;
    await loadWorkspaces();
    document.getElementById('ws-select').value = res.workspace;
  } catch (e) {
    st.textContent = 'Error: ' + e.message;
  }
}

function renderOverview() {
  const m500 = [...DASH.metrics_500].sort((a,b) => b['Hit@1'] - a['Hit@1']);
  document.getElementById('ov-p1-bars').innerHTML = m500.slice(0, 6).map(r => `
    <div class="bar-row">
      <div class="bar-label" title="${r.Model}">${r.Model}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${r['Hit@1']}%"></div></div>
      <div class="bar-val">${r['Hit@1'].toFixed(1)}%</div>
    </div>
  `).join('');

  document.getElementById('ov-abl-bars').innerHTML = DASH.ablation.map(r => `
    <div class="bar-row">
      <div class="bar-label" title="${r.Configuration}">${r.Configuration}</div>
      <div class="bar-track"><div class="bar-fill green" style="width:${r['Passage Hit@1 (%)']}%"></div></div>
      <div class="bar-val">${r['Passage Hit@1 (%)']}% / ${r['Passage Hit@4 (%)']}%</div>
    </div>
  `).join('');
}

function renderPhase1Bars() {
  const metric = document.getElementById('p1-metric-sel').value;
  const rows = [...DASH.metrics_500].sort((a,b) => b[metric] - a[metric]);
  const maxVal = metric === 'MRR' ? 1.0 : 100.0;
  document.getElementById('p1-bars').innerHTML = rows.map(r => {
    const val = r[metric];
    const pct = (val / maxVal) * 100;
    const label = metric === 'MRR' ? val.toFixed(4) : val.toFixed(1) + '%';
    return `
      <div class="bar-row">
        <div class="bar-label" title="${r.Model}">${r.Model}</div>
        <div class="bar-track"><div class="bar-fill purple" style="width:${pct}%"></div></div>
        <div class="bar-val">${label}</div>
      </div>
    `;
  }).join('');
}

function renderPhase1Scatter() {
  const rows = DASH.metrics_500;
  const W = 520, H = 270, pad = 42;
  const maxLat = Math.max(...rows.map(r => r['Latency (ms/query)']), 20);
  const sweetW = Math.max(70, (6 / maxLat) * (W - pad * 2));
  const sweetH = 95;
  const pts = rows.map(r => {
    const x = pad + (r['Latency (ms/query)'] / maxLat) * (W - pad * 2);
    const y = (H - pad) - ((r['Hit@1'] - 45) / 40) * (H - pad * 2);
    const short = r.Model.split(' (')[0].replace('Sentence-Transformers', 'SBERT');
    const col = r['Hit@1'] >= 70 ? '#059669' : '#2563eb';
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6.5" fill="${col}" stroke="#ffffff" stroke-width="2"/>
            <text x="${(x + 9).toFixed(1)}" y="${(y + 3).toFixed(1)}" fill="#0f172a" font-size="10.5" font-weight="600">${short} (${r['Hit@1']}%)</text>`;
  }).join('');
  document.getElementById('p1-scatter').innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:#f8fafc;border-radius:10px;border:1px solid var(--border)">
      <rect x="${pad}" y="${pad}" width="${sweetW.toFixed(1)}" height="${sweetH}" fill="#d1fae5" opacity="0.45" rx="6"/>
      <text x="${pad + 6}" y="${pad + 14}" fill="#065f46" font-size="9.5" font-weight="700">SWEET SPOT (Fast &amp; Accurate)</text>
      <line x1="${pad}" y1="${H-pad}" x2="${W-pad}" y2="${H-pad}" stroke="#94a3b8"/>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H-pad}" stroke="#94a3b8"/>
      <line x1="${pad}" y1="${pad + sweetH}" x2="${W-pad}" y2="${pad + sweetH}" stroke="#cbd5e1" stroke-dasharray="4 4"/>
      <text x="${W/2}" y="${H-10}" fill="#475569" font-size="11" font-weight="600" text-anchor="middle">Query Latency (ms) &rarr;</text>
      <text x="14" y="${H/2}" fill="#475569" font-size="11" font-weight="600" transform="rotate(-90 14,${H/2})" text-anchor="middle">Hit@1 (%) &rarr;</text>
      ${pts}
    </svg>`;
}

function renderPhase1Table() {
  const rows = [...DASH.metrics_500].sort((a,b) => b['Hit@1'] - a['Hit@1']);
  let html = `<tr><th>Model</th><th>Hit@1</th><th>Hit@3</th><th>Hit@5</th><th>MRR</th><th>Latency (ms)</th><th>Index (ms)</th></tr>`;
  rows.forEach(r => {
    html += `<tr>
      <td><b>${r.Model}</b></td>
      <td><span class="pill info">${r['Hit@1'].toFixed(1)}%</span></td>
      <td>${r['Hit@3'].toFixed(1)}%</td>
      <td>${r['Hit@5'].toFixed(1)}%</td>
      <td>${r.MRR.toFixed(4)}</td>
      <td>${r['Latency (ms/query)'].toFixed(2)}</td>
      <td>${r['Indexing/Fit (ms)'].toFixed(1)}</td>
    </tr>`;
  });
  document.getElementById('p1-table').innerHTML = html;
}

function renderQueryExplorer() {
  const filter = (document.getElementById('q-search').value || '').toLowerCase();
  const rows = DASH.queries_500.filter(r =>
    r.query.toLowerCase().includes(filter) || r.category.toLowerCase().includes(filter)
  );
  const cols = ['TF-IDF', 'BM25', 'BERT (Mean Pool - Pretrained)', 'BERT (Mean Pool - Fine-tuned)', 'BAAI BGE (bge-small-en-v1.5)', 'Sentence-Transformers (all-MiniLM-L6-v2)'];
  let html = `<tr><th>ID</th><th>Category</th><th>Query</th><th>Gold</th>
    <th>TF-IDF</th><th>BM25</th><th>Pre BERT</th><th>Fine-Tuned BERT</th><th>BAAI BGE</th><th>SBERT</th></tr>`;
  rows.forEach(r => {
    const gold = r.gold_primary;
    const cells = cols.map(c => {
      const val = r[c] || '';
      const predId = val.split(' ')[0];
      const ok = predId === gold;
      return `<td><span class="pill ${ok ? 'ok' : 'bad'}">${val}</span></td>`;
    }).join('');
    html += `<tr><td><b>${r.query_id}</b></td><td>${r.category}</td><td>${r.query}</td><td><b>${gold}</b></td>${cells}</tr>`;
  });
  document.getElementById('q-table').innerHTML = html;
}

function renderPhase2() {
  document.getElementById('chunk-bars').innerHTML = DASH.chunking.map(r => `
    <div class="bar-row">
      <div class="bar-label">${r['Chunking Strategy']}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${r['Article Hit@1 (%)']}%"></div></div>
      <div class="bar-val">${r['Article Hit@1 (%)']}%</div>
    </div>
  `).join('');

  let chHtml = `<tr><th>Strategy</th><th>Chunks</th><th>Hit@1</th><th>Hit@4</th><th>Conf</th><th>ms</th></tr>`;
  DASH.chunking.forEach(r => {
    chHtml += `<tr><td><b>${r['Chunking Strategy']}</b></td><td>${r['Total Chunks']}</td>
      <td><span class="pill ok">${r['Article Hit@1 (%)']}%</span></td><td>${r['Article Hit@4 (%)']}%</td>
      <td>${r['Avg Rerank Conf']}</td><td>${r['Avg Latency (ms)']}</td></tr>`;
  });
  document.getElementById('chunk-table').innerHTML = chHtml;

  document.getElementById('abl-bars').innerHTML = DASH.ablation.map(r => `
    <div class="bar-row">
      <div class="bar-label" title="${r.Configuration}">${r.Configuration}</div>
      <div class="bar-track"><div class="bar-fill green" style="width:${r['Passage Hit@1 (%)']}%"></div></div>
      <div class="bar-val">${r['Passage Hit@1 (%)']}% Hit@1</div>
    </div>
  `).join('');

  let abHtml = `<tr><th>Config</th><th>Pass Hit@1</th><th>Pass Hit@4</th><th>MRR</th><th>Ret ms</th><th>SLM Fact</th></tr>`;
  DASH.ablation.forEach(r => {
    abHtml += `<tr><td><b>${r.Configuration}</b></td>
      <td>${r['Passage Hit@1 (%)']}%</td><td>${r['Passage Hit@4 (%)']}%</td>
      <td>${r['Passage MRR']}</td><td>${r['Retrieval Latency (ms)']}</td>
      <td>${r['SLM Fact Accuracy (%)'] !== 'N/A' ? '<span class="pill ok">' + r['SLM Fact Accuracy (%)'] + '%</span>' : '—'}</td></tr>`;
  });
  document.getElementById('abl-table').innerHTML = abHtml;

  document.getElementById('qa-cards').innerHTML = DASH.rag_qa.map((r, i) => `
    <div class="qa-card">
      <div class="qa-q">Q${i+1}: ${r.question}
        <span class="pill info" style="margin-left:8px">${r.top1_retrieved_article} (${r.top1_rerank_score})</span>
      </div>
      <div class="qa-a">${r.answer}</div>
    </div>
  `).join('');
}

function renderCRAG() {
  if (!DASH.crag_summary || !DASH.crag_summary.length) return;
  document.getElementById('crag-bars').innerHTML = DASH.crag_summary.map(r => {
    const score = Number(r['CRAG Score (-1 to +1)']);
    const tot = Number(r['Total Queries']) || 10;
    const pOk = (Number(r['Correct (+1)']) / tot) * 100;
    const pMiss = (Number(r['Missing (0)']) / tot) * 100;
    const pBad = (Number(r['Hallucination (-1)']) / tot) * 100;
    return `
      <div class="bar-row">
        <div class="bar-label" title="${r.Model}">${r.Model}</div>
        <div class="stacked-bar" title="Green: Correct (+1) | Blue: Missing (0) | Red: Hallucination (-1)">
          <div class="seg-ok" style="width:${pOk}%"></div>
          <div class="seg-miss" style="width:${pMiss}%"></div>
          <div class="seg-bad" style="width:${pBad}%"></div>
        </div>
        <div class="bar-val">Score: ${score.toFixed(2)}</div>
      </div>
    `;
  }).join('') + `<div style="font-size:11.5px;color:var(--muted);margin-top:8px">
    <span class="pill ok">Green: Correct (+1)</span>
    <span class="pill info">Blue: Missing (0)</span>
    <span class="pill bad">Red: Hallucination (-1)</span>
  </div>`;

  let html = `<tr><th>Model</th><th>+1</th><th>0</th><th>-1</th><th>Acc</th><th>Halluc</th><th>CRAG Score</th><th>ms</th></tr>`;
  DASH.crag_summary.forEach(r => {
    html += `<tr>
      <td><b>${r.Model}</b></td>
      <td><span class="pill ok">${r['Correct (+1)']}</span></td>
      <td><span class="pill info">${r['Missing (0)']}</span></td>
      <td><span class="pill bad">${r['Hallucination (-1)']}</span></td>
      <td>${r['Accuracy (%)']}%</td>
      <td>${r['Hallucination (%)']}%</td>
      <td><b>${Number(r['CRAG Score (-1 to +1)']).toFixed(2)}</b></td>
      <td>${r['Avg Latency (ms)']}</td>
    </tr>`;
  });
  document.getElementById('crag-table').innerHTML = html;
  renderCRAGDetails();
}

function renderCRAGDetails() {
  const mFilt = document.getElementById('crag-model-filter').value;
  const gFilt = document.getElementById('crag-grade-filter').value;
  const rows = (DASH.crag_details || []).filter(r => {
    const okM = mFilt === 'ALL' || r.model.includes(mFilt);
    const okG = gFilt === 'ALL' || r.grade_label.includes(gFilt);
    return okM && okG;
  });
  let html = `<tr><th>Model</th><th>Type</th><th>Query</th><th>Gold Answer</th><th>Prediction</th><th>Grade</th><th>Judge Note</th></tr>`;
  rows.forEach(r => {
    const cls = r.crag_grade === 1 ? 'ok' : (r.crag_grade === 0 ? 'info' : 'bad');
    html += `<tr>
      <td><b>${r.model.includes('Hybrid') ? 'Hybrid CRAG' : 'Vanilla'}</b></td>
      <td>${r.question_type}</td>
      <td>${r.query}</td>
      <td>${r.ground_truth}</td>
      <td>${r.prediction}</td>
      <td><span class="pill ${cls}">${r.grade_label}</span></td>
      <td style="color:var(--muted);font-size:12px">${r.judge_explanation}</td>
    </tr>`;
  });
  document.getElementById('crag-details-table').innerHTML = html;
}

function setQ(q) { document.getElementById('query').value = q; }
function copyAnswer() {
  const txt = document.getElementById('answerBox').textContent;
  if (txt) navigator.clipboard.writeText(txt);
}
document.getElementById('query').addEventListener('keydown', e => { if (e.key === 'Enter') askRAG(); });

async function askRAG() {
  const query = document.getElementById('query').value.trim();
  if (!query) return;
  const btn = document.getElementById('askBtn');
  const status = document.getElementById('status');
  const results = document.getElementById('rag-results');

  btn.disabled = true;
  status.classList.remove('hidden');
  results.classList.add('hidden');

  try {
    const resp = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        workspace: document.getElementById('ws-select').value || 'wikipedia_10',
        mode: document.getElementById('mode').value,
        expand: document.getElementById('expand').checked,
        rerank: document.getElementById('rerank').checked
      })
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    document.getElementById('expandedBox').innerHTML = data.expanded_queries.length
      ? '<b>Expanded Queries:</b> ' + data.expanded_queries.join(' &bull; ')
      : '<b>Query Expansion:</b> Disabled';
    const safeAns = (data.answer || '')
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/\[Doc\s*(\d+)\]/g, '<span class="cite-tag">[Doc $1]</span>');
    document.getElementById('answerBox').innerHTML = safeAns;
    const topScore = (data.chunks && data.chunks[0] && data.chunks[0].rerank_score !== undefined) ? data.chunks[0].rerank_score : 1.0;
    const cb = document.getElementById('confBadge');
    cb.textContent = topScore >= 0.25 ? 'HIGH CONFIDENCE' : 'LOW CONFIDENCE';
    cb.className = 'pill ' + (topScore >= 0.25 ? 'ok' : 'bad');

    const t = data.timings_ms;
    document.getElementById('timingsBox').innerHTML = `
      <span class="pill info">Exp: ${t.query_expansion} ms</span>
      <span class="pill info">Hybrid Ret: ${t.hybrid_retrieval} ms</span>
      <span class="pill info">Rerank: ${t.reranking} ms</span>
      <span class="pill ok">SLM: ${t.slm_generation} ms</span>
      <span class="pill ok">Total: ${t.total} ms</span>
    `;

    document.getElementById('chunksBox').innerHTML = data.chunks.map((c, idx) => `
      <div class="chunk-card">
        <div style="margin-bottom:6px">
          <span class="pill ok">[Doc ${idx + 1}] ${c.article}</span>
          ${c.rerank_score !== undefined ? `<span class="pill info">Rerank: ${c.rerank_score.toFixed(4)}</span>` : ''}
          <span class="pill info">RRF: ${c.rrf_score}</span>
        </div>
        <div>${c.text}</div>
      </div>
    `).join('');

    results.classList.remove('hidden');
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    btn.disabled = false;
    status.classList.add('hidden');
  }
}

initDashboard();
</script>
</body>
</html>
"""


class RAGHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[Dashboard] {args[0]}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif self.path == "/api/dashboard-data":
            payload = json.dumps(get_dashboard_data()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/api/workspaces":
            plat = get_platform()
            payload = json.dumps({
                "workspaces": plat.list_workspaces(),
                "plugins": {
                    "chunkers": list(CHUNKER_REGISTRY.keys()),
                    "rerankers": list(RERANKER_REGISTRY.keys()),
                    "llms": list(LLM_REGISTRY.keys()),
                }
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        try:
            plat = get_platform()
            if self.path == "/api/workspaces":
                cfg = PipelineConfig(chunking_strategy=body.get("chunking_strategy", "recursive"))
                ws = plat.create_workspace(body["name"], config=cfg)
                payload = json.dumps({"status": "created", "workspace": ws.info()}).encode("utf-8")
            elif self.path == "/api/workspaces/ingest":
                ws = plat.get_workspace(body["workspace"])
                raw_text = body.get("text", "").strip()
                if os.path.isfile(raw_text):
                    added = ws.ingest_file(raw_text)
                else:
                    added = ws.ingest_text(title=body.get("title", "Custom Document"), text=raw_text)
                payload = json.dumps({"status": "ingested", "workspace": ws.name, "chunks_added": added}).encode("utf-8")
            elif self.path == "/api/ask":
                ws_name = body.get("workspace", "wikipedia_10")
                ws = plat.get_workspace(ws_name)
                res = ws.query(
                    question=body["query"],
                    mode=body.get("mode", "full"),
                    use_query_expansion=bool(body.get("expand", True)),
                    use_reranker=bool(body.get("rerank", True)),
                )
                payload = json.dumps(res).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
        except Exception as e:
            err_payload = json.dumps({"error": str(e)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(err_payload)


def main():
    parser = argparse.ArgumentParser(description="Interactive NLP & RAG Platform Studio")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print("Initializing RAGPlatform workspaces & shared embeddings...")
    plat = get_platform()
    print(f"Loaded workspaces: {[w['name'] for w in plat.list_workspaces()]}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), RAGHandler)
    print(f"\n✔ Interactive Dashboard running at: http://localhost:{args.port}")
    print("  Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
