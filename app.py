
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import time
import base64
import tempfile
import argparse
import pandas as pd
from collections import deque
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
STARTED_AT: float = time.time()
TELEMETRY: deque = deque(maxlen=100)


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
<title>MARIA — Multi-workspace Adaptive Retrieval Intelligent Agent</title>
<style>
  :root {
    --bg: #f9fafb; --surface: #ffffff; --card: #ffffff; --border: #e5e7eb;
    --text: #111827; --muted: #6b7280; --accent: #2563eb; --accent2: #4f46e5;
    --green: #16a34a; --amber: #d97706; --red: #dc2626;
  }
  * { box-sizing: border-box; font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  .topbar {
    background: #ffffff; border-top: 3px solid transparent;
    border-image: linear-gradient(90deg, #2563eb, #7c3aed, #059669, #d97706, #0891b2) 1;
    border-bottom: 1px solid var(--border);
    padding: 0 28px; height: 58px; display: flex; justify-content: space-between; align-items: center;
    gap: 20px; position: sticky; top: 0; z-index: 30;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-logo {
    width: 28px; height: 28px; border-radius: 7px;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    display: flex; align-items: center; justify-content: center; color: #ffffff; font-weight: 800; font-size: 14px;
  }
  .brand h1 { margin: 0; font-size: 15px; font-weight: 700; color: #111827; letter-spacing: -0.2px; }
  .brand p { display: none; }
  .tabs { display: flex; gap: 4px; align-items: center; height: 100%; overflow-x: auto; }
  .tab-btn {
    background: transparent; color: #4b5563; border: none; border-bottom: 2px solid transparent;
    padding: 0 14px; height: 55px; font-size: 13.5px; font-weight: 500; cursor: pointer;
    transition: all 0.15s; white-space: nowrap;
  }
  .tab-btn:hover { color: #111827; background: #f9fafb; }
  .tab-btn.active { color: #2563eb; border-bottom-color: #2563eb; font-weight: 600; background: transparent; box-shadow: none; }
  .tab-btn[data-tab="overview"].active { color: #4f46e5; border-bottom-color: #4f46e5; }
  .tab-btn[data-tab="phase1"].active { color: #059669; border-bottom-color: #059669; }
  .tab-btn[data-tab="phase2"].active { color: #7c3aed; border-bottom-color: #7c3aed; }
  .tab-btn[data-tab="crag"].active { color: #d97706; border-bottom-color: #d97706; }
  .tab-btn[data-tab="logs"].active { color: #0891b2; border-bottom-color: #0891b2; }
  .container { max-width: 1360px; margin: 0 auto; padding: 20px 28px; }
  .sec-hdr {
    display: flex; align-items: center; justify-content: space-between; margin: 18px 0 10px;
    font-size: 15px; font-weight: 600; color: #111827;
  }
  .config-bar {
    background: #ffffff; border: 1px solid var(--border); border-radius: 8px;
    padding: 14px 20px; display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px;
    margin-bottom: 18px;
  }
  .config-bar > div { padding-left: 10px; border-left: 3px solid #2563eb; }
  .config-bar > div:nth-child(2) { border-left-color: #4f46e5; }
  .config-bar > div:nth-child(3) { border-left-color: #059669; }
  .config-bar > div:nth-child(4) { border-left-color: #7c3aed; }
  .config-bar > div:nth-child(5) { border-left-color: #d97706; }
  .cfg-item-lbl { font-size: 11.5px; color: var(--muted); margin-bottom: 4px; }
  .cfg-item-val { font-size: 13.5px; font-weight: 600; color: #111827; }
  .status-running {
    display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600;
    border: 1px solid #22c55e; color: #15803d; background: #f0fdf4; letter-spacing: 0.3px;
  }
  .link-btn { color: #2563eb; background: none; border: none; padding: 0; font-size: 13px; font-weight: 500; cursor: pointer; text-decoration: none; }
  .link-btn:hover { text-decoration: underline; }
  .metrics-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 20px; }
  @media (max-width: 980px) { .metrics-grid { grid-template-columns: 1fr; } }
  .metric-card {
    background: #ffffff; border: 1px solid var(--border); border-top: 3px solid #d97706; border-radius: 8px; padding: 14px 16px;
  }
  .metric-card:nth-child(2) { border-top-color: #059669; }
  .metric-card:nth-child(3) { border-top-color: #2563eb; }
  .metric-title { font-size: 12.5px; font-weight: 600; color: #374151; text-align: center; margin-bottom: 10px; }
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(17, 24, 39, 0.45); z-index: 50;
    display: flex; align-items: center; justify-content: center; padding: 20px;
  }
  .modal-backdrop.hidden { display: none; }
  .modal-card {
    background: #ffffff; border: 1px solid var(--border); border-radius: 10px; width: 100%; max-width: 620px;
    padding: 20px; box-shadow: 0 20px 40px rgba(0,0,0,0.18);
  }
  .modal-pre {
    background: #f9fafb; border: 1px solid var(--border); border-radius: 6px; padding: 12px;
    font-size: 12.5px; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; max-height: 360px;
  }
  .glossary-card {
    background: #ffffff; border: 1px solid var(--border); border-top: 3px solid #0891b2; border-radius: 8px; padding: 16px 20px; margin-top: 20px;
  }
  .glossary-card h3 {
    margin: 0 0 12px; font-size: 13.5px; font-weight: 600; color: #0e7490; text-transform: uppercase; letter-spacing: 0.4px;
  }
  .glossary-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 10px 18px;
  }
  .glossary-item { font-size: 12.5px; color: var(--muted); line-height: 1.45; }
  .glossary-item b { color: #1d4ed8; }
  .glossary-item:nth-child(2n) b { color: #6d28d9; }
  .glossary-item:nth-child(3n) b { color: #047857; }
  .glossary-item:nth-child(4n) b { color: #b45309; }
  .glossary-item:nth-child(5n) b { color: #0e7490; }
  .glossary-item:nth-child(6n) b { color: #be123c; }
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
  .grid-studio > .card:nth-child(1) { border-top: 3px solid #2563eb; }
  .grid-studio > .card:nth-child(2) { border-top: 3px solid #7c3aed; }
  @media (max-width: 980px) { .grid-studio { grid-template-columns: 1fr; } }
  .drop-zone {
    border: 2px dashed #93c5fd; border-radius: 10px; background: #f8fafc;
    padding: 16px; text-align: center; cursor: pointer; transition: all 0.18s; margin-bottom: 10px;
  }
  .drop-zone:hover, .drop-zone.dragover {
    border-color: var(--accent); background: #eff6ff; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
  }
  .drop-zone p { margin: 0; font-size: 13px; color: var(--muted); }
  .drop-zone b { color: #1e3a8a; }
  .file-pill {
    display: inline-flex; align-items: center; gap: 8px; background: #dbeafe; color: #1e40af;
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-top: 8px;
  }
  .battle-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }
  @media (max-width: 920px) { .battle-grid { grid-template-columns: 1fr; } }
  .battle-col {
    background: #ffffff; border: 1px solid var(--border); border-radius: 12px; padding: 18px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  }
  .battle-col.vanilla { border-top: 4px solid var(--amber); }
  .battle-col.rag { border-top: 4px solid var(--green); }
  .chat-thread {
    max-height: 320px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
    padding: 4px 2px;
  }
  .chat-msg { padding: 10px 14px; border-radius: 10px; font-size: 13.5px; line-height: 1.55; max-width: 90%; }
  .chat-msg.user { align-self: flex-end; background: #eff6ff; border: 1px solid #bfdbfe; color: #1e3a8a; }
  .chat-msg.assistant { align-self: flex-start; background: #f9fafb; border: 1px solid var(--border); color: var(--text); }
  .chat-role { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; margin-bottom: 4px; color: var(--muted); }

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
  .card h2 { margin: 0 0 14px; font-size: 15px; font-weight: 600; color: #111827; display: flex; justify-content: space-between; align-items: center; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }

  .bar-row { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; font-size: 13px; }
  .bar-label { width: 220px; flex-shrink: 0; color: var(--text); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar-track { flex: 1; height: 20px; background: #f3f4f6; border-radius: 5px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #2563eb, #3b82f6); border-radius: 4px; transition: width 0.4s ease; }
  .bar-row:nth-child(2n) .bar-fill { background: linear-gradient(90deg, #4f46e5, #6366f1); }
  .bar-row:nth-child(3n) .bar-fill { background: linear-gradient(90deg, #059669, #10b981); }
  .bar-row:nth-child(4n) .bar-fill { background: linear-gradient(90deg, #d97706, #f59e0b); }
  .bar-row:nth-child(5n) .bar-fill { background: linear-gradient(90deg, #0891b2, #06b6d4); }
  .bar-row:nth-child(6n) .bar-fill { background: linear-gradient(90deg, #e11d48, #f43f5e); }
  .bar-fill.green { background: linear-gradient(90deg, #059669, #10b981) !important; }
  .bar-fill.purple { background: linear-gradient(90deg, #7c3aed, #8b5cf6) !important; }
  .bar-val { width: 95px; text-align: right; font-weight: 600; color: var(--text); font-variant-numeric: tabular-nums; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border); }
  th { background: #f9fafb; color: #4b5563; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.4px; font-weight: 600; }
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
    <div class="brand-logo">M</div>
    <h1>MARIA <span style="font-weight:500;color:#6b7280;font-size:12.5px;margin-left:6px">Multi-workspace Adaptive Retrieval Intelligent Agent</span></h1>
  </div>
  <div class="tabs">
    <button class="tab-btn active" data-tab="rag" onclick="switchTab('rag', this)">Serve &amp; Live RAG</button>
    <button class="tab-btn" data-tab="overview" onclick="switchTab('overview', this)">Overview</button>
    <button class="tab-btn" data-tab="phase1" onclick="switchTab('phase1', this)">Phase 1: Models</button>
    <button class="tab-btn" data-tab="phase2" onclick="switchTab('phase2', this)">Phase 2: Chunking &amp; Ablation</button>
    <button class="tab-btn" data-tab="crag" onclick="switchTab('crag', this)">Meta CRAG</button>
    <button class="tab-btn" data-tab="logs" onclick="switchTab('logs', this)">Logs</button>
  </div>
  <div style="display:flex;align-items:center;gap:10px">
    <span class="status-running">RUNNING</span>
    <button class="btn-sm" onclick="initDashboard()" title="Reload metrics and workspaces">&#x21bb; Refresh</button>
  </div>
</div>

<div class="status-strip" style="display:none">
  <span><span class="dot-live"></span><b>RAG Platform Online</b></span>
  <span>SLM Engine: <b>Ollama llama3.2:3b</b> (Local Offline)</span>
  <span>Active Workspaces: <b id="strip-ws-count">1</b></span>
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
    <div class="glossary-card">
      <h3>Abbreviations &amp; Definitions</h3>
      <div class="glossary-grid">
        <div class="glossary-item"><b>Hit@K:</b> Percentage of test queries where the true match appears inside the top K retrieved results.</div>
        <div class="glossary-item"><b>MRR (Mean Reciprocal Rank):</b> Average of 1 / rank for the first correct match (1.0 means always ranked first).</div>
        <div class="glossary-item"><b>RRF (Reciprocal Rank Fusion):</b> Rank-averaging formula that merges lexical and dense search lists without score scaling.</div>
        <div class="glossary-item"><b>CRAG (Comprehensive RAG Benchmark):</b> Meta evaluation standard scoring +1 for correct, 0 for abstention, and -1 for hallucination.</div>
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
    <div class="glossary-card">
      <h3>Abbreviations &amp; Definitions</h3>
      <div class="glossary-grid">
        <div class="glossary-item"><b>BERT:</b> Bidirectional Encoder Representations from Transformers; tested with CLS pooling, Mean pooling, and QA heads.</div>
        <div class="glossary-item"><b>SBERT / MiniLM:</b> Sentence-BERT bi-encoder trained with contrastive learning so cosine similarity reflects semantic meaning.</div>
        <div class="glossary-item"><b>BAAI BGE:</b> Beijing Academy of AI General Embedding (bge-small-en-v1.5), a compact high-accuracy dense retriever.</div>
        <div class="glossary-item"><b>Hit@1 / Hit@3 / Hit@5:</b> Recall rate at rank 1, rank 3, or rank 5 across the 500-sentence benchmark.</div>
        <div class="glossary-item"><b>MRR:</b> Mean Reciprocal Rank; measures how high the ground-truth sentence ranks on average.</div>
        <div class="glossary-item"><b>Latency (ms/query):</b> Average time in milliseconds to encode a query and score all 500 candidate sentences.</div>
      </div>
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
    <div class="glossary-card">
      <h3>Abbreviations &amp; Definitions</h3>
      <div class="glossary-grid">
        <div class="glossary-item"><b>Recursive chunking:</b> Splits text hierarchically by paragraphs, sentences, and words to preserve semantic boundaries.</div>
        <div class="glossary-item"><b>Fixed overlap:</b> Splits text into fixed-size character windows with overlapping edges.</div>
        <div class="glossary-item"><b>Sentence window:</b> Indexes individual sentences while attaching surrounding context sentences.</div>
        <div class="glossary-item"><b>Semantic chunking:</b> Groups consecutive sentences based on embedding similarity shifts.</div>
        <div class="glossary-item"><b>Ablation study:</b> Systematically toggles Query Expansion, Hybrid RRF, and Reranking to measure each stage's lift.</div>
        <div class="glossary-item"><b>SLM Fact Accuracy:</b> Percentage of generated answers verified as factually grounded in retrieved passages.</div>
      </div>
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
    <div class="glossary-card">
      <h3>Abbreviations &amp; Definitions</h3>
      <div class="glossary-grid">
        <div class="glossary-item"><b>CRAG:</b> Meta's Comprehensive RAG Benchmark (dev_data.jsonl.bz2) testing factual accuracy and hallucination control.</div>
        <div class="glossary-item"><b>Correct (+1):</b> Model gives a factually accurate, grounded answer matching ground truth.</div>
        <div class="glossary-item"><b>Missing (0):</b> Model honestly abstains ("I don't know") when evidence is missing, avoiding a penalty.</div>
        <div class="glossary-item"><b>Hallucination (-1):</b> Model fabricates an incorrect or unsupported claim, receiving a -1 penalty.</div>
        <div class="glossary-item"><b>Net CRAG Score:</b> (% Correct) minus (% Hallucination) on a -1.0 to +1.0 scale.</div>
        <div class="glossary-item"><b>False-premise guard:</b> Cross-Encoder confidence threshold that triggers safe abstention before generation.</div>
      </div>
    </div>
  </div>

  <div id="tab-rag" class="tab-panel active">
    <div class="sec-hdr" style="margin-top:0">
      <span>&#x2304; Config</span>
      <span style="font-size:12px;font-weight:500;color:var(--muted)">MARIA Control Plane &bull; Offline Multi-Workspace Agent</span>
    </div>
    <div class="config-bar">
      <div><div class="cfg-item-lbl">Host</div><div class="cfg-item-val">127.0.0.1</div></div>
      <div><div class="cfg-item-lbl">Port</div><div class="cfg-item-val">8000</div></div>
      <div><div class="cfg-item-lbl">Inference engine</div><div class="cfg-item-val">Ollama Llama 3.2 3B (Local)</div></div>
      <div><div class="cfg-item-lbl">Hybrid retrieval architecture</div><div class="cfg-item-val">Lexical (TF IDF, BM25) + Dense (MiniLM L6 v2) RRF</div></div>
      <div><div class="cfg-item-lbl">Semantic reranking engine</div><div class="cfg-item-val">MS MARCO MiniLM L6 v2 Cross Encoder</div></div>
    </div>

    <div class="sec-hdr">
      <span>&#x2304; Serve workspaces</span>
      <input type="text" id="ws-filter" placeholder="Filter workspace name..." style="width:220px;padding:6px 10px;font-size:12.5px" oninput="renderServeTable()" />
    </div>
    <div class="card scroll-x" style="padding:0;margin-bottom:20px">
      <table id="serve-ws-table"></table>
    </div>

    <div class="sec-hdr">
      <span>&#x2304; Interactive Query &amp; Ingestion</span>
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
          <label class="toggle-item"><input type="checkbox" id="expand" checked /> Query expansion (SLM)</label>
          <label class="toggle-item"><input type="checkbox" id="rerank" checked /> Cross encoder reranker (MS MARCO MiniLM)</label>
          <label class="toggle-item"><input type="checkbox" id="battleMode" /> ⚔️ Battle mode (Vanilla LLM vs. Hybrid RAG)</label>
        </div>

        <div class="query-row">
          <input type="text" id="query" placeholder="Ask any question against the selected workspace..." />
          <button class="primary" id="askBtn" onclick="askRAG()">Ask MARIA</button>
        </div>

        <div class="presets">
          <span class="chip" onclick="setQ('Why did global temperatures stay mostly flat before 1970?')">Climate dimming pre-1970</span>
          <span class="chip" onclick="setQ('How does a qubit differ from a classical bit?')">Qubit vs Classical bit</span>
          <span class="chip" onclick="setQ('What role did ARPANET play in the history of the Internet?')">ARPANET &amp; Internet</span>
          <span class="chip" onclick="setQ('Who won the 2027 Mars Interplanetary Cricket Cup?')">Hallucination / Abstain Test</span>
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
              <option value="recursive" selected>Recursive</option>
              <option value="semantic">Semantic</option>
              <option value="sentence_window">Sentence window</option>
              <option value="fixed_overlap">Fixed overlap</option>
            </select>
          </div>
        </div>
        <div style="margin-bottom:10px">
          <label class="lbl">Document Title</label>
          <input type="text" id="ingest-title" placeholder="e.g. HR Leave Policy 2026" />
        </div>
        <div class="drop-zone" id="drop-zone" onclick="document.getElementById('file-input').click()">
          <input type="file" id="file-input" accept=".txt,.md,.csv,.json,.pdf" style="display:none" onchange="handleFileSelect(this.files[0])" />
          <p><b>Drag &amp; drop a file here</b> or click to browse (.txt, .md, .csv, .json, .pdf)</p>
          <div id="file-pill-box"></div>
        </div>
        <div style="margin-bottom:10px">
          <label class="lbl">Or Paste Text / Local File Path</label>
          <textarea id="ingest-body" rows="3" placeholder="Paste any custom knowledge base text here (optional if a file is dropped above)..."></textarea>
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

    <div id="battle-results" class="battle-grid hidden">
      <div class="battle-col vanilla">
        <h2 style="margin:0 0 10px;font-size:15.5px;color:#b45309;display:flex;justify-content:space-between;align-items:center">
          <span>Vanilla LLM (No RAG &bull; Raw llama3.2:3b)</span>
          <span class="pill bad">NO GROUNDING</span>
        </h2>
        <div id="vanillaAnswerBox" class="answer-box"></div>
        <div id="vanillaTimingBox" style="margin-top:12px"></div>
      </div>
      <div class="battle-col rag">
        <h2 style="margin:0 0 10px;font-size:15.5px;color:var(--green);display:flex;justify-content:space-between;align-items:center">
          <span>Hybrid RAG + Reranker + CRAG Guard <span id="battleConfBadge" class="pill ok" style="margin-left:6px"></span></span>
          <button class="btn-sm" onclick="copyAnswer()">Copy</button>
        </h2>
        <div id="battleExpandedBox" style="margin-bottom:10px;font-size:12.5px;color:var(--muted)"></div>
        <div id="battleAnswerBox" class="answer-box"></div>
        <div id="battleTimingsBox" style="display:flex;gap:8px;flex-wrap:wrap;margin-top:12px"></div>
      </div>
    </div>

    <div id="chat-history-card" class="card hidden" style="border-top:3px solid #0891b2">
      <h2>
        <span>Conversation History (Multi-Turn Memory)</span>
        <button class="btn-sm" onclick="clearChatHistory()">Clear Chat</button>
      </h2>
      <div id="chat-history-box" class="chat-thread"></div>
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
        <h2>
          <span>Retrieved &amp; Reranked Context [Top-4]</span>
          <button class="btn-sm" onclick="downloadAllChunksTxt()">Download all (.txt)</button>
        </h2>
        <div id="chunksBox"></div>
      </div>
    </div>

    <div class="sec-hdr">
      <span>&#x2304; Metrics</span>
      <span style="font-size:12px;color:var(--muted);font-weight:500" id="metrics-subtitle">Live Control Plane Telemetry</span>
    </div>
    <div class="metrics-grid">
      <div class="metric-card">
        <div class="metric-title">Queries per Workspace</div>
        <div id="chart-qps"></div>
      </div>
      <div class="metric-card">
        <div class="metric-title">Low-Confidence / Abstention Guard</div>
        <div id="chart-err"></div>
      </div>
      <div class="metric-card">
        <div class="metric-title">Stage Latency per Request (ms)</div>
        <div id="chart-lat"></div>
      </div>
    </div>
    <div class="glossary-card">
      <h3>Abbreviations &amp; Definitions</h3>
      <div class="glossary-grid">
        <div class="glossary-item"><b>RAG (Retrieval-Augmented Generation):</b> Grounds LLM answers in retrieved workspace passages rather than pretraining memory alone.</div>
        <div class="glossary-item"><b>RRF (Reciprocal Rank Fusion):</b> Combines TF-IDF, BM25, and MiniLM rankings into one fused candidate list.</div>
        <div class="glossary-item"><b>TF-IDF:</b> Term Frequency–Inverse Document Frequency; weights exact keyword matches by rarity.</div>
        <div class="glossary-item"><b>BM25:</b> Probabilistic lexical ranking function with term saturation and document-length normalization.</div>
        <div class="glossary-item"><b>SLM (Small Language Model):</b> Compact local model (Ollama Llama 3.2 3B) running offline for expansion and synthesis.</div>
        <div class="glossary-item"><b>Cross-Encoder:</b> Pairwise reranker (MS MARCO MiniLM) that jointly scores query and passage for high precision.</div>
      </div>
    </div>
  </div>

  <div id="tab-logs" class="tab-panel">
    <div class="sec-hdr" style="margin-top:0">
      <span>&#x2304; Live Request Logs</span>
      <button class="btn-sm" onclick="loadTelemetry()">&#x21bb; Refresh Logs</button>
    </div>
    <div class="card scroll-x" style="padding:0">
      <table id="logs-table"></table>
    </div>
    <div class="glossary-card">
      <h3>Abbreviations &amp; Definitions</h3>
      <div class="glossary-grid">
        <div class="glossary-item"><b>Ret (ms):</b> Time spent executing Hybrid RRF retrieval (TF-IDF + BM25 + MiniLM) in milliseconds.</div>
        <div class="glossary-item"><b>Rerank (ms):</b> Time spent rescoring top candidates with the Cross-Encoder reranker.</div>
        <div class="glossary-item"><b>SLM (ms):</b> Time spent generating the final cited answer with local Ollama Llama 3.2 3B.</div>
        <div class="glossary-item"><b>High / Low confidence:</b> Indicates whether the top Cross-Encoder score met the grounding threshold (&ge; 0.25).</div>
      </div>
    </div>
  </div>
</div>

<div id="cfg-modal" class="modal-backdrop hidden" onclick="closeCfgModal(event)">
  <div class="modal-card" onclick="event.stopPropagation()">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
      <h3 style="margin:0;font-size:16px" id="cfg-modal-title">Workspace Config</h3>
      <button class="btn-sm" onclick="closeCfgModal()">Close</button>
    </div>
    <pre id="cfg-modal-body" class="modal-pre"></pre>
  </div>
</div>

<script>
let DASH = null;
let WORKSPACES = [];
let TELEMETRY_DATA = [];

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
  await loadTelemetry();
}

function prettyLabel(str) {
  if (!str) return '';
  const map = {
    'ms-marco-minilm': 'MS MARCO MiniLM',
    'llama3.2:3b': 'Llama 3.2 3B',
    'full': 'Hybrid',
    'dense': 'Dense only',
    'lexical': 'Lexical only',
  };
  const low = String(str).toLowerCase().trim();
  if (map[low]) return map[low];
  const cleaned = String(str).replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

async function loadWorkspaces() {
  const res = await fetch('/api/workspaces');
  const data = await res.json();
  const list = data.workspaces || [];
  WORKSPACES = list;
  document.getElementById('strip-ws-count').textContent = list.length;
  const sel = document.getElementById('ws-select');
  sel.innerHTML = list.map(w =>
    `<option value="${w.name}">${prettyLabel(w.name)} (${w.num_chunks} chunks | ${prettyLabel(w.config.chunking_strategy)})</option>`
  ).join('') || '<option value="">No workspaces yet</option>';
  renderWorkspacePills(list);
  renderServeTable();
}

function renderServeTable() {
  const filter = (document.getElementById('ws-filter')?.value || '').toLowerCase();
  const rows = WORKSPACES.filter(w => !filter || w.name.toLowerCase().includes(filter) || prettyLabel(w.name).toLowerCase().includes(filter));
  let html = `<tr>
    <th>Workspace name</th><th>Route prefix</th><th>Status</th><th>Chunker</th>
    <th>Chunks</th><th>Reranker and LLM</th><th>Workspace config</th>
  </tr>`;
  rows.forEach(w => {
    html += `<tr>
      <td><button class="link-btn" onclick="selectWs('${w.name}')">${prettyLabel(w.name)}</button></td>
      <td style="font-family:monospace;font-size:12.5px">/api/ask?ws=${w.name}</td>
      <td><span class="status-running">Running</span></td>
      <td><span class="pill info">${prettyLabel(w.config.chunking_strategy)}</span></td>
      <td><b>${w.num_chunks.toLocaleString()}</b></td>
      <td style="font-size:12.5px;color:var(--muted)">${prettyLabel(w.config.reranker)} &bull; ${prettyLabel(w.config.llm_model)}</td>
      <td><button class="link-btn" onclick="viewWsConfig('${w.name}')">View</button></td>
    </tr>`;
  });
  document.getElementById('serve-ws-table').innerHTML = html;
}

function viewWsConfig(name) {
  const ws = WORKSPACES.find(w => w.name === name);
  if (!ws) return;
  document.getElementById('cfg-modal-title').textContent = `Workspace config: ${prettyLabel(ws.name)}`;
  document.getElementById('cfg-modal-body').textContent = JSON.stringify(ws.config, null, 2);
  document.getElementById('cfg-modal').classList.remove('hidden');
}

function closeCfgModal() {
  document.getElementById('cfg-modal').classList.add('hidden');
}

async function loadTelemetry() {
  try {
    const res = await fetch('/api/telemetry');
    const data = await res.json();
    TELEMETRY_DATA = data.events || [];
    renderTelemetryCharts();
    renderLogsTable();
  } catch (e) {}
}

function buildAreaSvg(points, color, fillColor, maxVal, unit) {
  const w = 360, h = 140, padL = 38, padR = 10, padT = 10, padB = 22;
  const cw = w - padL - padR, ch = h - padT - padB;
  const safeMax = Math.max(maxVal, 1);
  const pts = points.length ? points : [0, 0];
  const coords = pts.map((v, i) => {
    const x = padL + (pts.length === 1 ? cw / 2 : (i / (pts.length - 1)) * cw);
    const y = padT + ch - (Math.min(v, safeMax) / safeMax) * ch;
    return [x, y];
  });
  const linePts = coords.map(c => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(' ');
  const areaPts = `${padL},${padT + ch} ${linePts} ${coords[coords.length - 1][0].toFixed(1)},${padT + ch}`;
  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const y = padT + (i / 4) * ch;
    const val = ((4 - i) / 4 * safeMax).toFixed(safeMax < 10 ? 1 : 0);
    grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#f3f4f6" />`;
    grid += `<text x="${padL - 5}" y="${y + 3}" text-anchor="end" font-size="9.5" fill="#6b7280">${val}${unit}</text>`;
  }
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto">
    ${grid}
    <polygon points="${areaPts}" fill="${fillColor}" />
    <polyline points="${linePts}" fill="none" stroke="${color}" stroke-width="2" />
  </svg>`;
}

function renderTelemetryCharts() {
  const ev = TELEMETRY_DATA;
  const liveCount = ev.length;
  document.getElementById('metrics-subtitle').textContent = `${liveCount} live request(s) recorded`;
  const qSeries = liveCount ? ev.map((_, i) => i + 1) : [1, 2, 3, 4, 4, 3, 2, 2, 3];
  const errSeries = liveCount ? ev.map(e => e.low_conf ? 100 : 0) : [0, 0, 15, 10, 0, 0, 5, 0];
  const latSeries = liveCount ? ev.map(e => e.total_ms) : [820, 910, 780, 860, 840, 790, 830];
  document.getElementById('chart-qps').innerHTML = buildAreaSvg(qSeries, '#d97706', 'rgba(217, 119, 6, 0.25)', Math.max(...qSeries, 5), '');
  document.getElementById('chart-err').innerHTML = buildAreaSvg(errSeries, '#16a34a', 'rgba(22, 163, 74, 0.25)', 100, '%');
  document.getElementById('chart-lat').innerHTML = buildAreaSvg(latSeries, '#2563eb', 'rgba(37, 99, 235, 0.16)', Math.max(...latSeries, 100), 'ms');
}

function renderLogsTable() {
  const ev = [...TELEMETRY_DATA].reverse();
  let html = `<tr><th>Time</th><th>Workspace</th><th>Mode</th><th>Query</th><th>Ret (ms)</th><th>Rerank (ms)</th><th>SLM (ms)</th><th>Total (ms)</th><th>Confidence</th></tr>`;
  if (!ev.length) {
    html += `<tr><td colspan="9" style="text-align:center;color:var(--muted);padding:20px">No live queries yet. Ask a question in Serve &amp; Live RAG to populate telemetry logs.</td></tr>`;
  } else {
    ev.forEach(e => {
      html += `<tr>
        <td style="font-family:monospace;font-size:12px">${e.time}</td>
        <td><b>${prettyLabel(e.workspace)}</b></td>
        <td><span class="pill info">${prettyLabel(e.mode)}</span></td>
        <td>${e.query}</td>
        <td>${e.retrieval_ms}</td>
        <td>${e.rerank_ms}</td>
        <td>${e.slm_ms}</td>
        <td><b>${e.total_ms}</b></td>
        <td><span class="pill ${e.low_conf ? 'bad' : 'ok'}">${e.low_conf ? 'Low confidence' : 'High confidence'}</span></td>
      </tr>`;
    });
  }
  document.getElementById('logs-table').innerHTML = html;
}

function renderWorkspacePills(list) {
  const cur = document.getElementById('ws-select').value;
  document.getElementById('ws-pills').innerHTML = list.map(w =>
    `<span class="ws-pill ${w.name === cur ? 'active' : ''}" data-ws="${w.name}" onclick="selectWs('${w.name}')">${prettyLabel(w.name)} &bull; ${w.num_chunks} chunks</span>`
  ).join('');
}

function selectWs(name) {
  document.getElementById('ws-select').value = name;
  document.querySelectorAll('.ws-pill').forEach(p => {
    p.classList.toggle('active', p.dataset.ws === name);
  });
}

let selectedFile = null;
const dropZone = document.getElementById('drop-zone');
if (dropZone) {
  ['dragenter', 'dragover'].forEach(ev => dropZone.addEventListener(ev, e => {
    e.preventDefault(); e.stopPropagation(); dropZone.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach(ev => dropZone.addEventListener(ev, e => {
    e.preventDefault(); e.stopPropagation(); dropZone.classList.remove('dragover');
  }));
  dropZone.addEventListener('drop', e => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFileSelect(e.dataTransfer.files[0]);
  });
}

function handleFileSelect(file) {
  if (!file) return;
  selectedFile = file;
  const titleEl = document.getElementById('ingest-title');
  if (!titleEl.value.trim()) titleEl.value = file.name.replace(/\.[^.]+$/, '');
  const kb = (file.size / 1024).toFixed(1);
  document.getElementById('file-pill-box').innerHTML =
    `<span class="file-pill">📄 ${file.name} (${kb} KB) <span style="cursor:pointer;margin-left:4px" onclick="clearSelectedFile(event)">&times;</span></span>`;
}

function clearSelectedFile(e) {
  if (e) e.stopPropagation();
  selectedFile = null;
  document.getElementById('file-input').value = '';
  document.getElementById('file-pill-box').innerHTML = '';
}

function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1] || '');
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

async function createAndIngest() {
  const wsName = document.getElementById('new-ws-name').value.trim();
  const chunker = document.getElementById('new-ws-chunker').value;
  const title = document.getElementById('ingest-title').value.trim() || 'Custom Document';
  const body = document.getElementById('ingest-body').value.trim();
  const st = document.getElementById('ingest-status');
  if (!wsName || (!body && !selectedFile)) {
    alert('Enter a workspace name and either drop a file or paste text/file path.');
    return;
  }
  st.textContent = 'Creating workspace & indexing chunks...';
  try {
    await fetch('/api/workspaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: wsName, chunking_strategy: chunker })
    });
    let ing;
    if (selectedFile) {
      const b64 = await readFileAsBase64(selectedFile);
      ing = await fetch('/api/workspaces/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workspace: wsName, filename: selectedFile.name, title, content_base64: b64 })
      });
    } else {
      ing = await fetch('/api/workspaces/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workspace: wsName, title, text: body })
      });
    }
    const res = await ing.json();
    if (res.error) throw new Error(res.error);
    st.textContent = `Indexed ${res.chunks_added} chunks into '${res.workspace}'!`;
    clearSelectedFile();
    await loadWorkspaces();
    selectWs(res.workspace);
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
      <div class="bar-label">${prettyLabel(r['Chunking Strategy'])}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${r['Article Hit@1 (%)']}%"></div></div>
      <div class="bar-val">${r['Article Hit@1 (%)']}%</div>
    </div>
  `).join('');

  let chHtml = `<tr><th>Strategy</th><th>Chunks</th><th>Hit@1</th><th>Hit@4</th><th>Conf</th><th>Latency (ms)</th></tr>`;
  DASH.chunking.forEach(r => {
    chHtml += `<tr><td><b>${prettyLabel(r['Chunking Strategy'])}</b></td><td>${r['Total Chunks']}</td>
      <td><span class="pill ok">${r['Article Hit@1 (%)']}%</span></td><td>${r['Article Hit@4 (%)']}%</td>
      <td>${r['Avg Rerank Conf']}</td><td>${r['Avg Latency (ms)']}</td></tr>`;
  });
  document.getElementById('chunk-table').innerHTML = chHtml;

  document.getElementById('abl-bars').innerHTML = DASH.ablation.map(r => `
    <div class="bar-row">
      <div class="bar-label" title="${r.Configuration}">${prettyLabel(r.Configuration)}</div>
      <div class="bar-track"><div class="bar-fill green" style="width:${r['Passage Hit@1 (%)']}%"></div></div>
      <div class="bar-val">${r['Passage Hit@1 (%)']}% Hit@1</div>
    </div>
  `).join('');

  let abHtml = `<tr><th>Configuration</th><th>Pass Hit@1</th><th>Pass Hit@4</th><th>MRR</th><th>Ret (ms)</th><th>SLM Fact</th></tr>`;
  DASH.ablation.forEach(r => {
    abHtml += `<tr><td><b>${prettyLabel(r.Configuration)}</b></td>
      <td>${r['Passage Hit@1 (%)']}%</td><td>${r['Passage Hit@4 (%)']}%</td>
      <td>${r['Passage MRR']}</td><td>${r['Retrieval Latency (ms)']}</td>
      <td>${r['SLM Fact Accuracy (%)'] !== 'N/A' ? '<span class="pill ok">' + r['SLM Fact Accuracy (%)'] + '%</span>' : '—'}</td></tr>`;
  });
  document.getElementById('abl-table').innerHTML = abHtml;

  document.getElementById('qa-cards').innerHTML = DASH.rag_qa.map((r, i) => `
    <div class="qa-card">
      <div class="qa-q">Q${i+1}: ${r.question}
        <span class="pill info" style="margin-left:8px">${prettyLabel(r.top1_retrieved_article)} (${r.top1_rerank_score})</span>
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
      <td>${prettyLabel(r.question_type)}</td>
      <td>${r.query}</td>
      <td>${r.ground_truth}</td>
      <td>${r.prediction}</td>
      <td><span class="pill ${cls}">${prettyLabel(r.grade_label)}</span></td>
      <td style="color:var(--muted);font-size:12px">${r.judge_explanation}</td>
    </tr>`;
  });
  document.getElementById('crag-details-table').innerHTML = html;
}

let LAST_CHUNKS = [];
let LAST_QUERY = '';
let CHAT_HISTORY = [];

function clearChatHistory() {
  CHAT_HISTORY = [];
  document.getElementById('chat-history-box').innerHTML = '';
  document.getElementById('chat-history-card').classList.add('hidden');
}

function formatAnswerHtml(txt) {
  return (txt || '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/\[Doc\s*(\d+)\]/g, '<span class="cite-tag">[Doc $1]</span>');
}

function renderChatHistory(streamingText = null) {
  const card = document.getElementById('chat-history-card');
  const box = document.getElementById('chat-history-box');
  if (!CHAT_HISTORY.length && streamingText === null) {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');
  let html = CHAT_HISTORY.map(m => `
    <div class="chat-msg ${m.role}">
      <div class="chat-role">${m.role === 'user' ? 'You' : 'MARIA'}</div>
      <div>${m.role === 'assistant' ? formatAnswerHtml(m.content) : formatAnswerHtml(m.content)}</div>
    </div>
  `).join('');
  if (streamingText !== null) {
    html += `
      <div class="chat-msg assistant">
        <div class="chat-role">MARIA (streaming...)</div>
        <div>${formatAnswerHtml(streamingText) || '<span class="spinner"></span>'}</div>
      </div>`;
  }
  box.innerHTML = html;
  box.scrollTop = box.scrollHeight;
}

function renderChunks(chunks, query) {
  LAST_CHUNKS = chunks || [];
  LAST_QUERY = query;
  document.getElementById('chunksBox').innerHTML = LAST_CHUNKS.map((c, idx) => `
    <div class="chunk-card">
      <div style="margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px">
        <div>
          <span class="pill ok">[Doc ${idx + 1}] ${prettyLabel(c.article)}</span>
          ${c.rerank_score !== undefined ? `<span class="pill info">Rerank: ${c.rerank_score.toFixed(4)}</span>` : ''}
          <span class="pill info">RRF: ${c.rrf_score}</span>
        </div>
        <button class="btn-sm" onclick="downloadChunkTxt(${idx})">Download .txt</button>
      </div>
      <div>${c.text}</div>
    </div>
  `).join('');
}

function triggerTxtDownload(filename, content) {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadChunkTxt(idx) {
  const c = LAST_CHUNKS[idx];
  if (!c) return;
  const header = `[Doc ${idx + 1}] ${c.article}\\nRRF Score: ${c.rrf_score}` +
    (c.rerank_score !== undefined ? ` | Rerank Score: ${c.rerank_score.toFixed(4)}` : '') +
    `\\nQuery: ${LAST_QUERY}\\n${'='.repeat(60)}\\n\\n`;
  triggerTxtDownload(`chunk_${idx + 1}_${(c.article || 'doc').replace(/[^a-z0-9]+/gi, '_').toLowerCase()}.txt`, header + c.text);
}

function downloadAllChunksTxt() {
  if (!LAST_CHUNKS.length) return;
  const body = LAST_CHUNKS.map((c, idx) =>
    `--- [Doc ${idx + 1}] ${c.article} (RRF: ${c.rrf_score}` +
    (c.rerank_score !== undefined ? `, Rerank: ${c.rerank_score.toFixed(4)}` : '') +
    `) ---\\n${c.text}\\n`
  ).join('\\n');
  triggerTxtDownload(`retrieved_chunks_${Date.now()}.txt`, `Query: ${LAST_QUERY}\\n\\n${body}`);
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
  const battleBox = document.getElementById('battle-results');
  const isBattle = document.getElementById('battleMode').checked;
  const ws = document.getElementById('ws-select').value || 'wikipedia_10';
  const mode = document.getElementById('mode').value;
  const expand = document.getElementById('expand').checked;
  const rerank = document.getElementById('rerank').checked;

  btn.disabled = true;
  status.classList.remove('hidden');
  battleBox.classList.add('hidden');

  try {
    if (!isBattle) {
      const priorHistory = [...CHAT_HISTORY];
      CHAT_HISTORY.push({ role: 'user', content: query });
      let streamAns = '';
      renderChatHistory('');
      document.getElementById('answerBox').innerHTML = '<span class="spinner"></span>Retrieving &amp; streaming response...';
      document.getElementById('timingsBox').innerHTML = '';

      const resp = await fetch('/api/ask-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, workspace: ws, mode, expand, rerank, history: priorHistory })
      });
      if (!resp.ok) throw new Error('Streaming request failed: ' + resp.status);

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let topScore = 1.0;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split('\\n\\n');
        buf = parts.pop() || '';
        for (const part of parts) {
          const line = part.split('\\n').find(l => l.startsWith('data: '));
          if (!line) continue;
          const ev = JSON.parse(line.slice(6));
          if (ev.type === 'retrieval') {
            document.getElementById('expandedBox').innerHTML = ev.expanded_queries.length
              ? '<b>Expanded Queries:</b> ' + ev.expanded_queries.join(' &bull; ')
              : '<b>Query Expansion:</b> Disabled';
            renderChunks(ev.chunks, query);
            topScore = (ev.chunks && ev.chunks[0] && ev.chunks[0].rerank_score !== undefined) ? ev.chunks[0].rerank_score : 1.0;
            const cb = document.getElementById('confBadge');
            cb.textContent = topScore >= 0.25 ? 'HIGH CONFIDENCE' : 'LOW CONFIDENCE';
            cb.className = 'pill ' + (topScore >= 0.25 ? 'ok' : 'bad');
            results.classList.remove('hidden');
          } else if (ev.type === 'token') {
            streamAns += ev.token;
            document.getElementById('answerBox').innerHTML = formatAnswerHtml(streamAns);
            renderChatHistory(streamAns);
          } else if (ev.type === 'done') {
            const t = ev.timings_ms;
            document.getElementById('timingsBox').innerHTML = `
              <span class="pill info">Exp: ${t.query_expansion} ms</span>
              <span class="pill info">Hybrid Ret: ${t.hybrid_retrieval} ms</span>
              <span class="pill info">Rerank: ${t.reranking} ms</span>
              <span class="pill ok">SLM: ${t.slm_generation} ms</span>
              <span class="pill ok">Total: ${t.total} ms</span>
            `;
            CHAT_HISTORY.push({ role: 'assistant', content: ev.answer || streamAns });
            renderChatHistory(null);
            loadTelemetry();
          } else if (ev.type === 'error') {
            throw new Error(ev.error);
          }
        }
      }
      return;
    }

    results.classList.add('hidden');
    const resp = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, workspace: ws, mode, expand, rerank, battle: true })
    });
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    const expHtml = data.expanded_queries.length
      ? '<b>Expanded Queries:</b> ' + data.expanded_queries.join(' &bull; ')
      : '<b>Query Expansion:</b> Disabled';
    const safeAns = formatAnswerHtml(data.answer);
    const topScore = (data.chunks && data.chunks[0] && data.chunks[0].rerank_score !== undefined) ? data.chunks[0].rerank_score : 1.0;
    const t = data.timings_ms;
    const timingsHtml = `
      <span class="pill info">Exp: ${t.query_expansion} ms</span>
      <span class="pill info">Hybrid Ret: ${t.hybrid_retrieval} ms</span>
      <span class="pill info">Rerank: ${t.reranking} ms</span>
      <span class="pill ok">SLM: ${t.slm_generation} ms</span>
      <span class="pill ok">Total: ${t.total} ms</span>
    `;

    document.getElementById('expandedBox').innerHTML = expHtml;
    document.getElementById('answerBox').innerHTML = safeAns;
    const cb = document.getElementById('confBadge');
    cb.textContent = topScore >= 0.25 ? 'HIGH CONFIDENCE' : 'LOW CONFIDENCE';
    cb.className = 'pill ' + (topScore >= 0.25 ? 'ok' : 'bad');
    document.getElementById('timingsBox').innerHTML = timingsHtml;

    if (data.vanilla) {
      const safeVan = (data.vanilla.answer || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      document.getElementById('vanillaAnswerBox').innerHTML = safeVan;
      document.getElementById('vanillaTimingBox').innerHTML = `<span class="pill info">Latency: ${data.vanilla.timings_ms} ms</span>`;
      document.getElementById('battleExpandedBox').innerHTML = expHtml;
      document.getElementById('battleAnswerBox').innerHTML = safeAns;
      const bcb = document.getElementById('battleConfBadge');
      bcb.textContent = topScore >= 0.25 ? 'HIGH CONFIDENCE' : 'LOW CONFIDENCE';
      bcb.className = 'pill ' + (topScore >= 0.25 ? 'ok' : 'bad');
      document.getElementById('battleTimingsBox').innerHTML = timingsHtml;
      battleBox.classList.remove('hidden');
    }

    renderChunks(data.chunks, query);
    CHAT_HISTORY.push({ role: 'user', content: query }, { role: 'assistant', content: data.answer || '' });
    renderChatHistory(null);
    results.classList.remove('hidden');
    loadTelemetry();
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
        elif self.path == "/api/telemetry":
            payload = json.dumps({"events": list(TELEMETRY)}).encode("utf-8")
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
            elif self.path == "/api/workspaces/upload":
                ws = plat.get_workspace(body["workspace"])
                filename = os.path.basename(body.get("filename", "upload.txt"))
                raw_bytes = base64.b64decode(body["content_base64"])
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = os.path.join(tmpdir, filename)
                    with open(tmp_path, "wb") as f:
                        f.write(raw_bytes)
                    added = ws.ingest_file(tmp_path)
                payload = json.dumps({"status": "ingested", "workspace": ws.name, "chunks_added": added}).encode("utf-8")
            elif self.path == "/api/ask-stream":
                ws_name = body.get("workspace", "wikipedia_10")
                ws = plat.get_workspace(ws_name)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                top_sc = 0.0
                try:
                    for ev in ws.query_stream(
                        question=body["query"],
                        mode=body.get("mode", "full"),
                        use_query_expansion=bool(body.get("expand", True)),
                        use_reranker=bool(body.get("rerank", True)),
                        history=body.get("history", []),
                    ):
                        if ev.get("type") == "retrieval":
                            chunks = ev.get("chunks", [])
                            top_sc = chunks[0].get("rerank_score", 1.0) if chunks else 0.0
                        if ev.get("type") == "done":
                            t_ms = ev.get("timings_ms", {})
                            TELEMETRY.append({
                                "time": time.strftime("%H:%M:%S"),
                                "workspace": ws_name,
                                "mode": body.get("mode", "full"),
                                "query": body["query"][:80],
                                "retrieval_ms": t_ms.get("hybrid_retrieval", 0),
                                "rerank_ms": t_ms.get("reranking", 0),
                                "slm_ms": t_ms.get("slm_generation", 0),
                                "total_ms": t_ms.get("total", 0),
                                "low_conf": bool(top_sc < 0.25),
                            })
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                except Exception as stream_err:
                    err_ev = {"type": "error", "error": str(stream_err)}
                    self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                return
            elif self.path == "/api/ask":
                ws_name = body.get("workspace", "wikipedia_10")
                ws = plat.get_workspace(ws_name)
                res = ws.query(
                    question=body["query"],
                    mode=body.get("mode", "full"),
                    use_query_expansion=bool(body.get("expand", True)),
                    use_reranker=bool(body.get("rerank", True)),
                )
                if body.get("battle"):
                    from rag_pipeline import OllamaSLM
                    slm = OllamaSLM(model=ws.config.llm_model)
                    van_ans, van_ms = slm.generate(
                        prompt=body["query"],
                        system="Answer the user's question concisely using only your general knowledge.",
                    )
                    res["vanilla"] = {"answer": van_ans, "timings_ms": round(van_ms, 1)}
                top_sc = res["chunks"][0].get("rerank_score", 1.0) if res.get("chunks") else 0.0
                t_ms = res.get("timings_ms", {})
                TELEMETRY.append({
                    "time": time.strftime("%H:%M:%S"),
                    "workspace": ws_name,
                    "mode": body.get("mode", "full"),
                    "query": body["query"][:80],
                    "retrieval_ms": t_ms.get("hybrid_retrieval", 0),
                    "rerank_ms": t_ms.get("reranking", 0),
                    "slm_ms": t_ms.get("slm_generation", 0),
                    "total_ms": t_ms.get("total", 0),
                    "low_conf": bool(top_sc < 0.25),
                })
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


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    parser = argparse.ArgumentParser(description="Interactive NLP & RAG Platform Studio")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print("Initializing RAGPlatform workspaces & shared embeddings...", flush=True)
    plat = get_platform()
    print(f"Loaded workspaces: {[w['name'] for w in plat.list_workspaces()]}", flush=True)

    port = args.port
    server = None
    for offset in range(10):
        try:
            server = ReusableHTTPServer(("127.0.0.1", port + offset), RAGHandler)
            port = port + offset
            break
        except OSError as e:
            if offset == 0:
                print(f"[Notice] Port {port} already in use ({e}); trying next port...", flush=True)
    if server is None:
        raise RuntimeError(f"Could not bind any port in range {args.port}-{args.port + 9}")

    print(f"\n✔ Interactive Dashboard running at: http://localhost:{port}", flush=True)
    print("  Press Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
