"""
Universal Document Ingestion & Chunking for rag_platform.
Supports raw text, .txt, .md, .csv, .json, and optional .pdf files.
"""

import os
import json
import csv
from typing import List, Dict


def load_text_from_file(filepath: str) -> tuple[str, str]:
    """
    Extracts (title, clean_text) from a local file (.txt, .md, .csv, .json, .pdf).
    """
    ext = os.path.splitext(filepath)[1].lower()
    title = os.path.splitext(os.path.basename(filepath))[0].replace("_", " ").title()

    if ext in (".txt", ".md", ".log"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return title, f.read().strip()

    if ext == ".json":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        if isinstance(data, dict):
            title = data.get("title", title)
            text = data.get("text") or data.get("content") or json.dumps(data, indent=2)
            return str(title), str(text)
        return title, json.dumps(data, indent=2)

    if ext == ".csv":
        rows = []
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(" | ".join(f"{k}: {v}" for k, v in row.items() if v))
        return title, "\n".join(rows)

    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(filepath)
            pages = [p.extract_text() or "" for p in reader.pages]
            return title, "\n\n".join(pages).strip()
        except ImportError:
            raise RuntimeError("Install 'pypdf' to ingest PDF files, or convert to .txt/.md.")

    raise ValueError(f"Unsupported file extension: '{ext}'. Supported: .txt, .md, .csv, .json, .pdf")


def build_chunk_records(
    title: str,
    text: str,
    strategy: str,
    chunk_fn,
    source: str = "custom",
    chunk_size: int = 600,
    chunk_overlap: int = 80,
) -> List[Dict]:
    """Splits text using the registered chunker and returns standardized chunk dicts."""
    if not text or not text.strip():
        return []
    raw_chunks = chunk_fn(text, chunk_size=chunk_size, overlap=chunk_overlap)
    stem = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in title.lower()).strip("_") or "doc"
    records = []
    for idx, chunk_text in enumerate(raw_chunks):
        records.append({
            "chunk_id": f"{stem}__{strategy}__{idx:04d}",
            "article": title,
            "source": source,
            "strategy": strategy,
            "chunk_index": idx,
            "text": chunk_text,
            "char_count": len(chunk_text),
            "word_count": len(chunk_text.split()),
        })
    return records
