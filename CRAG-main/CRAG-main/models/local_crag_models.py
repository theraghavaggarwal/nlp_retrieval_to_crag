"""
=============================================================================
Local CRAG Participant Models (Windows / Ollama llama3.2:3b Compatible)
=============================================================================
Implements Meta CRAG's participant interface (`get_batch_size`,
`batch_generate_answer`) without requiring Linux-only `vllm` or `auto_gptq`.

Models:
  1. VanillaOllamaModel   : Direct llama3.2:3b zero-shot (No-RAG baseline)
  2. LocalHybridCRAGModel : HTML Extraction + Recursive Chunking + Hybrid RRF
                            (TF-IDF + BM25 + MiniLM-L6-v2) + Cross-Encoder
                            Reranker (ms-marco-MiniLM-L-6-v2) + Corrective
                            Abstention Guard + Ollama llama3.2:3b
=============================================================================
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import time
import requests
import numpy as np
from typing import Any, Dict, List
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from models.utils import trim_predictions_to_max_token_length


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_SLM = "llama3.2:3b"

STOP_WORDS = {
    "the", "is", "a", "an", "and", "or", "to", "of", "in", "on", "at",
    "for", "it", "i", "am", "are", "was", "were", "my", "me", "that",
    "this", "with", "as", "by", "from", "be", "has", "have", "had"
}


def _ollama_generate(prompt: str, system: str = "", model: str = DEFAULT_SLM,
                     temperature: float = 0.0, max_tokens: int = 90) -> str:
    """Calls local Ollama bypassing any system HTTP proxy."""
    session = requests.Session()
    session.trust_env = False
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    if system:
        payload["system"] = system

    resp = session.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def _tokenize_bm25(text: str) -> List[str]:
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    filtered = [w for w in tokens if w not in STOP_WORDS]
    return filtered if filtered else tokens


def _html_to_clean_text(html_str: str) -> str:
    if not html_str:
        return ""
    soup = BeautifulSoup(html_str, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 20]
    return "\n".join(lines)


def _chunk_recursive(text: str, chunk_size: int = 600, overlap: int = 80) -> List[str]:
    if not text:
        return []
    separators = ["\n\n", "\n", ". ", "? ", "! ", " "]

    def _split(txt: str, seps: List[str]) -> List[str]:
        if not seps or len(txt) <= chunk_size:
            return [txt] if txt.strip() else []
        sep = seps[0]
        parts = txt.split(sep)
        result, buffer = [], ""
        for part in parts:
            if not part.strip():
                continue
            cand = (buffer + sep + part).strip() if buffer else part.strip()
            if len(cand) <= chunk_size:
                buffer = cand
            else:
                if buffer:
                    result.append(buffer)
                if len(part) > chunk_size:
                    result.extend(_split(part, seps[1:]))
                    buffer = ""
                else:
                    buffer = part.strip()
        if buffer:
            result.append(buffer)
        return result

    raw = _split(text, separators)
    if overlap == 0 or len(raw) <= 1:
        return raw
    final = [raw[0]]
    for i in range(1, len(raw)):
        final.append(raw[i - 1][-overlap:] + " " + raw[i])
    return final


class VanillaOllamaModel:
    """No-RAG baseline using local Ollama llama3.2:3b directly."""

    def __init__(self, model_name: str = DEFAULT_SLM):
        self.model_name = model_name

    def get_batch_size(self) -> int:
        return 1

    def batch_generate_answer(self, batch: Dict[str, Any]) -> List[str]:
        queries = batch["query"]
        query_times = batch["query_time"]
        answers = []

        sys_prompt = (
            "You are a concise, factual question-answering assistant. "
            "Answer in as few words as possible (1 short phrase or sentence, under 50 words). "
            "If you are not sure of the answer, respond ONLY with: i don't know"
        )
        for q, qt in zip(queries, query_times):
            prompt = f"Current Time: {qt}\nQuestion: {q}\nShort Answer:"
            try:
                ans = _ollama_generate(prompt, system=sys_prompt, model=self.model_name, temperature=0.0, max_tokens=75)
            except Exception:
                ans = "i don't know"
            answers.append(trim_predictions_to_max_token_length(ans))
        return answers


class LocalHybridCRAGModel:
    """
    Corrective Hybrid RAG tailored for Meta CRAG:
      1. Extracts clean text from pre-cached HTML `search_results`
      2. Recursive chunking
      3. Hybrid Retrieval: TF-IDF + BM25 + all-MiniLM-L6-v2 via RRF
      4. Cross-Encoder Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2
      5. Corrective Guard + Grounded Concise Generation (Ollama llama3.2:3b)
    """

    def __init__(self, model_name: str = DEFAULT_SLM, abstention_threshold: float = 0.02):
        self.model_name = model_name
        self.abstention_threshold = abstention_threshold
        print("[LocalHybridCRAGModel] Loading MiniLM-L6-v2 & Cross-Encoder ms-marco-MiniLM-L-6-v2...")
        self.dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def get_batch_size(self) -> int:
        return 1

    def _retrieve_and_rerank(self, query: str, search_results: List[Dict], top_n: int = 4) -> tuple[List[Dict], float]:
        chunks = []
        for sr in search_results:
            page_name = sr.get("page_name", "Web Page")
            snippet = sr.get("page_snippet", "")
            body_text = _html_to_clean_text(sr.get("page_result", ""))
            # Combine snippet + cleaned HTML body (capped per page to keep indexing fast)
            combined = f"{page_name}. {snippet}\n{body_text[:12000]}"
            for idx, ch in enumerate(_chunk_recursive(combined, chunk_size=600, overlap=80)):
                chunks.append({"page_name": page_name, "text": ch})

        if not chunks:
            return [], 0.0

        texts = [c["text"] for c in chunks]

        # 1. TF-IDF
        tfidf_scores = np.zeros(len(texts))
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            mat = vec.fit_transform(texts)
            q_vec = vec.transform([query])
            tfidf_scores = cosine_similarity(q_vec, mat).flatten()
        except ValueError:
            pass

        # 2. BM25
        tokenized = [_tokenize_bm25(t) for t in texts]
        bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)
        bm25_scores = bm25.get_scores(_tokenize_bm25(query))

        # 3. Dense MiniLM-L6-v2
        doc_embs = self.dense_model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
        q_emb = self.dense_model.encode([query], show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)[0]
        dense_scores = np.dot(doc_embs, q_emb)

        # Reciprocal Rank Fusion (RRF)
        rrf = {}
        fetch_k = min(20, len(texts))
        for sig_scores, w in [(tfidf_scores, 0.8), (bm25_scores, 1.0), (dense_scores, 1.5)]:
            top_idx = np.argsort(sig_scores)[::-1][:fetch_k]
            for rank, idx in enumerate(top_idx, 1):
                rrf[int(idx)] = rrf.get(int(idx), 0.0) + (w / (60 + rank))

        cand_indices = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:15]]
        candidates = [chunks[i] for i in cand_indices]

        # 4. Cross-Encoder Reranker
        pairs = [(query, c["text"]) for c in candidates]
        logits = self.reranker.predict(pairs, show_progress_bar=False)
        scored = []
        for c, logit in zip(candidates, logits):
            prob = float(1.0 / (1.0 + np.exp(-logit)))
            scored.append({"page_name": c["page_name"], "text": c["text"], "rerank_score": prob})

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_score = scored[0]["rerank_score"] if scored else 0.0
        return scored[:top_n], top_score

    def batch_generate_answer(self, batch: Dict[str, Any]) -> List[str]:
        queries = batch["query"]
        search_results_list = batch["search_results"]
        query_times = batch["query_time"]
        answers = []

        sys_prompt = (
            "You are a precise factual assistant for the CRAG benchmark. "
            "Answer the question using ONLY the provided reference passages and the Query Time. "
            "Give a direct, concise answer (1 short phrase or 1-2 sentences, under 50 words). "
            "If the passages do NOT contain enough information or if the question has a false premise, "
            "respond ONLY with: i don't know"
        )

        for q, sr_list, qt in zip(queries, search_results_list, query_times):
            top_chunks, top_conf = self._retrieve_and_rerank(q, sr_list, top_n=4)

            # Corrective RAG Guard: abstain if retrieval confidence is near zero
            if not top_chunks or top_conf < self.abstention_threshold:
                answers.append("i don't know")
                continue

            context_blocks = [
                f"[Ref {i}] ({c['page_name']} | conf={c['rerank_score']:.2f}):\n{c['text']}"
                for i, c in enumerate(top_chunks, 1)
            ]
            context_str = "\n\n".join(context_blocks)
            prompt = (
                f"Query Time: {qt}\n\n"
                f"Reference Passages:\n{context_str}\n\n"
                f"Question: {q}\n"
                f"Concise Factual Answer:"
            )
            try:
                ans = _ollama_generate(prompt, system=sys_prompt, model=self.model_name, temperature=0.0, max_tokens=75)
            except Exception:
                ans = "i don't know"
            answers.append(trim_predictions_to_max_token_length(ans))

        return answers
