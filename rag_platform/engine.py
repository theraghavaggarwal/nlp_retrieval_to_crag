"""
Core Platform Engine: Multi-Workspace RAG Orchestrator.

Turns the single-purpose Wikipedia demo into a generalized, multi-workspace
retrieval & RAG platform with pluggable chunkers, retrievers, rerankers, and LLMs.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import glob
import json
import time
import numpy as np
from typing import Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag_platform.config import PipelineConfig
from rag_platform.registry import (
    CHUNKER_REGISTRY,
    RERANKER_REGISTRY,
    LLM_REGISTRY,
)
from rag_platform.ingestion import load_text_from_file, build_chunk_records

STOP_WORDS = {
    "the", "is", "a", "an", "and", "or", "to", "of", "in", "on", "at",
    "for", "it", "i", "am", "are", "was", "were", "my", "me", "that",
    "this", "with", "as", "by", "from", "be", "has", "have", "had"
}


def _tokenize_bm25(text: str) -> list[str]:
    tokens = re.findall(r"\b[a-z0-9]+\b", text.lower())
    filtered = [w for w in tokens if w not in STOP_WORDS]
    return filtered if filtered else tokens


class Workspace:
    """An isolated knowledge base with its own documents, chunks, indices, and PipelineConfig."""

    def __init__(
        self,
        name: str,
        workspace_dir: str,
        config: PipelineConfig,
        dense_model: Optional[SentenceTransformer] = None,
        reranker_cache: Optional[dict] = None,
        chunks_override_dir: Optional[str] = None,
    ):
        self.name = name
        self.workspace_dir = workspace_dir
        self.config = config
        self.chunks_override_dir = chunks_override_dir
        self._dense_model = dense_model
        self._reranker_cache = reranker_cache if reranker_cache is not None else {}

        os.makedirs(self.workspace_dir, exist_ok=True)
        self.chunks_file = os.path.join(self.workspace_dir, "chunks.json")
        self.config_file = os.path.join(self.workspace_dir, "config.json")
        self.emb_cache_file = os.path.join(self.workspace_dir, "minilm_embeddings.npy")

        self.chunks: List[Dict] = []
        self.texts: List[str] = []
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.bm25 = None
        self.dense_embeddings = None

        self._load_existing_chunks()
        if self.chunks:
            self._build_indices()

    def _get_dense_model(self) -> SentenceTransformer:
        if self._dense_model is None:
            self._dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return self._dense_model

    def _get_reranker(self, reranker_name: str):
        if reranker_name not in self._reranker_cache:
            if reranker_name not in RERANKER_REGISTRY:
                raise KeyError(f"Unknown reranker '{reranker_name}'. Available: {list(RERANKER_REGISTRY.keys())}")
            self._reranker_cache[reranker_name] = RERANKER_REGISTRY[reranker_name]()
        return self._reranker_cache[reranker_name]

    def _get_llm(self):
        provider = self.config.llm_provider
        if provider not in LLM_REGISTRY:
            raise KeyError(f"Unknown LLM provider '{provider}'. Available: {list(LLM_REGISTRY.keys())}")
        return LLM_REGISTRY[provider](model=self.config.llm_model)

    def _load_existing_chunks(self):
        if self.chunks_override_dir and os.path.exists(self.chunks_override_dir):
            all_chunks = []
            for jf in sorted(glob.glob(os.path.join(self.chunks_override_dir, "*.json"))):
                with open(jf, "r", encoding="utf-8") as f:
                    all_chunks.extend(json.load(f))
            self.chunks = all_chunks
            override_emb = os.path.join(self.chunks_override_dir, "minilm_embeddings.npy")
            if os.path.exists(override_emb):
                self.emb_cache_file = override_emb
        elif os.path.exists(self.chunks_file):
            with open(self.chunks_file, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        self.texts = [c["text"] for c in self.chunks]

    def _build_indices(self, force_recompute_dense: bool = False):
        if not self.texts:
            return
        # 1. TF-IDF
        self.tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.texts)

        # 2. BM25
        self.bm25 = BM25Okapi([_tokenize_bm25(t) for t in self.texts], k1=1.5, b=0.75)

        # 3. Dense MiniLM
        if not force_recompute_dense and os.path.exists(self.emb_cache_file):
            cached = np.load(self.emb_cache_file)
            if len(cached) == len(self.texts):
                self.dense_embeddings = cached
                return

        model = self._get_dense_model()
        self.dense_embeddings = model.encode(
            self.texts, batch_size=64, show_progress_bar=False,
            normalize_embeddings=True, convert_to_numpy=True
        )
        np.save(self.emb_cache_file, self.dense_embeddings)

    def ingest_text(self, title: str, text: str, source: str = "custom", rebuild: bool = True) -> int:
        strategy = self.config.chunking_strategy
        if strategy not in CHUNKER_REGISTRY:
            raise KeyError(f"Unknown chunker '{strategy}'. Available: {list(CHUNKER_REGISTRY.keys())}")
        new_records = build_chunk_records(
            title=title, text=text, strategy=strategy, chunk_fn=CHUNKER_REGISTRY[strategy],
            source=source, chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap
        )
        if not new_records:
            return 0
        self.chunks.extend(new_records)
        self.texts = [c["text"] for c in self.chunks]
        with open(self.chunks_file, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)
        if rebuild:
            self._build_indices(force_recompute_dense=True)
        return len(new_records)

    def ingest_file(self, filepath: str, rebuild: bool = True) -> int:
        title, text = load_text_from_file(filepath)
        return self.ingest_text(title=title, text=text, source=os.path.basename(filepath), rebuild=rebuild)

    def retrieve(self, queries: List[str], mode: str = "full", top_k: int = 15) -> List[Dict]:
        if not self.chunks:
            return []

        rrf_scores = {}
        signal_ranks = {}
        fetch_k = max(top_k * 2, 30)
        weights = self.config.rrf_weights
        rrf_k = self.config.rrf_k

        for q in queries:
            runs = {}
            if mode in ("lexical", "full"):
                q_vec = self.tfidf_vectorizer.transform([q])
                t_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
                t_idx = np.argsort(t_scores)[::-1][:fetch_k]
                runs["tfidf"] = [(int(i), float(t_scores[i])) for i in t_idx if t_scores[i] > 0]

                b_scores = self.bm25.get_scores(_tokenize_bm25(q))
                b_idx = np.argsort(b_scores)[::-1][:fetch_k]
                runs["bm25"] = [(int(i), float(b_scores[i])) for i in b_idx if b_scores[i] > 0]

            if mode in ("dense", "full"):
                q_emb = self._get_dense_model().encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
                d_scores = np.dot(self.dense_embeddings, q_emb)
                d_idx = np.argsort(d_scores)[::-1][:fetch_k]
                runs["minilm"] = [(int(i), float(d_scores[i])) for i in d_idx]

            for sig, ranked in runs.items():
                w = weights.get(sig, 1.0)
                for rank, (doc_idx, _) in enumerate(ranked, 1):
                    rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (w / (rrf_k + rank))
                    signal_ranks.setdefault(doc_idx, {})
                    prev = signal_ranks[doc_idx].get(sig)
                    if prev is None or rank < prev:
                        signal_ranks[doc_idx][sig] = rank

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for rank, (doc_idx, score) in enumerate(sorted_docs, 1):
            c = dict(self.chunks[doc_idx])
            c["hybrid_rank"] = rank
            c["rrf_score"] = round(score, 5)
            c["signal_ranks"] = signal_ranks.get(doc_idx, {})
            results.append(c)
        return results

    def query(
        self,
        question: str,
        mode: str = "full",
        use_query_expansion: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
    ) -> Dict:
        if not self.chunks:
            return {
                "workspace": self.name,
                "query": question,
                "expanded_queries": [],
                "chunks": [],
                "answer": "Workspace has no indexed documents yet. Please ingest documents first.",
                "timings_ms": {"query_expansion": 0, "hybrid_retrieval": 0, "reranking": 0, "slm_generation": 0, "total": 0},
            }

        slm = self._get_llm()
        do_expand = self.config.use_query_expansion if use_query_expansion is None else use_query_expansion
        do_rerank = (self.config.reranker != "none") if use_reranker is None else use_reranker

        # 1. Query Expansion
        expanded_queries, exp_ms = [], 0.0
        if do_expand:
            sys_p = (
                "You are a search query optimizer. Output ONLY 2 alternative search queries "
                "(one per line, no numbering) using synonyms or related terms."
            )
            try:
                raw, exp_ms = slm.generate(f"Question: {question}\nAlternative queries:", system=sys_p, temperature=0.3, max_tokens=80)
                lines = [re.sub(r"^[\d\.\-\*\s]+", "", l).strip() for l in raw.splitlines()]
                expanded_queries = [l for l in lines if len(l) > 6][:2]
            except Exception:
                expanded_queries = []

        # 2. Hybrid Retrieval
        t0 = time.time()
        candidates = self.retrieve([question] + expanded_queries, mode=mode, top_k=self.config.top_k_retrieve)
        ret_ms = (time.time() - t0) * 1000

        # 3. Reranking
        t1 = time.time()
        reranker_key = self.config.reranker if do_rerank else "none"
        reranker = self._get_reranker(reranker_key)
        final_chunks = reranker.rerank(question, candidates, top_n=self.config.top_n_context)
        rer_ms = (time.time() - t1) * 1000

        # 4. Context Engineering + Corrective Abstention Guard
        top_conf = final_chunks[0].get("rerank_score", 1.0) if final_chunks else 0.0
        if not final_chunks or (do_rerank and top_conf < self.config.abstention_threshold):
            return {
                "workspace": self.name,
                "query": question,
                "expanded_queries": expanded_queries,
                "chunks": final_chunks,
                "answer": "I do not have enough high-confidence information in this workspace to answer that question.",
                "timings_ms": {
                    "query_expansion": round(exp_ms, 1),
                    "hybrid_retrieval": round(ret_ms, 1),
                    "reranking": round(rer_ms, 1),
                    "slm_generation": 0.0,
                    "total": round(exp_ms + ret_ms + rer_ms, 1),
                },
            }

        ctx_blocks = [
            f"[Doc {i}] (Source: {c['article']} | Chunk: {c['chunk_id']} | Conf: {c.get('rerank_score', 0.0):.2f})\n{c['text']}"
            for i, c in enumerate(final_chunks, 1)
        ]
        sys_prompt = (
            "You are a precise, factual research assistant. Answer STRICTLY using the provided context documents. "
            "Cite sources inline using [Doc 1], [Doc 2], etc. "
            "If the context does not contain the answer, say 'I do not have enough information in the provided documents.'"
        )
        user_prompt = f"CONTEXT:\n" + "\n\n---\n\n".join(ctx_blocks) + f"\n\nQUESTION: {question}\n\nCITED ANSWER:"
        answer_text, gen_ms = slm.generate(user_prompt, system=sys_prompt, temperature=0.1, max_tokens=300)

        return {
            "workspace": self.name,
            "query": question,
            "expanded_queries": expanded_queries,
            "chunks": final_chunks,
            "answer": answer_text,
            "timings_ms": {
                "query_expansion": round(exp_ms, 1),
                "hybrid_retrieval": round(ret_ms, 1),
                "reranking": round(rer_ms, 1),
                "slm_generation": round(gen_ms, 1),
                "total": round(exp_ms + ret_ms + rer_ms + gen_ms, 1),
            },
        }

    def query_stream(
        self,
        question: str,
        mode: str = "full",
        use_query_expansion: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
        history: Optional[List[Dict]] = None,
    ):
        """Stream retrieval metadata first, then Ollama tokens in real time."""
        if not self.chunks:
            msg = "Workspace has no indexed documents yet. Please ingest documents first."
            yield {"type": "retrieval", "workspace": self.name, "query": question, "expanded_queries": [], "chunks": [],
                   "timings_ms": {"query_expansion": 0, "hybrid_retrieval": 0, "reranking": 0}}
            yield {"type": "token", "token": msg}
            yield {"type": "done", "answer": msg,
                   "timings_ms": {"query_expansion": 0, "hybrid_retrieval": 0, "reranking": 0, "slm_generation": 0, "total": 0}}
            return

        slm = self._get_llm()
        do_expand = self.config.use_query_expansion if use_query_expansion is None else use_query_expansion
        do_rerank = (self.config.reranker != "none") if use_reranker is None else use_reranker

        hist = (history or [])[-6:]
        prior_users = [h.get("content", "") for h in hist if h.get("role") == "user" and h.get("content")]
        retrieval_base = [question]
        if prior_users and len(question.split()) <= 8:
            retrieval_base.append(f"{prior_users[-1]} {question}")

        expanded_queries, exp_ms = [], 0.0
        if do_expand:
            sys_p = (
                "You are a search query optimizer. Output ONLY 2 alternative search queries "
                "(one per line, no numbering) using synonyms or related terms."
            )
            try:
                raw, exp_ms = slm.generate(f"Question: {question}\nAlternative queries:", system=sys_p, temperature=0.3, max_tokens=80)
                lines = [re.sub(r"^[\d\.\-\*\s]+", "", l).strip() for l in raw.splitlines()]
                expanded_queries = [l for l in lines if len(l) > 6][:2]
            except Exception:
                expanded_queries = []

        t0 = time.time()
        candidates = self.retrieve(retrieval_base + expanded_queries, mode=mode, top_k=self.config.top_k_retrieve)
        ret_ms = (time.time() - t0) * 1000

        t1 = time.time()
        reranker_key = self.config.reranker if do_rerank else "none"
        reranker = self._get_reranker(reranker_key)
        final_chunks = reranker.rerank(question, candidates, top_n=self.config.top_n_context)
        rer_ms = (time.time() - t1) * 1000

        yield {
            "type": "retrieval",
            "workspace": self.name,
            "query": question,
            "expanded_queries": expanded_queries,
            "chunks": final_chunks,
            "timings_ms": {
                "query_expansion": round(exp_ms, 1),
                "hybrid_retrieval": round(ret_ms, 1),
                "reranking": round(rer_ms, 1),
            },
        }

        top_conf = final_chunks[0].get("rerank_score", 1.0) if final_chunks else 0.0
        if not final_chunks or (do_rerank and top_conf < self.config.abstention_threshold):
            msg = "I do not have enough high-confidence information in this workspace to answer that question."
            yield {"type": "token", "token": msg}
            yield {
                "type": "done",
                "answer": msg,
                "timings_ms": {
                    "query_expansion": round(exp_ms, 1),
                    "hybrid_retrieval": round(ret_ms, 1),
                    "reranking": round(rer_ms, 1),
                    "slm_generation": 0.0,
                    "total": round(exp_ms + ret_ms + rer_ms, 1),
                },
            }
            return

        ctx_blocks = [
            f"[Doc {i}] (Source: {c['article']} | Chunk: {c['chunk_id']} | Conf: {c.get('rerank_score', 0.0):.2f})\n{c['text']}"
            for i, c in enumerate(final_chunks, 1)
        ]
        hist_text = ""
        if hist:
            hist_lines = [f"{h.get('role', 'user').upper()}: {str(h.get('content', ''))[:240]}" for h in hist[-4:]]
            hist_text = "RECENT CONVERSATION:\n" + "\n".join(hist_lines) + "\n\n"

        sys_prompt = (
            "You are MARIA, a precise factual research assistant. Answer STRICTLY using the provided context documents. "
            "Cite sources inline using [Doc 1], [Doc 2], etc. "
            "If the context does not contain the answer, say 'I do not have enough information in the provided documents.'"
        )
        user_prompt = hist_text + "CONTEXT:\n" + "\n\n---\n\n".join(ctx_blocks) + f"\n\nQUESTION: {question}\n\nCITED ANSWER:"

        full_answer = []
        gen_ms = 0.0
        if hasattr(slm, "generate_stream"):
            for tok, is_done, elapsed in slm.generate_stream(user_prompt, system=sys_prompt, temperature=0.1, max_tokens=300):
                gen_ms = elapsed
                if tok:
                    full_answer.append(tok)
                    yield {"type": "token", "token": tok}
        else:
            ans, gen_ms = slm.generate(user_prompt, system=sys_prompt, temperature=0.1, max_tokens=300)
            full_answer.append(ans)
            yield {"type": "token", "token": ans}

        yield {
            "type": "done",
            "answer": "".join(full_answer).strip(),
            "timings_ms": {
                "query_expansion": round(exp_ms, 1),
                "hybrid_retrieval": round(ret_ms, 1),
                "reranking": round(rer_ms, 1),
                "slm_generation": round(gen_ms, 1),
                "total": round(exp_ms + ret_ms + rer_ms + gen_ms, 1),
            },
        }

    def info(self) -> Dict:
        articles = sorted({c["article"] for c in self.chunks})
        return {
            "name": self.name,
            "num_chunks": len(self.chunks),
            "num_documents": len(articles),
            "documents": articles[:25],
            "config": self.config.to_dict(),
        }


class RAGPlatform:
    """Multi-Workspace RAG Platform managing isolated knowledge bases & shared model caches."""

    def __init__(self, workspaces_root: str = "workspaces", default_wiki_chunks_root: str = os.path.join("data", "chunks")):
        self.workspaces_root = workspaces_root
        self.default_wiki_chunks_root = default_wiki_chunks_root
        os.makedirs(self.workspaces_root, exist_ok=True)

        self._dense_model: Optional[SentenceTransformer] = None
        self._reranker_cache: Dict = {}
        self._workspaces: Dict[str, Workspace] = {}

        self._discover_workspaces()

    def _get_dense_model(self) -> SentenceTransformer:
        if self._dense_model is None:
            self._dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return self._dense_model

    def _discover_workspaces(self):
        # 1. Auto-register built-in Wikipedia demo workspace if chunks exist
        wiki_rec_dir = os.path.join(self.default_wiki_chunks_root, "recursive")
        if os.path.exists(wiki_rec_dir):
            self._workspaces["wikipedia_10"] = Workspace(
                name="wikipedia_10",
                workspace_dir=os.path.join(self.workspaces_root, "wikipedia_10"),
                config=PipelineConfig(chunking_strategy="recursive"),
                dense_model=self._get_dense_model(),
                reranker_cache=self._reranker_cache,
                chunks_override_dir=wiki_rec_dir,
            )

        # 2. Load any user-created custom workspaces
        for entry in sorted(os.listdir(self.workspaces_root)):
            if entry == "wikipedia_10":
                continue
            w_dir = os.path.join(self.workspaces_root, entry)
            cfg_path = os.path.join(w_dir, "config.json")
            if os.path.isdir(w_dir) and os.path.exists(cfg_path):
                cfg = PipelineConfig.load(cfg_path)
                self._workspaces[entry] = Workspace(
                    name=entry,
                    workspace_dir=w_dir,
                    config=cfg,
                    dense_model=self._get_dense_model(),
                    reranker_cache=self._reranker_cache,
                )

    def list_workspaces(self) -> List[Dict]:
        return [ws.info() for ws in self._workspaces.values()]

    def create_workspace(self, name: str, config: Optional[PipelineConfig] = None) -> Workspace:
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
        if not safe_name:
            raise ValueError("Workspace name cannot be empty.")
        cfg = config or PipelineConfig()
        w_dir = os.path.join(self.workspaces_root, safe_name)
        os.makedirs(w_dir, exist_ok=True)
        cfg.save(os.path.join(w_dir, "config.json"))
        ws = Workspace(
            name=safe_name,
            workspace_dir=w_dir,
            config=cfg,
            dense_model=self._get_dense_model(),
            reranker_cache=self._reranker_cache,
        )
        self._workspaces[safe_name] = ws
        return ws

    def get_workspace(self, name: str = "wikipedia_10") -> Workspace:
        if name not in self._workspaces:
            raise KeyError(f"Workspace '{name}' not found. Available: {list(self._workspaces.keys())}")
        return self._workspaces[name]
