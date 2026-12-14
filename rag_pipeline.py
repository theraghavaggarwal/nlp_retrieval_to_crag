
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import json
import time
import argparse
import requests
import pandas as pd

from hybrid_retriever import HybridRetriever, CrossEncoderReranker

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_SLM = "llama3.2:3b"
RESULTS_DIR = "result_csv"


class OllamaSLM:
    """Lightweight client for local Ollama REST API."""

    def __init__(self, model: str = DEFAULT_SLM, base_url: str = OLLAMA_URL):
        self.model = model
        self.base_url = base_url
        self.session = requests.Session()
        self.session.trust_env = False

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2, max_tokens: int = 400) -> tuple[str, float]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        if system:
            payload["system"] = system

        t0 = time.time()
        resp = self.session.post(self.base_url, json=payload, timeout=120)
        resp.raise_for_status()
        elapsed_ms = (time.time() - t0) * 1000
        return resp.json().get("response", "").strip(), elapsed_ms

    def generate_stream(self, prompt: str, system: str = "", temperature: float = 0.2, max_tokens: int = 400):
        """Yield (token_text, is_done, elapsed_ms) tuples from local Ollama streaming API."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        if system:
            payload["system"] = system

        t0 = time.time()
        with self.session.post(self.base_url, json=payload, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                chunk = json.loads(line)
                tok = chunk.get("response", "")
                done = bool(chunk.get("done", False))
                elapsed_ms = (time.time() - t0) * 1000
                yield tok, done, elapsed_ms
                if done:
                    break


class LocalRAG:
    """
    Full Local RAG Pipeline combining:
      - Query Expansion (SLM)
      - Hybrid Retrieval (TF-IDF + BM25 + MiniLM-L6-v2 via RRF)
      - Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)
      - Context Engineering + Grounded SLM Generation
    """

    def __init__(self, strategy: str = "recursive", slm_model: str = DEFAULT_SLM, reranker: CrossEncoderReranker | None = None):
        self.strategy = strategy
        self.retriever = HybridRetriever(strategy=strategy)
        self.reranker = reranker if reranker is not None else CrossEncoderReranker()
        self.slm = OllamaSLM(model=slm_model)

    def expand_query(self, query: str) -> tuple[list[str], float]:
        """
        Uses the local SLM to generate 2 concise alternative search queries
        (synonyms + technical terms) to boost retrieval recall.
        """
        sys_prompt = (
            "You are a search query optimizer. Given a user question, output ONLY "
            "2 alternative search queries (one per line, no numbering, no bullets, no extra text) "
            "using synonyms or related technical terms to improve document retrieval."
        )
        prompt = f"Question: {query}\nAlternative queries:"
        try:
            raw, elapsed_ms = self.slm.generate(prompt, system=sys_prompt, temperature=0.3, max_tokens=80)
            lines = [re.sub(r"^[\d\.\-\*\s]+", "", line).strip() for line in raw.splitlines()]
            expanded = [l for l in lines if len(l) > 6][:2]
            return [query] + expanded, elapsed_ms
        except Exception:
            return [query], 0.0

    def engineer_context(self, chunks: list[dict]) -> str:
        """
        Formats retrieved & reranked chunks into structured, citation-ready
        context blocks for the SLM prompt.
        """
        blocks = []
        for idx, c in enumerate(chunks, start=1):
            block = (
                f"[Doc {idx}] (Source: {c['article']} | Chunk: {c['chunk_id']} | "
                f"Relevance: {c.get('rerank_score', 0.0):.2f})\n"
                f"{c['text']}"
            )
            blocks.append(block)
        return "\n\n---\n\n".join(blocks)

    def answer(
        self,
        query: str,
        use_query_expansion: bool = True,
        use_reranker: bool = True,
        retrieval_mode: str = "full",
        top_k_retrieve: int = 15,
        top_n_context: int = 4
    ) -> dict:
        """Executes the full RAG pipeline for a single user question."""
        # 1. Query Expansion
        if use_query_expansion:
            queries, exp_ms = self.expand_query(query)
        else:
            queries, exp_ms = [query], 0.0

        # 2. Hybrid Retrieval (TF-IDF + BM25 + MiniLM via RRF)
        t_ret0 = time.time()
        candidates = self.retriever.retrieve_hybrid(queries, top_k=top_k_retrieve, mode=retrieval_mode)
        ret_ms = (time.time() - t_ret0) * 1000

        # 3. Cross-Encoder Reranking
        t_rer0 = time.time()
        if use_reranker:
            final_chunks = self.reranker.rerank(query, candidates, top_n=top_n_context)
        else:
            final_chunks = candidates[:top_n_context]
            for i, c in enumerate(final_chunks, 1):
                c["final_rank"] = i
        rer_ms = (time.time() - t_rer0) * 1000

        # 4. Context Engineering
        context_str = self.engineer_context(final_chunks)
        system_prompt = (
            "You are a precise, factual research assistant. Answer the user's question "
            "STRICTLY using only the provided context documents below. "
            "Do NOT use outside knowledge or invent facts. "
            "Cite your sources inline using [Doc 1], [Doc 2], etc. "
            "If the context does not contain enough information, state clearly: "
            "'I do not have enough information in the provided documents to answer this.'"
        )
        user_prompt = (
            f"CONTEXT DOCUMENTS:\n{context_str}\n\n"
            f"USER QUESTION: {query}\n\n"
            f"FACTUAL CITED ANSWER (3-5 concise sentences):"
        )

        # 5. Local SLM Generation
        answer_text, gen_ms = self.slm.generate(user_prompt, system=system_prompt, temperature=0.1, max_tokens=300)

        return {
            "query": query,
            "expanded_queries": queries[1:],
            "chunks": final_chunks,
            "answer": answer_text,
            "timings_ms": {
                "query_expansion": round(exp_ms, 1),
                "hybrid_retrieval": round(ret_ms, 1),
                "reranking": round(rer_ms, 1),
                "slm_generation": round(gen_ms, 1),
                "total": round(exp_ms + ret_ms + rer_ms + gen_ms, 1)
            }
        }


# -----------------------------------------------------------------------------
# Benchmark Suite: Evaluates RAG across 10 Wikipedia topics & 4 Chunking Strategies
# -----------------------------------------------------------------------------
BENCHMARK_QA = [
    {"question": "What caused global warming since the Industrial Revolution?", "expected_article": "Climate change"},
    {"question": "How does a qubit differ from a classical binary bit in quantum computing?", "expected_article": "Quantum computing"},
    {"question": "What role did ARPANET play in the history of the Internet?", "expected_article": "History of the Internet"},
    {"question": "What is the double helix structure of DNA and what are its base pairs?", "expected_article": "DNA"},
    {"question": "What are the main parts of the human brain and their functions?", "expected_article": "Human brain"},
    {"question": "What is the difference between supervised and unsupervised machine learning?", "expected_article": "Machine learning"},
    {"question": "How does natural language processing enable computers to understand human text?", "expected_article": "Natural language processing"},
    {"question": "What are the major types of renewable energy sources?", "expected_article": "Renewable energy"},
    {"question": "What are the four terrestrial planets in the Solar System?", "expected_article": "Solar System"},
    {"question": "What are the key goals and ethical concerns of artificial intelligence?", "expected_article": "Artificial intelligence"},
]


def run_chunking_retrieval_comparison(reranker: CrossEncoderReranker) -> pd.DataFrame:
    """
    Compares all 4 chunking strategies (fixed_overlap, sentence_window, recursive, semantic)
    on Top-1 and Top-4 retrieval accuracy (expected_article hit rate) using Hybrid + Reranker.
    """
    print("\n" + "=" * 80)
    print("BENCHMARK 1: CHUNKING STRATEGIES COMPARISON (HYBRID + CROSS-ENCODER RERANKER)")
    print("=" * 80)

    strategies = ["fixed_overlap", "sentence_window", "recursive", "semantic"]
    rows = []

    for strat in strategies:
        retriever = HybridRetriever(strategy=strat)
        hit1, hit4 = 0, 0
        latencies = []
        top1_scores = []

        for item in BENCHMARK_QA:
            q = item["question"]
            expected = item["expected_article"].lower()

            t0 = time.time()
            cands = retriever.retrieve_hybrid(q, top_k=15, mode="full")
            reranked = reranker.rerank(q, cands, top_n=4)
            latencies.append((time.time() - t0) * 1000)

            articles = [c["article"].lower() for c in reranked]
            if articles and articles[0] == expected:
                hit1 += 1
            if expected in articles:
                hit4 += 1
            if reranked:
                top1_scores.append(reranked[0]["rerank_score"])

        n = len(BENCHMARK_QA)
        rows.append({
            "Chunking Strategy": strat,
            "Total Chunks": len(retriever.chunks),
            "Article Hit@1 (%)": round((hit1 / n) * 100, 1),
            "Article Hit@4 (%)": round((hit4 / n) * 100, 1),
            "Avg Rerank Conf": round(sum(top1_scores) / len(top1_scores), 4) if top1_scores else 0.0,
            "Avg Latency (ms)": round(sum(latencies) / len(latencies), 1),
        })

    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "rag_chunking_comparison.csv")
    df.to_csv(out_csv, index=False)
    print("\n" + df.to_string(index=False))
    print(f"\n[+] Saved chunking RAG comparison to '{out_csv}'")
    return df


def run_end_to_end_rag_benchmark(rag: LocalRAG) -> pd.DataFrame:
    """Runs full end-to-end RAG (Query Expansion + Hybrid + Reranker + Ollama SLM) on benchmark Qs."""
    print("\n" + "=" * 80)
    print(f"BENCHMARK 2: END-TO-END LOCAL RAG (Strategy: {rag.strategy} | SLM: {rag.slm.model})")
    print("=" * 80)

    rows = []
    for idx, item in enumerate(BENCHMARK_QA, start=1):
        q = item["question"]
        expected = item["expected_article"]
        print(f"\n[{idx}/{len(BENCHMARK_QA)}] Question: {q}")

        res = rag.answer(q, use_query_expansion=True, use_reranker=True, retrieval_mode="full")
        top_articles = [c["article"] for c in res["chunks"]]
        t = res["timings_ms"]

        print(f"  Expanded : {res['expanded_queries']}")
        print(f"  Sources  : {top_articles} (Expected: {expected})")
        print(f"  Timings  : Exp={t['query_expansion']}ms | Ret={t['hybrid_retrieval']}ms | "
              f"Rerank={t['reranking']}ms | SLM={t['slm_generation']}ms | Total={t['total']}ms")
        print(f"  Answer   : {res['answer']}")

        rows.append({
            "question": q,
            "expected_article": expected,
            "top1_retrieved_article": top_articles[0] if top_articles else "None",
            "hit_at_1": (top_articles[0].lower() == expected.lower()) if top_articles else False,
            "hit_at_4": any(a.lower() == expected.lower() for a in top_articles),
            "expanded_queries": " | ".join(res["expanded_queries"]),
            "top1_rerank_score": res["chunks"][0]["rerank_score"] if res["chunks"] else 0.0,
            "answer": res["answer"],
            "total_latency_ms": t["total"],
            "slm_latency_ms": t["slm_generation"],
        })

    df = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_csv = os.path.join(RESULTS_DIR, "rag_qa_results.csv")
    df.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"RAG Benchmark Complete! Hit@1: {df['hit_at_1'].mean()*100:.1f}% | Hit@4: {df['hit_at_4'].mean()*100:.1f}%")
    print(f"[+] Saved full Q&A outputs to '{out_csv}'")
    print("=" * 80)
    return df


def interactive_mode(rag: LocalRAG):
    print("\n" + "=" * 80)
    print(f"LOCAL RAG INTERACTIVE CHAT (Strategy: {rag.strategy} | SLM: {rag.slm.model})")
    print("Type your question below, or 'exit' to quit.")
    print("=" * 80)

    while True:
        try:
            q = input("\nAsk a question > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        res = rag.answer(q)
        print("\n[Expanded Queries]:", res["expanded_queries"])
        print("[Top Retrieved Sources]:")
        for i, c in enumerate(res["chunks"], 1):
            print(f"  Doc {i}: {c['article']} ({c['chunk_id']}) | Rerank Conf: {c['rerank_score']:.3f}")
        print(f"\n[SLM Answer ({res['timings_ms']['total']} ms)]:\n{res['answer']}")


def main():
    parser = argparse.ArgumentParser(description="Local RAG Pipeline")
    parser.add_argument("--strategy", default="recursive",
                        choices=["fixed_overlap", "sentence_window", "recursive", "semantic"],
                        help="Chunking strategy to use")
    parser.add_argument("--model", default=DEFAULT_SLM, help="Ollama SLM model name")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive Q&A CLI")
    parser.add_argument("--query", type=str, default=None, help="Run a single query and exit")
    args = parser.parse_args()

    reranker = CrossEncoderReranker()

    if args.query:
        rag = LocalRAG(strategy=args.strategy, slm_model=args.model, reranker=reranker)
        res = rag.answer(args.query)
        print("\nExpanded Queries:", res["expanded_queries"])
        print("Retrieved Sources:", [f"{c['article']} ({c['rerank_score']:.3f})" for c in res["chunks"]])
        print("\nAnswer:\n" + res["answer"])
        return

    if args.interactive:
        rag = LocalRAG(strategy=args.strategy, slm_model=args.model, reranker=reranker)
        interactive_mode(rag)
        return

    # Default: Run both Chunking Comparison & Full End-to-End RAG Benchmark
    run_chunking_retrieval_comparison(reranker)
    rag = LocalRAG(strategy=args.strategy, slm_model=args.model, reranker=reranker)
    run_end_to_end_rag_benchmark(rag)


if __name__ == "__main__":
    main()
