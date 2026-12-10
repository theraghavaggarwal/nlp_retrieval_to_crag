
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import time
import pandas as pd

from hybrid_retriever import HybridRetriever, CrossEncoderReranker
from rag_pipeline import LocalRAG, OllamaSLM

RESULTS_DIR = "result_csv"
os.makedirs(RESULTS_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# 15 Diverse Evaluation Queries (Exact + Paraphrased + Multi-Concept)
# Each query specifies:
#   - expected_article : target Wikipedia title
#   - answer_terms     : list of factual terms (at least 1 must appear in chunk
#                        to count as a true passage-level answer hit)
# -----------------------------------------------------------------------------
ABLATION_QUERIES = [
    {
        "id": "Q1",
        "type": "Paraphrase",
        "question": "Why did global temperatures stay mostly flat before 1970 despite rising emissions?",
        "expected_article": "Climate change",
        "answer_terms": ["sulfur", "aerosols", "dimming", "1970"],
    },
    {
        "id": "Q2",
        "type": "Factoid",
        "question": "What global temperature milestone was recorded in 2024 compared to pre-industrial levels?",
        "expected_article": "Climate change",
        "answer_terms": ["1.60", "2024", "1850", "paris"],
    },
    {
        "id": "Q3",
        "type": "Conceptual",
        "question": "How does a quantum bit behave differently from a traditional binary zero or one?",
        "expected_article": "Quantum computing",
        "answer_terms": ["superposition", "qubit", "state"],
    },
    {
        "id": "Q4",
        "type": "Technical",
        "question": "What phenomenon allows quantum computers to perform certain calculations exponentially faster?",
        "expected_article": "Quantum computing",
        "answer_terms": ["entanglement", "interference", "superposition", "shor"],
    },
    {
        "id": "Q5",
        "type": "Historical",
        "question": "What early military-funded network preceded the modern Internet and what protocol suite standardized it?",
        "expected_article": "History of the Internet",
        "answer_terms": ["arpanet", "tcp/ip", "protocol"],
    },
    {
        "id": "Q6",
        "type": "Paraphrase",
        "question": "How is genetic information encoded inside the twisted ladder molecule of living cells?",
        "expected_article": "DNA",
        "answer_terms": ["adenine", "cytosine", "guanine", "thymine", "nucleobases", "helix"],
    },
    {
        "id": "Q7",
        "type": "Factoid",
        "question": "Which scientists proposed the double-helix model of DNA in 1953?",
        "expected_article": "DNA",
        "answer_terms": ["watson", "crick", "franklin", "1953"],
    },
    {
        "id": "Q8",
        "type": "Conceptual",
        "question": "What are the three main anatomical structures that make up the human brain?",
        "expected_article": "Human brain",
        "answer_terms": ["cerebrum", "brainstem", "cerebellum"],
    },
    {
        "id": "Q9",
        "type": "Paraphrase",
        "question": "How do computers learn patterns from examples when training data has no labels?",
        "expected_article": "Machine learning",
        "answer_terms": ["unsupervised", "clustering", "labels", "patterns"],
    },
    {
        "id": "Q10",
        "type": "Conceptual",
        "question": "How does supervised machine learning train a model using labeled examples?",
        "expected_article": "Machine learning",
        "answer_terms": ["supervised", "labeled", "training", "inputs", "outputs"],
    },
    {
        "id": "Q11",
        "type": "Technical",
        "question": "How do transformer neural networks and attention mechanisms process human language?",
        "expected_article": "Natural language processing",
        "answer_terms": ["transformer", "attention", "deep learning", "neural"],
    },
    {
        "id": "Q12",
        "type": "Factoid",
        "question": "What are the most widely used clean energy sources that replenish naturally?",
        "expected_article": "Renewable energy",
        "answer_terms": ["solar", "wind", "hydro", "geothermal", "biomass"],
    },
    {
        "id": "Q13",
        "type": "Paraphrase",
        "question": "Which four rocky inner worlds orbit closest to the Sun?",
        "expected_article": "Solar System",
        "answer_terms": ["mercury", "venus", "earth", "mars", "terrestrial"],
    },
    {
        "id": "Q14",
        "type": "Factoid",
        "question": "What are the two largest gas giant planets in the outer Solar System?",
        "expected_article": "Solar System",
        "answer_terms": ["jupiter", "saturn"],
    },
    {
        "id": "Q15",
        "type": "Conceptual",
        "question": "What are the main safety, bias, and existential risks discussed in artificial intelligence?",
        "expected_article": "Artificial intelligence",
        "answer_terms": ["bias", "safety", "ethics", "risk", "hallucination", "misinformation"],
    },
]


def chunk_contains_answer(text: str, answer_terms: list[str]) -> bool:
    """Checks if a chunk text contains at least one of the factual answer terms."""
    lower = text.lower()
    return any(term.lower() in lower for term in answer_terms)


def evaluate_retrieval_hits(chunks: list[dict], expected_article: str, answer_terms: list[str]) -> dict:
    """Computes Article-level and strict Passage-level Hit@1, Hit@4, and MRR."""
    exp_art = expected_article.lower()

    art_hit1 = bool(chunks and chunks[0]["article"].lower() == exp_art)
    art_hit4 = any(c["article"].lower() == exp_art for c in chunks[:4])

    pass_hit1 = False
    pass_hit4 = False
    pass_rr = 0.0

    for rank, c in enumerate(chunks[:4], start=1):
        is_right_article = (c["article"].lower() == exp_art)
        has_fact = chunk_contains_answer(c["text"], answer_terms)
        if is_right_article and has_fact:
            if rank == 1:
                pass_hit1 = True
            pass_hit4 = True
            if pass_rr == 0.0:
                pass_rr = 1.0 / rank

    return {
        "art_hit1": art_hit1,
        "art_hit4": art_hit4,
        "pass_hit1": pass_hit1,
        "pass_hit4": pass_hit4,
        "pass_rr": pass_rr,
    }


def main():
    print("=" * 85)
    print("RAG ABLATION STUDY: 5 PROGRESSIVE CONFIGURATIONS ON 15 DIVERSE QUERIES")
    print("=" * 85)

    retriever = HybridRetriever(strategy="recursive")
    reranker = CrossEncoderReranker()
    rag = LocalRAG(strategy="recursive", slm_model="llama3.2:3b", reranker=reranker)
    # Reuse already-initialized retriever so we don't reload indices
    rag.retriever = retriever

    configs = [
        {"name": "1. Lexical Only (TF-IDF + BM25)",            "mode": "lexical", "rerank": False, "expand": False, "generate": False},
        {"name": "2. Dense Only (MiniLM-L6-v2)",               "mode": "dense",   "rerank": False, "expand": False, "generate": False},
        {"name": "3. Hybrid (TF-IDF + BM25 + MiniLM RRF)",     "mode": "full",    "rerank": False, "expand": False, "generate": False},
        {"name": "4. Hybrid + Cross-Encoder Reranker",         "mode": "full",    "rerank": True,  "expand": False, "generate": False},
        {"name": "5. Full RAG (Query Exp + Hybrid + Rerank + SLM)", "mode": "full", "rerank": True, "expand": True,  "generate": True},
    ]

    summary_rows = []
    detail_rows = []

    for cfg in configs:
        print(f"\n>>> Running {cfg['name']} ...", flush=True)
        art_h1, art_h4 = 0, 0
        pass_h1, pass_h4 = 0, 0
        rr_sum = 0.0
        ret_latencies = []
        tot_latencies = []
        cited_count = 0
        fact_covered_count = 0

        for item in ABLATION_QUERIES:
            q = item["question"]
            t_start = time.time()

            # Step A: Query Expansion (only Config 5)
            if cfg["expand"]:
                queries, exp_ms = rag.expand_query(q)
            else:
                queries, exp_ms = [q], 0.0

            # Step B: Retrieval
            t_ret0 = time.time()
            fetch_k = 15 if cfg["rerank"] else 4
            candidates = retriever.retrieve_hybrid(queries, top_k=fetch_k, mode=cfg["mode"])
            ret_ms = (time.time() - t_ret0) * 1000

            # Step C: Reranking
            t_rer0 = time.time()
            if cfg["rerank"]:
                final_chunks = reranker.rerank(q, candidates, top_n=4)
            else:
                final_chunks = candidates[:4]
            rer_ms = (time.time() - t_rer0) * 1000

            retrieval_total_ms = ret_ms + rer_ms
            ret_latencies.append(retrieval_total_ms)

            # Evaluate retrieval hits
            hits = evaluate_retrieval_hits(final_chunks, item["expected_article"], item["answer_terms"])
            art_h1 += int(hits["art_hit1"])
            art_h4 += int(hits["art_hit4"])
            pass_h1 += int(hits["pass_hit1"])
            pass_h4 += int(hits["pass_hit4"])
            rr_sum += hits["pass_rr"]

            # Step D: SLM Generation (only Config 5)
            answer_text = ""
            has_citation = False
            answer_has_fact = False
            gen_ms = 0.0

            if cfg["generate"]:
                ctx = rag.engineer_context(final_chunks)
                sys_p = (
                    "You are a precise, factual research assistant. Answer the user's question "
                    "STRICTLY using only the provided context documents below. "
                    "Cite your sources inline using [Doc 1], [Doc 2], etc."
                )
                usr_p = f"CONTEXT DOCUMENTS:\n{ctx}\n\nUSER QUESTION: {q}\n\nFACTUAL CITED ANSWER:"
                answer_text, gen_ms = rag.slm.generate(usr_p, system=sys_p, temperature=0.1, max_tokens=250)
                has_citation = bool(re.search(r"\[Doc\s*\d+\]", answer_text))
                answer_has_fact = chunk_contains_answer(answer_text, item["answer_terms"])
                cited_count += int(has_citation)
                fact_covered_count += int(answer_has_fact)
                print(f"    [{item['id']}] PassHit@1={hits['pass_hit1']} | Cited={has_citation} | FactOK={answer_has_fact} | {gen_ms:.0f}ms", flush=True)

            total_ms = (time.time() - t_start) * 1000
            tot_latencies.append(total_ms)

            detail_rows.append({
                "config": cfg["name"],
                "query_id": item["id"],
                "query_type": item["type"],
                "question": q,
                "expected_article": item["expected_article"],
                "top1_article": final_chunks[0]["article"] if final_chunks else "None",
                "article_hit1": hits["art_hit1"],
                "passage_hit1": hits["pass_hit1"],
                "passage_hit4": hits["pass_hit4"],
                "passage_rr": round(hits["pass_rr"], 4),
                "retrieval_ms": round(retrieval_total_ms, 1),
                "total_ms": round(total_ms, 1),
                "has_citation": has_citation if cfg["generate"] else "N/A",
                "answer_has_fact": answer_has_fact if cfg["generate"] else "N/A",
                "slm_answer": answer_text[:300].replace("\n", " ") if cfg["generate"] else "",
            })

        n = len(ABLATION_QUERIES)
        summary_rows.append({
            "Configuration": cfg["name"],
            "Article Hit@1 (%)": round((art_h1 / n) * 100, 1),
            "Article Hit@4 (%)": round((art_h4 / n) * 100, 1),
            "Passage Hit@1 (%)": round((pass_h1 / n) * 100, 1),
            "Passage Hit@4 (%)": round((pass_h4 / n) * 100, 1),
            "Passage MRR": round(rr_sum / n, 4),
            "Retrieval Latency (ms)": round(sum(ret_latencies) / n, 1),
            "Total Latency (ms)": round(sum(tot_latencies) / n, 1),
            "SLM Citation (%)": round((cited_count / n) * 100, 1) if cfg["generate"] else "N/A",
            "SLM Fact Accuracy (%)": round((fact_covered_count / n) * 100, 1) if cfg["generate"] else "N/A",
        })

    df_summary = pd.DataFrame(summary_rows)
    df_details = pd.DataFrame(detail_rows)

    metrics_path = os.path.join(RESULTS_DIR, "rag_ablation_metrics.csv")
    details_path = os.path.join(RESULTS_DIR, "rag_ablation_details.csv")
    df_summary.to_csv(metrics_path, index=False)
    df_details.to_csv(details_path, index=False)

    print("\n" + "=" * 85)
    print("RAG ABLATION STUDY SCORECARD (15 DIVERSE QUERIES)")
    print("=" * 85)
    print(df_summary.to_string(index=False))
    print("\n" + "=" * 85)
    print(f"[+] Saved ablation summary to '{metrics_path}'")
    print(f"[+] Saved query-level details to '{details_path}'")
    print("=" * 85)


if __name__ == "__main__":
    main()
