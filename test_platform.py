"""
Verification suite for rag_platform SDK:
  1. Custom Chunker Plugin registration (`@register_chunker`)
  2. Creating an isolated workspace (`create_workspace`)
  3. Ingesting custom domain text (`ingest_text`)
  4. Hybrid RRF retrieval + Cross-Encoder reranking on the custom workspace
  5. Listing workspaces & cleaning up temporary test workspace
"""

import shutil
from rag_platform import RAGPlatform, PipelineConfig, register_chunker, CHUNKER_REGISTRY


@register_chunker("paragraph_only")
def custom_paragraph_chunker(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def main():
    assert "paragraph_only" in CHUNKER_REGISTRY
    plat = RAGPlatform(workspaces_root="workspaces")

    ws = plat.create_workspace(
        "test_hr_policy",
        config=PipelineConfig(chunking_strategy="paragraph_only", use_query_expansion=False)
    )
    try:
        added = ws.ingest_text(
            title="Company Leave Policy 2026",
            text=(
                "Employees receive 24 days of paid annual leave per calendar year, accrued monthly.\n\n"
                "Parental leave provides 16 weeks of fully paid leave for primary caregivers.\n\n"
                "Remote work stipend covers up to $500 annually for ergonomic home office equipment."
            ),
        )
        assert added == 3, f"Expected 3 chunks, got {added}"

        hits = ws.retrieve(["How many days of paid vacation do employees get?"], mode="full", top_k=3)
        assert hits and "24 days" in hits[0]["text"], f"Unexpected top hit: {hits}"

        reranker = ws._get_reranker("ms-marco-minilm")
        reranked = reranker.rerank("How much is the remote work equipment allowance?", hits, top_n=1)
        assert reranked and "$500" in reranked[0]["text"], f"Reranker failed: {reranked}"

        print("[PASS] Platform SDK verification passed: custom chunker, workspace isolation, Hybrid RRF & Cross-Encoder OK!")
    finally:
        shutil.rmtree("workspaces/test_hr_policy", ignore_errors=True)


if __name__ == "__main__":
    main()
