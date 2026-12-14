"""
rag_platform: A Modular, Generalized Retrieval & RAG Platform.

Exposes:
  - PipelineConfig : Declarative configuration for chunking, retrieval, reranking & generation.
  - Registry       : Plugin decorators/functions (`register_chunker`, `register_retriever`, etc.).
  - RAGPlatform    : Multi-workspace platform orchestrator (`create_workspace`, `ingest`, `query`).
"""

from rag_platform.config import PipelineConfig
from rag_platform.registry import (
    CHUNKER_REGISTRY,
    RETRIEVER_REGISTRY,
    RERANKER_REGISTRY,
    LLM_REGISTRY,
    register_chunker,
    register_retriever,
    register_reranker,
    register_llm,
)
from rag_platform.engine import RAGPlatform, Workspace

__all__ = [
    "PipelineConfig",
    "RAGPlatform",
    "Workspace",
    "CHUNKER_REGISTRY",
    "RETRIEVER_REGISTRY",
    "RERANKER_REGISTRY",
    "LLM_REGISTRY",
    "register_chunker",
    "register_retriever",
    "register_reranker",
    "register_llm",
]
