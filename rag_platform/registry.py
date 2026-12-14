"""
Pluggable Component Registry for rag_platform.
Allows developers to register custom Chunkers, Retrievers, Rerankers, and LLMs.
"""

from typing import Callable, Dict, Any

CHUNKER_REGISTRY: Dict[str, Callable[..., Any]] = {}
RETRIEVER_REGISTRY: Dict[str, Callable[..., Any]] = {}
RERANKER_REGISTRY: Dict[str, Callable[..., Any]] = {}
LLM_REGISTRY: Dict[str, Callable[..., Any]] = {}


def register_chunker(name: str):
    """Decorator to register a custom chunker function(text, chunk_size, overlap) -> list[str]."""
    def decorator(fn: Callable[..., Any]):
        CHUNKER_REGISTRY[name] = fn
        return fn
    return decorator


def register_retriever(name: str):
    """Decorator to register a custom retriever backend class or factory."""
    def decorator(cls_or_fn: Callable[..., Any]):
        RETRIEVER_REGISTRY[name] = cls_or_fn
        return cls_or_fn
    return decorator


def register_reranker(name: str):
    """Decorator to register a custom reranker backend."""
    def decorator(cls_or_fn: Callable[..., Any]):
        RERANKER_REGISTRY[name] = cls_or_fn
        return cls_or_fn
    return decorator


def register_llm(name: str):
    """Decorator to register a custom LLM/SLM provider."""
    def decorator(cls_or_fn: Callable[..., Any]):
        LLM_REGISTRY[name] = cls_or_fn
        return cls_or_fn
    return decorator


# -----------------------------------------------------------------------------
# Built-in Chunkers (wrapping our benchmarked implementations)
# -----------------------------------------------------------------------------
@register_chunker("recursive")
def _builtin_recursive(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    from chunking_bench import chunk_recursive
    return chunk_recursive(text, chunk_size=chunk_size, overlap=overlap)


@register_chunker("fixed_overlap")
def _builtin_fixed(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    from chunking_bench import chunk_fixed_overlap
    return chunk_fixed_overlap(text, chunk_size=chunk_size, overlap=overlap)


@register_chunker("sentence_window")
def _builtin_sentence_window(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    from chunking_bench import chunk_sentence_window
    return chunk_sentence_window(text, window=5, stride=2)


@register_chunker("semantic")
def _builtin_semantic(text: str, chunk_size: int = 600, overlap: int = 80) -> list[str]:
    from chunking_bench import chunk_semantic
    return chunk_semantic(text, threshold=0.35)


# -----------------------------------------------------------------------------
# Built-in Rerankers & LLMs
# -----------------------------------------------------------------------------
@register_reranker("ms-marco-minilm")
def _builtin_cross_encoder():
    from hybrid_retriever import CrossEncoderReranker
    return CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")


@register_reranker("none")
def _builtin_no_reranker():
    class NoOpReranker:
        def rerank(self, query: str, candidates: list[dict], top_n: int = 4) -> list[dict]:
            out = []
            for i, c in enumerate(candidates[:top_n], 1):
                item = dict(c)
                item["final_rank"] = i
                out.append(item)
            return out
    return NoOpReranker()


@register_llm("ollama")
def _builtin_ollama(model: str = "llama3.2:3b"):
    from rag_pipeline import OllamaSLM
    return OllamaSLM(model=model)
