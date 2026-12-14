"""
Declarative Pipeline Configuration for rag_platform.
Allows any workspace to customize its chunker, retrievers, RRF weights,
reranker, and generator without changing code.
"""

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List


@dataclass
class PipelineConfig:
    chunking_strategy: str = "recursive"
    chunk_size: int = 600
    chunk_overlap: int = 80
    retrievers: List[str] = field(default_factory=lambda: ["tfidf", "bm25", "minilm"])
    rrf_weights: Dict[str, float] = field(
        default_factory=lambda: {"tfidf": 0.8, "bm25": 1.0, "minilm": 1.5, "bge": 1.5}
    )
    rrf_k: int = 60
    reranker: str = "ms-marco-minilm"
    llm_provider: str = "ollama"
    llm_model: str = "llama3.2:3b"
    top_k_retrieve: int = 15
    top_n_context: int = 4
    use_query_expansion: bool = True
    abstention_threshold: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "PipelineConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def load(cls, path: str) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
