"""Runtime configuration, all overridable via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    # Chunking
    chunk_chars: int = 1200
    chunk_overlap: int = 200

    # Ingestion caps (keep free-tier demos responsive)
    max_file_bytes: int = 500_000
    max_files_per_source: int = 400
    max_chunks_per_source: int = 4000
    max_upload_bytes: int = 25_000_000

    # Retrieval / chat
    top_k: int = 6
    memory_turns: int = 8  # user+assistant pairs kept per session
    min_confidence: float = 0.08  # below this, refuse instead of hallucinating

    # Embeddings: "hashing" (offline, deterministic) or "fastembed" (semantic)
    embedding_backend: str = "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Optional Qdrant vector store: set REPOMIND_QDRANT_URL or REPOMIND_QDRANT=1
    qdrant_url: str = ""
    qdrant_path: str = ""

    # Optional LLM answer composition
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    github_token: str = ""

    @classmethod
    def from_env(cls) -> "Config":
        cfg = cls()
        cfg.embedding_backend = os.getenv("REPOMIND_EMBEDDINGS", cfg.embedding_backend).lower()
        cfg.qdrant_url = os.getenv("REPOMIND_QDRANT_URL", "")
        if os.getenv("REPOMIND_QDRANT") == "1" and not cfg.qdrant_url:
            cfg.qdrant_path = os.getenv("REPOMIND_QDRANT_PATH", "data/qdrant")
        cfg.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        cfg.openai_model = os.getenv("REPOMIND_OPENAI_MODEL", cfg.openai_model)
        cfg.github_token = os.getenv("GITHUB_TOKEN", "")
        return cfg
