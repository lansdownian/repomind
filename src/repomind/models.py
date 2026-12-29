"""Core data types shared across RepoMind."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class Section:
    """A unit of extracted text before chunking (a page, slide, sheet, file...)."""

    text: str
    locator: str = ""  # e.g. "page 3", "slide 2", "sheet 'Sales'", "lines 10-40"


@dataclass
class Chunk:
    text: str
    source_id: str
    source_name: str  # repo "owner/repo" or uploaded file name
    path: str  # file path inside the repo, or the document name
    locator: str = ""
    chunk_id: str = field(default_factory=lambda: new_id("chk"))

    @property
    def citation(self) -> str:
        loc = f", {self.locator}" if self.locator else ""
        return f"[source: {self.path}{loc}]"

    @property
    def content_hash(self) -> str:
        return hashlib.sha1(self.text.encode("utf-8", "ignore")).hexdigest()[:12]


@dataclass
class Source:
    """One ingested thing: a GitHub repo or an uploaded document."""

    name: str
    kind: str  # "github" | "document"
    origin: str  # URL or file name
    source_id: str = field(default_factory=lambda: new_id("src"))
    file_count: int = 0
    chunk_count: int = 0
    created_at: float = field(default_factory=time.time)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.source_id,
            "name": self.name,
            "kind": self.kind,
            "origin": self.origin,
            "files": self.file_count,
            "chunks": self.chunk_count,
            "created_at": self.created_at,
            "notes": self.notes,
        }


@dataclass
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str
    citations: list[str] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    lexical_score: float = 0.0
    semantic_score: float = 0.0


@dataclass
class ChatResult:
    answer: str
    citations: list[str]
    confidence: float
    grounded: bool
    rewritten_query: str
    sources_used: list[str] = field(default_factory=list)
    engine: str = "extractive"  # e.g. "Anthropic Claude claude-sonnet-5-5"
    note: str = ""  # e.g. LLM fallback explanation, key-free

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "citations": self.citations,
            "confidence": round(self.confidence, 3),
            "grounded": self.grounded,
            "rewritten_query": self.rewritten_query,
            "sources_used": self.sources_used,
            "engine": self.engine,
            "note": self.note,
        }
