"""RepoMind service: ingestion + memory-aware grounded chat."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import answer as answer_mod
from .chunking import chunk_sections
from .config import Config
from .documents import DocumentError, parse_document
from .embeddings import make_embedder
from .github_ingest import (
    Fetcher,
    GitHubError,
    RepoDownload,
    download_repo,
    load_local_repo,
    parse_github_url,
)
from . import llm as llm_mod
from .memory import SessionMemory, rewrite_query
from .models import ChatResult, ChatTurn, Section, Source
from .store import ChunkStore


class RepoMind:
    def __init__(self, config: Optional[Config] = None) -> None:
        self.config = config or Config.from_env()
        embedder = make_embedder(self.config.embedding_backend,
                                 self.config.embedding_model)
        self.store = ChunkStore(
            embedder,
            qdrant_url=self.config.qdrant_url,
            qdrant_path=self.config.qdrant_path,
        )
        self.memory = SessionMemory(self.config.memory_turns)
        # Active LLM choice; any API key lives only in this in-memory
        # object (see llm.py security model).
        self.llm = llm_mod.settings_from_env(
            provider_id=self.config.llm_provider,
            model=self.config.llm_model,
            base_url=self.config.llm_base_url,
            legacy_openai_key=self.config.openai_api_key,
            legacy_openai_model=self.config.openai_model,
        )

    # -- LLM settings ------------------------------------------------------
    def llm_providers(self) -> list[dict]:
        return [p.to_dict() for p in llm_mod.PROVIDERS]

    def llm_settings(self) -> dict:
        return self.llm.to_dict()

    def set_llm(self, provider: str, model: str = "",
                api_key: Optional[str] = None,
                base_url: str = "") -> dict:
        """Set the default LLM. Key kept in memory only, never returned."""
        self.llm = llm_mod.build_settings(
            provider, model=model, api_key=api_key, base_url=base_url,
            current=self.llm)
        return self.llm.to_dict()

    def clear_llm(self) -> dict:
        """Remove any held key and revert to extractive answers."""
        self.llm = llm_mod.LLMSettings()
        return self.llm.to_dict()

    def test_llm(self, provider: str = "", model: str = "",
                 api_key: Optional[str] = None,
                 base_url: str = "") -> str:
        """Ping the given (or current) settings without saving them."""
        if provider:
            settings = llm_mod.build_settings(
                provider, model=model, api_key=api_key, base_url=base_url,
                current=self.llm)
        else:
            settings = self.llm
        return llm_mod.test_connection(settings)

    # -- Ingestion ---------------------------------------------------------
    def _index_download(self, download: RepoDownload, origin: str) -> Source:
        source = Source(name=download.ref.slug, kind="github", origin=origin)
        chunks = []
        for repo_file in download.files:
            chunks.extend(
                chunk_sections(
                    [Section(text=repo_file.text)],
                    source_id=source.source_id,
                    source_name=source.name,
                    path=repo_file.path,
                    chunk_chars=self.config.chunk_chars,
                    overlap=self.config.chunk_overlap,
                    line_numbers=True,
                )
            )
            if len(chunks) >= self.config.max_chunks_per_source:
                chunks = chunks[: self.config.max_chunks_per_source]
                download.notes.append(
                    f"Chunk cap reached ({self.config.max_chunks_per_source})."
                )
                break
        source.file_count = len(download.files)
        source.chunk_count = len(chunks)
        source.notes = download.notes
        self.store.add_source(source, chunks)
        return source

    def ingest_github(
        self,
        url: str,
        *,
        token: str = "",
        fetcher: Optional[Fetcher] = None,
    ) -> Source:
        """Ingest a public repo, or a private one with a per-request token.

        The token is used only for this download and is never stored,
        logged, or returned. Falls back to GITHUB_TOKEN from the
        environment for self-hosting.
        """
        ref = parse_github_url(url)
        effective_token = token or self.config.github_token
        download = download_repo(
            ref,
            token=effective_token,
            fetcher=fetcher,
            max_file_bytes=self.config.max_file_bytes,
            max_files=self.config.max_files_per_source,
        )
        return self._index_download(download, origin=ref.url)

    def ingest_local(self, path: str | Path) -> Source:
        download = load_local_repo(
            path,
            max_file_bytes=self.config.max_file_bytes,
            max_files=self.config.max_files_per_source,
        )
        return self._index_download(download, origin=str(path))

    def ingest_document(self, filename: str, data: bytes) -> Source:
        if len(data) > self.config.max_upload_bytes:
            raise DocumentError(
                f"File too large ({len(data) / 1e6:.1f} MB); "
                f"limit is {self.config.max_upload_bytes / 1e6:.0f} MB."
            )
        sections = parse_document(filename, data)
        source = Source(name=filename, kind="document", origin=filename)
        chunks = chunk_sections(
            sections,
            source_id=source.source_id,
            source_name=source.name,
            path=filename,
            chunk_chars=self.config.chunk_chars,
            overlap=self.config.chunk_overlap,
        )[: self.config.max_chunks_per_source]
        if not chunks:
            raise DocumentError(f"No readable text found in {filename}.")
        source.file_count = 1
        source.chunk_count = len(chunks)
        self.store.add_source(source, chunks)
        return source

    # -- Sources -----------------------------------------------------------
    def list_sources(self) -> list[dict]:
        return [s.to_dict() for s in self.store.sources.values()]

    def remove_source(self, source_id: str) -> bool:
        return self.store.remove_source(source_id)

    def clear_sources(self) -> None:
        self.store.clear()

    # -- Chat --------------------------------------------------------------
    def chat(self, session_id: str, message: str) -> ChatResult:
        message = (message or "").strip()
        if not message:
            raise ValueError("Message is empty.")
        history = self.memory.history(session_id)
        rewritten = rewrite_query(message, history)

        if not self.store.chunks:
            reply = (
                "I don't have anything to search yet — ingest a GitHub "
                "repo or upload a document first, then ask me anything "
                "about it."
            )
            result = ChatResult(reply, [], 0.0, False, rewritten)
            self._remember(session_id, message, result)
            return result

        results = self.store.search(rewritten, top_k=self.config.top_k)
        confidence = results[0].score if results else 0.0
        if not results or confidence < self.config.min_confidence:
            result = ChatResult(
                answer_mod.REFUSAL, [], confidence, False, rewritten
            )
            self._remember(session_id, message, result)
            return result

        text = None
        engine = "extractive"
        note = ""
        if self.llm.active:
            try:
                text = llm_mod.compose_answer(
                    self.llm, message=message, history=history,
                    results=results)
                engine = self.llm.engine_label
            except llm_mod.LLMError as exc:
                note = (f"⚠️ {exc} Answered extractively instead — check "
                        "LLM Settings.")
        if not text:
            text = answer_mod.compose_extractive(rewritten, results)

        citations = []
        for r in results[:4]:
            if r.chunk.citation not in citations:
                citations.append(r.chunk.citation)
        result = ChatResult(
            answer=text,
            citations=citations,
            confidence=min(1.0, confidence),
            grounded=True,
            rewritten_query=rewritten,
            sources_used=sorted({r.chunk.source_name for r in results[:4]}),
            engine=engine,
            note=note,
        )
        self._remember(session_id, message, result)
        return result

    def _remember(self, session_id: str, message: str, result: ChatResult) -> None:
        self.memory.add(session_id, ChatTurn(role="user", content=message))
        self.memory.add(
            session_id,
            ChatTurn(role="assistant", content=result.answer,
                      citations=result.citations),
        )

    def history(self, session_id: str) -> list[dict]:
        return [
            {"role": t.role, "content": t.content, "citations": t.citations}
            for t in self.memory.history(session_id)
        ]

    def health(self) -> dict:
        return {
            "status": "ok",
            "sources": len(self.store.sources),
            "chunks": len(self.store.chunks),
            "embedding_backend": self.store.embedder.name,
            "vector_backend": self.store.backend,
            "llm_answers": self.llm.active,
            "llm_engine": self.llm.engine_label,
        }
