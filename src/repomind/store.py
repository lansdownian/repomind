"""Hybrid retrieval store: TF-IDF lexical + embedding cosine, fused.

Pure-Python TF-IDF is always available. Embeddings are kept in memory by
default; when Qdrant is configured (REPOMIND_QDRANT_URL / REPOMIND_QDRANT=1)
vectors are mirrored into Qdrant and semantic search runs there, with an
automatic fallback to in-memory search if Qdrant is unreachable.
"""

from __future__ import annotations

import math
import uuid
from collections import Counter, defaultdict

from .embeddings import tokenize
from .models import Chunk, RetrievedChunk, Source


class ChunkStore:
    def __init__(self, embedder, qdrant_url: str = "", qdrant_path: str = "") -> None:
        self.embedder = embedder
        self.sources: dict[str, Source] = {}
        self.chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._qdrant = None
        self._collection = "repomind_chunks"
        if qdrant_url or qdrant_path:
            self._init_qdrant(qdrant_url, qdrant_path)

    # -- Qdrant (optional) -------------------------------------------------
    def _init_qdrant(self, url: str, path: str) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            client = QdrantClient(url=url) if url else QdrantClient(path=path)
            if not client.collection_exists(self._collection):
                client.create_collection(
                    self._collection,
                    vectors_config=VectorParams(
                        size=self.embedder.dim, distance=Distance.COSINE
                    ),
                )
            self._qdrant = client
        except Exception:
            self._qdrant = None  # fall back to in-memory vectors

    @property
    def backend(self) -> str:
        return "qdrant" if self._qdrant is not None else "in-memory"

    # -- Mutation ----------------------------------------------------------
    def add_source(self, source: Source, chunks: list[Chunk]) -> None:
        self.sources[source.source_id] = source
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        points = []
        for chunk, vec in zip(chunks, vectors):
            self.chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = vec
            # Path tokens weighted x3 so "its tests" / "the auth file"
            # match file paths strongly, not just body text.
            tf = Counter(tokenize(chunk.text))
            tf.update(tokenize(chunk.path.replace("/", " ").replace("_", " ")) * 3)
            self._tf[chunk.chunk_id] = tf
            for tok in tf:
                self._df[tok] += 1
            points.append((chunk, vec))
        if self._qdrant is not None:
            try:
                from qdrant_client.models import PointStruct

                self._qdrant.upsert(
                    self._collection,
                    points=[
                        PointStruct(
                            id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                            vector=v,
                            payload={"chunk_id": c.chunk_id, "source_id": c.source_id},
                        )
                        for c, v in points
                    ],
                )
            except Exception:
                self._qdrant = None

    def remove_source(self, source_id: str) -> bool:
        if source_id not in self.sources:
            return False
        del self.sources[source_id]
        doomed = [cid for cid, c in self.chunks.items() if c.source_id == source_id]
        for cid in doomed:
            for tok in self._tf.get(cid, {}):
                self._df[tok] -= 1
                if self._df[tok] <= 0:
                    del self._df[tok]
            self._tf.pop(cid, None)
            self._vectors.pop(cid, None)
            del self.chunks[cid]
        if self._qdrant is not None and doomed:
            try:
                from qdrant_client.models import FieldCondition, Filter, MatchValue

                self._qdrant.delete(
                    self._collection,
                    points_selector=Filter(
                        must=[FieldCondition(key="source_id",
                                             match=MatchValue(value=source_id))]
                    ),
                )
            except Exception:
                pass
        return True

    def clear(self) -> None:
        for sid in list(self.sources):
            self.remove_source(sid)

    # -- Search ------------------------------------------------------------
    def _idf(self, tok: str) -> float:
        n = max(1, len(self.chunks))
        return math.log((n + 1) / (self._df.get(tok, 0) + 1)) + 1.0

    def _lexical_scores(self, query: str) -> dict[str, float]:
        q_tf = Counter(tokenize(query))
        if not q_tf:
            return {}
        q_vec = {t: c * self._idf(t) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scores: dict[str, float] = {}
        for cid, tf in self._tf.items():
            dot = 0.0
            for tok, qv in q_vec.items():
                if tok in tf:
                    dot += qv * (1 + math.log(tf[tok])) * self._idf(tok)
            if dot <= 0:
                continue
            d_norm = math.sqrt(
                sum(((1 + math.log(c)) * self._idf(t)) ** 2 for t, c in tf.items())
            ) or 1.0
            scores[cid] = dot / (q_norm * d_norm)
        return scores

    def _semantic_scores(self, query: str, limit: int) -> dict[str, float]:
        q_vec = self.embedder.embed([query])[0]
        if self._qdrant is not None:
            try:
                hits = self._qdrant.query_points(
                    self._collection, query=q_vec, limit=limit
                ).points
                return {
                    h.payload["chunk_id"]: float(h.score)
                    for h in hits
                    if h.payload and h.payload.get("chunk_id") in self.chunks
                }
            except Exception:
                self._qdrant = None  # fall through to in-memory
        scores = {}
        for cid, vec in self._vectors.items():
            scores[cid] = sum(a * b for a, b in zip(q_vec, vec))
        return scores

    def search(self, query: str, top_k: int = 6) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        lexical = self._lexical_scores(query)
        semantic = self._semantic_scores(query, limit=max(top_k * 4, 20))
        # Reciprocal-rank fusion: robust without score calibration.
        fused: dict[str, float] = defaultdict(float)
        for rank, cid in enumerate(
            sorted(lexical, key=lexical.get, reverse=True)[: top_k * 4]
        ):
            fused[cid] += 1.0 / (60 + rank)
        for rank, cid in enumerate(
            sorted(semantic, key=semantic.get, reverse=True)[: top_k * 4]
        ):
            fused[cid] += 1.0 / (60 + rank)
        results = []
        for cid in sorted(fused, key=fused.get, reverse=True)[:top_k]:
            # Confidence blends calibrated lexical overlap + semantic score.
            confidence = 0.65 * lexical.get(cid, 0.0) + 0.35 * max(
                0.0, semantic.get(cid, 0.0)
            )
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[cid],
                    score=confidence,
                    lexical_score=lexical.get(cid, 0.0),
                    semantic_score=semantic.get(cid, 0.0),
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results
