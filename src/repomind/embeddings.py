"""Embedders: deterministic hashing (offline default) and FastEmbed (semantic)."""

from __future__ import annotations

import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "that",
    "this", "what", "how", "why", "when", "where", "which", "does", "do",
    "can", "you", "me", "i", "for", "on", "with", "about", "are", "was",
    "be", "as", "at", "by", "from", "its", "there", "their", "they",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class HashingEmbedder:
    """Bag-of-words hashing vectors. Deterministic, no downloads, test-friendly.

    Not truly semantic, but combined with TF-IDF it gives a solid offline
    baseline; swap in FastEmbed for real semantic search.
    """

    name = "hashing"
    dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in tokenize(text):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FastEmbedEmbedder:
    """Semantic embeddings via FastEmbed (BAAI/bge-small-en-v1.5 by default)."""

    name = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # lazy: heavy optional dependency

        self._model = TextEmbedding(model_name=model)
        self.dim = 384

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts)]


def make_embedder(backend: str, model: str = "BAAI/bge-small-en-v1.5"):
    if backend == "fastembed":
        try:
            return FastEmbedEmbedder(model)
        except Exception:
            # Graceful fallback: never let a missing model break the app.
            return HashingEmbedder()
    return HashingEmbedder()
