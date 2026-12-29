"""Answer composition: extractive + cited by default, optional OpenAI.

With no API key, answers quote the most relevant lines from retrieved
chunks with citations — grounded by construction. If OPENAI_API_KEY is
set, the same retrieved context + chat history is sent to the model for a
more natural conversational answer, still instructed to cite sources and
to admit when the sources don't contain the answer.
"""

from __future__ import annotations

import re

from .embeddings import tokenize
from .models import ChatTurn, RetrievedChunk

REFUSAL = (
    "I couldn't find that in the ingested sources. Try rephrasing, or "
    "ingest another repo/document that covers it — I only answer from "
    "what you've given me, so I don't make things up."
)


def _relevant_lines(chunk_text: str, query: str, max_lines: int = 4) -> list[str]:
    q_tokens = set(tokenize(query))
    lines = [ln.strip() for ln in chunk_text.split("\n") if ln.strip()]
    scored = []
    for i, line in enumerate(lines):
        overlap = len(q_tokens & set(tokenize(line)))
        scored.append((overlap, -i, line))
    scored.sort(reverse=True)
    picked = [ln for score, _, ln in scored[:max_lines] if score > 0]
    if not picked:
        picked = lines[:3]
    # Restore original order for readability.
    order = {ln: i for i, ln in enumerate(lines)}
    return sorted(picked, key=lambda ln: order.get(ln, 0))


def compose_extractive(query: str, results: list[RetrievedChunk]) -> str:
    parts = ["Here's what I found in your sources:"]
    seen_paths: set[str] = set()
    for r in results[:4]:
        lines = _relevant_lines(r.chunk.text, query)
        excerpt = " ".join(lines)
        if len(excerpt) > 420:
            excerpt = excerpt[:420].rsplit(" ", 1)[0] + "…"
        header = r.chunk.path
        if header in seen_paths:
            header = f"{r.chunk.path} ({r.chunk.locator})" if r.chunk.locator else header
        seen_paths.add(r.chunk.path)
        parts.append(f"\n**{header}** {r.chunk.citation}\n{excerpt}")
    parts.append(
        "\nWant me to go deeper on any of these? Just ask — I remember "
        "the last few messages, so follow-ups like “explain that file "
        "more” work."
    )
    return "\n".join(parts)


def compose_with_openai(
    *,
    api_key: str,
    model: str,
    message: str,
    history: list[ChatTurn],
    results: list[RetrievedChunk],
) -> str | None:
    """Return an LLM answer, or None to fall back to extractive."""
    try:
        import httpx
    except ImportError:
        return None
    context = "\n\n".join(
        f"{r.chunk.citation}\n{r.chunk.text[:1500]}" for r in results[:5]
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are RepoMind, a friendly assistant answering questions "
                "about the user's ingested GitHub repos and documents. "
                "Answer ONLY from the provided context, in a natural "
                "conversational tone. Cite sources inline like "
                "[source: path]. If the context doesn't contain the "
                "answer, say so plainly instead of guessing."
            ),
        }
    ]
    for turn in history[-8:]:
        messages.append({"role": turn.role, "content": turn.content[:2000]})
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {message}"}
    )
    try:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages, "temperature": 0.2},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
