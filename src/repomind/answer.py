"""Extractive answer composition (the default, no-key engine).

Answers quote the most relevant lines from retrieved chunks with
citations — grounded by construction. When an LLM provider is configured
in LLM Settings, llm.compose_answer handles composition instead and this
module is the fallback if the provider call fails.
"""

from __future__ import annotations


from .embeddings import tokenize
from .models import RetrievedChunk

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

