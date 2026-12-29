"""Session chat memory and follow-up query rewriting.

The chat keeps the last N turns per session. Short or pronoun-heavy
follow-ups ("explain that file more", "what about its tests?") are expanded
with keywords and cited paths from recent turns so retrieval still finds
the right chunks — that is what makes the conversation feel natural.
"""

from __future__ import annotations

import re
from collections import Counter, deque

from .embeddings import tokenize
from .models import ChatTurn

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "that",
    "this", "what", "how", "why", "when", "where", "which", "does", "do",
    "can", "you", "me", "i", "for", "on", "with", "about", "more", "its",
    "explain", "tell", "show", "give", "please", "there", "are", "was",
}
_FOLLOWUP_HINTS = re.compile(
    r"\b(it|that|this|those|these|they|them|its|there|more|"
    r"what about|how about)\b",
    re.IGNORECASE,
)


class SessionMemory:
    def __init__(self, max_turn_pairs: int = 8) -> None:
        self.max_turns = max_turn_pairs * 2
        self._sessions: dict[str, deque[ChatTurn]] = {}

    def history(self, session_id: str) -> list[ChatTurn]:
        return list(self._sessions.get(session_id, ()))

    def add(self, session_id: str, turn: ChatTurn) -> None:
        dq = self._sessions.setdefault(session_id, deque(maxlen=self.max_turns))
        dq.append(turn)

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


def _keywords(text: str, limit: int = 8) -> list[str]:
    counts = Counter(t for t in tokenize(text) if t not in _STOPWORDS and len(t) > 2)
    return [t for t, _ in counts.most_common(limit)]


def rewrite_query(message: str, history: list[ChatTurn]) -> str:
    """Expand a follow-up with context from recent turns.

    A message is treated as a follow-up when it is short or leans on
    pronouns/references. Standalone questions pass through unchanged.
    """
    msg = message.strip()
    if not history:
        return msg
    words = tokenize(msg)
    is_followup = len(words) <= 3 or bool(_FOLLOWUP_HINTS.search(msg))
    if not is_followup:
        return msg

    context_bits: list[str] = []
    for turn in reversed(history[-4:]):
        if turn.role == "user":
            context_bits.extend(_keywords(turn.content, 6))
    # Only pull in cited file paths when the follow-up points at a file
    # ("explain that file more"); otherwise paths drown out the topic.
    if re.search(r"\b(file|that|this|it)\b", msg, re.IGNORECASE) and not re.search(
        r"\b(tests?|docs?|readme)\b", msg, re.IGNORECASE
    ):
        for turn in reversed(history[-4:]):
            for citation in turn.citations[:2]:
                m = re.search(r"\[source:\s*([^,\]]+)", citation)
                if m:
                    context_bits.append(m.group(1).strip())
    # De-duplicate, keep order, drop words already in the message.
    seen = set(words)
    extra = []
    for bit in context_bits:
        if bit.lower() not in seen:
            seen.add(bit.lower())
            extra.append(bit)
    if not extra:
        return msg
    return msg + " " + " ".join(extra[:10])
