"""Offline smoke demo: ingest a tiny in-memory repo + doc, chat with memory.

Run:  PYTHONPATH=src python scripts/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repomind.service import RepoMind  # noqa: E402


def main() -> None:
    mind = RepoMind()
    mind.ingest_document(
        "handbook.md",
        b"# Handbook\n\nRefunds are issued within 5 business days after "
        b"approval. The refund window is 30 days from delivery.\n",
    )
    for question in [
        "How long do refunds take?",
        "And what about the window for it?",
        "Do you offer gift wrapping in Paris?",
    ]:
        result = mind.chat("demo", question)
        print(f"\nQ: {question}\nA: {result.answer}\n"
              f"   citations={result.citations} confidence={result.confidence:.2f}")


if __name__ == "__main__":
    main()
