"""RepoMind: chat with any public GitHub repo or your own documents.

Ingest a public GitHub repository (by URL) and/or upload documents
(PDF, Word, PowerPoint, Excel, CSV, text, code...), then ask questions.
Answers are grounded in retrieved chunks with citations, and the chat
remembers the last several turns so follow-ups feel natural.
"""

from .service import RepoMind

__version__ = "0.1.0"
__all__ = ["RepoMind", "__version__"]
