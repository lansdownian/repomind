# 🧠 RepoMind

**Chat with any GitHub repo — public or private — or your own documents.**

▶️ **Live demo:** https://lansdownian-repomind.hf.space/ (free Hugging Face Space; first load may take a moment while it wakes)

Paste a GitHub repo URL (or upload PDFs, Word docs, slides, spreadsheets…)
and ask questions in plain language. Answers are grounded in the ingested
sources with citations like `[source: src/billing.py, lines 1-40]` or
`[source: policy.pdf, page 3]`, and the chat **remembers the last several
messages**, so follow-ups like *“explain that file more”* or *“what about
its tests?”* work naturally. When the sources don't contain the answer,
RepoMind says so instead of hallucinating.

No API key required: by default answers are extractive and cited. Set
`OPENAI_API_KEY` for more natural LLM-composed answers over the same
retrieved context.

## Features

- **GitHub ingestion** — any public repo by URL or `owner/repo` shorthand;
  **private repos** via a user-provided token (see security model below).
  Binaries, vendored dirs (`node_modules`, `dist`, …), lockfiles, minified
  and oversized files are filtered out automatically.
- **Document ingestion** — PDF, Word (`.docx`), PowerPoint (`.pptx`),
  Excel (`.xlsx`), CSV/TSV, HTML, JSON, Markdown/text, and source-code
  files, with page/slide/sheet citations where available.
- **Hybrid retrieval** — TF-IDF lexical search always on; semantic
  embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`) + optional Qdrant
  vector store, fused with reciprocal-rank fusion. Graceful offline
  fallback (deterministic hashing embeddings) so it runs anywhere, free.
- **Conversation memory** — per-session history (last ~8 turns) with
  follow-up query rewriting that pulls in keywords and cited file paths
  from recent turns.
- **Grounded answers** — citations on every answer, confidence scoring,
  and a polite refusal when retrieval is too weak.
- **Three interfaces** — FastAPI + single-page web chat UI, a CLI demo,
  and a Gradio `app.py` ready for a free Hugging Face Spaces demo.

## Quickstart

```bash
git clone https://github.com/<you>/repomind.git
cd repomind
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Web UI + API on http://localhost:8000
PYTHONPATH=src uvicorn repomind.api:app --port 8000
```

Then open <http://localhost:8000>, paste a repo URL (try your own!), or
drop in some documents, and start asking.

CLI instead:

```bash
PYTHONPATH=src python -m repomind.cli --repo https://github.com/owner/repo
PYTHONPATH=src python -m repomind.cli --file notes.pdf --file spec.docx
PYTHONPATH=src python -m repomind.cli --local ./some-project
```

## Private GitHub repos

Private repos work by providing a GitHub token:

1. Create a **fine-grained personal access token**
   (github.com → Settings → Developer settings → Fine-grained tokens),
   scoped to **only the repository** you want to ingest, with
   **read-only “Contents”** permission. Nothing else is needed.
2. Paste it into the token field next to the repo URL in the UI
   (or pass `token` in the API request, or set `GITHUB_TOKEN` when
   self-hosting).

**Security model:** the token is used only as an `Authorization` header
for that single repo download, held in memory for the duration of the
request. It is **never stored** in the index, sessions, logs, or files,
and never echoed back in responses or error messages. The UI clears the
field after a successful ingest. Still, treat any token you paste into a
hosted demo as exposed to that host — prefer running RepoMind locally for
private repos, and use a narrowly-scoped, short-lived token.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status, source/chunk counts, active backends |
| `POST /ingest/github` | `{url, token?}` — ingest a public/private repo |
| `POST /ingest/upload` | Multipart `files` — ingest documents |
| `GET /sources` | List ingested sources |
| `DELETE /sources/{id}` | Remove one source (`all` clears everything) |
| `POST /chat` | `{session_id, message}` → answer, citations, confidence |
| `GET /chat/{session_id}/history` | Conversation history for a session |

```bash
curl -X POST localhost:8000/ingest/github \
  -H 'Content-Type: application/json' \
  -d '{"url": "https://github.com/owner/repo"}'

curl -X POST localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id": "me", "message": "How does authentication work?"}'
```

## Configuration (environment variables)

| Variable | Effect |
|---|---|
| `REPOMIND_EMBEDDINGS=fastembed` | Semantic embeddings (default: offline hashing) |
| `REPOMIND_QDRANT=1` / `REPOMIND_QDRANT_URL=…` | Mirror vectors into Qdrant |
| `OPENAI_API_KEY` | Natural LLM answers (default: extractive, no key) |
| `REPOMIND_OPENAI_MODEL` | Model for LLM answers (default `gpt-4o-mini`) |
| `GITHUB_TOKEN` | Default token for private-repo ingestion (self-hosting) |
| `PORT` | API port (default 8000) |

## Architecture

```
GitHub URL ──► zipball download ──► filter ──► chunk (line-aware) ─┐
Documents ───► parsers (page/slide/sheet sections) ──► chunk ──────┤
                                                                    ▼
                                          hybrid store: TF-IDF + embeddings
                                          (in-memory, optional Qdrant)
                                                                    ▲
Chat ──► session memory ──► follow-up rewrite ──► hybrid retrieval ─┘
        ──► grounded answer + citations (extractive or LLM)
```

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the full code walkthrough.

## Tests

```bash
pip install pytest httpx
python -m pytest -q
```

The suite runs fully offline: GitHub downloads are mocked (including
private-repo token handling — header sent, token never persisted/echoed,
friendly 401/403/404 errors), and PDF/DOCX/PPTX/XLSX fixtures are
generated in-test.

## Limitations

- The index is in-memory per process (Qdrant mirroring is optional);
  restarting clears ingested sources and chat history.
- Ingestion caps (400 files / 4000 chunks per source, 500 KB per file)
  keep free-tier demos responsive; very large monorepos are sampled,
  docs-first.
- Scanned-image PDFs have no extractable text (no OCR).
- Extractive answers quote sources; for fluent synthesis, set
  `OPENAI_API_KEY`.

## License

MIT — see [LICENSE](LICENSE).
