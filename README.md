# RepoMind

**Chat with any GitHub repo — public or private — or your own documents.**

**Live demo:** https://lansdownian-repomind.hf.space/ (free Hugging Face Space; first load may take a moment while it wakes)

Studying the project? [STUDY_GUIDE.md](STUDY_GUIDE.md) explains every
concept used here and how the pieces fit together.

Paste a GitHub repo URL (or upload PDFs, Word docs, slides, spreadsheets…)
and ask questions in plain language. Answers are grounded in the ingested
sources with citations like `[source: src/billing.py, lines 1-40]` or
`[source: policy.pdf, page 3]`, and the chat **remembers the last several
messages**, so follow-ups like *“explain that file more”* or *“what about
its tests?”* work naturally. When the sources don't contain the answer,
RepoMind says so instead of hallucinating.

No API key required: by default answers are extractive and cited. For
more natural, conversational answers, open **LLM Settings** in the UI and
pick a provider — OpenAI, Anthropic Claude, Sarvam AI, Google Gemini,
Groq, OpenRouter, local Ollama, or any OpenAI-compatible endpoint — paste
your API key, and set it as the default. The LLM composes answers over
the same retrieved context, still citing sources.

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
- **LLM Settings** — choose from 8 providers (OpenAI, Claude, Sarvam,
  Gemini, Groq, OpenRouter, Ollama, custom OpenAI-compatible) or stay
  extractive; curated model lists plus custom model ids, test-connection
  button, and automatic fallback to extractive answers if the provider
  errors. Keys are held in server memory only (see below).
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

## LLM Settings

In the web UI (sidebar) or Gradio app (LLM Settings), pick a provider
and model, paste your API key, **Test connection**, then **Set as
default**. Answers then show which engine replied (e.g. *via Anthropic
Claude claude-sonnet-5-5*); if the provider errors or times out, RepoMind
falls back to an extractive answer with a brief note instead of failing.
**Clear key** removes the key and reverts to extractive mode.

| Provider | Models (custom ids allowed) | Key |
|---|---|---|
| None — Extractive (default) | — | none |
| OpenAI | `gpt-5-mini`, `gpt-5`, `gpt-4o-mini` | `OPENAI_API_KEY` |
| Anthropic Claude | `claude-sonnet-5-5`, `claude-haiku-4-5-20251001`, `claude-opus-4-6` | `ANTHROPIC_API_KEY` |
| Sarvam AI | `sarvam-105b`, `sarvam-105b-conversations` | `SARVAM_API_KEY` |
| Google Gemini | `gemini-2.5-flash`, `gemini-2.5-pro` | `GEMINI_API_KEY` |
| Groq | `llama-3.3-70b-versatile`, `llama-3.1-8b-instant` | `GROQ_API_KEY` |
| OpenRouter | `openai/gpt-5-mini`, `anthropic/claude-sonnet-5-5`, `meta-llama/llama-3.3-70b-instruct` | `OPENROUTER_API_KEY` |
| Ollama (local) | `llama3.1`, `qwen2.5`, `mistral` | none (base URL configurable) |
| Custom OpenAI-compatible | any model id | optional (base URL + key) |

**Key security model:** like the GitHub token, your API key is held
**only in server memory** for the running process — never written to
disk, the index, logs, or any response (the UI shows only a masked hint
like `••••abcd`), and the password field is cleared after saving. The key
is sent only to the provider you selected. On the public demo Space,
prefer running RepoMind locally for key use. For self-hosting, set
`REPOMIND_LLM_PROVIDER` / `REPOMIND_LLM_MODEL` plus the provider's key
env var; the CLI takes `--llm-provider` / `--llm-model` with the key
from the environment (never as a CLI argument).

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
| `GET /llm/providers` | Provider + model catalogue (no keys) |
| `GET /llm/settings` | Active provider/model; whether a key is set (masked hint only) |
| `POST /llm/settings` | `{provider, model?, api_key?, base_url?}` — set the default LLM |
| `POST /llm/test` | Tiny ping completion (body optional: tests given or saved settings) |
| `DELETE /llm/settings` | Clear the key, revert to extractive |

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
| `REPOMIND_LLM_PROVIDER` / `REPOMIND_LLM_MODEL` / `REPOMIND_LLM_BASE_URL` | Startup LLM default (e.g. `anthropic`, `claude-sonnet-5-5`) |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `SARVAM_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY` | Provider API keys (a bare `OPENAI_API_KEY` enables OpenAI answers) |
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

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the code walkthrough and
[STUDY_GUIDE.md](STUDY_GUIDE.md) for the concepts behind it — RAG,
chunking, TF-IDF, embeddings, hybrid retrieval, chat memory, and the
security model, explained in depth.

## Tests

```bash
pip install pytest httpx
python -m pytest -q
```

The suite runs fully offline: GitHub downloads are mocked (including
private-repo token handling and LLM providers — headers per provider,
secrets never persisted/echoed, extractive fallback on LLM errors), and
PDF/DOCX/PPTX/XLSX fixtures are generated in-test.

## Limitations

- The index is in-memory per process (Qdrant mirroring is optional);
  restarting clears ingested sources and chat history.
- Ingestion caps (400 files / 4000 chunks per source, 500 KB per file)
  keep free-tier demos responsive; very large monorepos are sampled,
  docs-first.
- Scanned-image PDFs have no extractable text (no OCR).
- Extractive answers quote sources; for fluent synthesis, configure a
  provider in LLM Settings.

## License

MIT — see [LICENSE](LICENSE).
