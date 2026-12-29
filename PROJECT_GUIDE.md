# RepoMind — Project Guide

How RepoMind is put together, how a request moves through the code,
and how to run it on your own laptop. For the short version see
[README.md](README.md); for the underlying concepts (RAG, TF-IDF,
embeddings, fusion, memory) see [STUDY_GUIDE.md](STUDY_GUIDE.md).

## What it does

RepoMind is a RAG (retrieval-augmented generation) chat app over two kinds
of sources:

1. **GitHub repositories** — paste any public repo URL and it downloads,
   filters, chunks, and indexes the code and docs. **Private repos** work
   too, by supplying a GitHub token (security model below).
2. **Uploaded documents** — PDF, Word (`.docx`), PowerPoint (`.pptx`),
   Excel (`.xlsx`), CSV/TSV, HTML, JSON, Markdown/text, and code files.

You then chat with those sources. Answers cite exactly where they came
from (`[source: src/auth.py, lines 12-48]`, `[source: policy.pdf, page 3]`),
the chat remembers the last ~8 turns per session so follow-ups feel
natural, and when retrieval is too weak it refuses politely instead of
hallucinating. No API key is needed; optional **LLM Settings** (OpenAI,
Anthropic Claude, Sarvam AI, Google Gemini, Groq, OpenRouter, local
Ollama, or a custom OpenAI-compatible endpoint) upgrade answer fluency
while keeping the same citations.

## Run it locally

```bash
cd repomind
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Option A: web UI + API
PYTHONPATH=src uvicorn repomind.api:app --port 8000
# open http://localhost:8000

# Option B: CLI chat
PYTHONPATH=src python -m repomind.cli --repo https://github.com/owner/repo
PYTHONPATH=src python -m repomind.cli --repo owner/private-repo --token  # prompts, hidden input
PYTHONPATH=src python -m repomind.cli --file report.pdf --file notes.docx
PYTHONPATH=src python -m repomind.cli --local ./some-project
ANTHROPIC_API_KEY=... PYTHONPATH=src python -m repomind.cli \
    --llm-provider anthropic --repo owner/repo   # key from env, never an arg

# Option C: offline smoke demo (no network, no key)
PYTHONPATH=src python scripts/demo.py

# Tests
pip install pytest httpx
python -m pytest -q
```

Optional upgrades via environment variables: `REPOMIND_EMBEDDINGS=fastembed`
(semantic embeddings, downloads the BGE model once), `REPOMIND_QDRANT=1`
or `REPOMIND_QDRANT_URL=...` (Qdrant vector store),
`REPOMIND_LLM_PROVIDER` / `REPOMIND_LLM_MODEL` / `REPOMIND_LLM_BASE_URL`
plus the provider's key var (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`SARVAM_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`)
for LLM-composed answers — or just use the LLM Settings panel in the UI —
and `GITHUB_TOKEN` (default token for private repos when self-hosting).

Docker: `docker build -t repomind . && docker run -p 8000:8000 repomind`.

Hugging Face Spaces (free Gradio demo): create a Gradio Space, push this
repo with `app.py` at the root and `requirements-gradio.txt` renamed to
`requirements.txt` in the Space (or copy its contents). `app.py` guards
the `spaces` import so it also runs locally with `python app.py`
(needs `pip install gradio`).

## Private repos & the token security model

- The UI has an optional password field next to the repo URL; the API
  accepts an optional `token` on `POST /ingest/github`; the CLI prompts
  with hidden input (`--token`); self-hosters can set `GITHUB_TOKEN`.
- Recommended token: **fine-grained PAT scoped to the single repo with
  read-only Contents permission**. That is all RepoMind needs.
- The token travels in exactly one place: the `Authorization: Bearer …`
  header of the codeload zipball download for that request. It is held
  in memory only for that request and is **never** written to the index,
  sessions, logs, or disk, and never included in responses or error
  messages. The web UI clears the field after a successful ingest.
- Errors are explicit: 401/403 → “token invalid or missing access”;
  404 with a token → “repo not found or token can't see it”; 404 without
  → suggests adding a token if the repo is private.
- Caveat: any token pasted into a hosted instance is visible to that
  host's process. For sensitive private repos, run RepoMind locally and
  use a short-lived, narrowly-scoped token.

## Code map

```
src/repomind/
  config.py         Env-driven configuration (caps, backends, keys)
  models.py         Section, Chunk, Source, ChatTurn, ChatResult dataclasses
  chunking.py       Line-aware chunking with overlap + line-range locators
  documents.py      PDF/DOCX/PPTX/XLSX/CSV/HTML/JSON/text parsers (lazy imports)
  github_ingest.py  URL parsing, zipball download (public/private), filtering
  embeddings.py     Hashing embedder (offline) + FastEmbed (semantic)
  store.py          Hybrid TF-IDF + embedding store, optional Qdrant mirror
  memory.py         Per-session history + follow-up query rewriting
  answer.py         Extractive cited answers (default engine + fallback)
  llm.py            LLM providers/settings: catalogue, key handling, calls
  service.py        RepoMind orchestrator: ingest + memory-aware chat
  api.py            FastAPI endpoints + serves the web UI
  cli.py            Terminal demo
  static/index.html Single-page chat UI (ingest, LLM settings, sources, chat)
app.py              Gradio app for Hugging Face Spaces
scripts/demo.py     Offline smoke demo
tests/              Offline pytest suite (mocked GitHub, generated fixtures)
```

## How a request flows

### Ingesting a GitHub repo

1. `api.ingest_github` → `RepoMind.ingest_github(url, token=…)`.
2. `github_ingest.parse_github_url` accepts full URLs, `git@github.com:…`,
   `owner/repo`, and `owner/repo@ref` / `/tree/<ref>`.
3. `download_repo` fetches `https://codeload.github.com/{owner}/{repo}/zip/{ref}`
   (no auth for public repos; `Authorization` header only when a token is
   supplied). The fetcher is injectable, which is how tests mock GitHub.
4. `filter_repo_files` drops binaries, vendored/build directories
   (`node_modules`, `.git`, `dist`, …), lockfiles, minified files, and
   files over 500 KB; caps at 400 files, docs-first. Skips are reported
   in the source notes so the UI can explain what happened.
5. Each file is chunked (`chunking.chunk_sections`, ~1200 chars, 200
   overlap, split on line boundaries) with `lines a-b` locators.
6. `store.add_source` embeds chunks and builds the TF-IDF index
   (and mirrors vectors to Qdrant when configured).

### Ingesting a document

`documents.parse_document` dispatches on extension and returns
`Section`s with locators (PDF page, PPTX slide, XLSX sheet). Heavy parsers
(pypdf, python-docx, python-pptx, openpyxl) are imported lazily; a missing
parser produces a clear “pip install X” error for that file only. Sections
are chunked and indexed exactly like repo files.

### Chatting

1. `RepoMind.chat(session_id, message)` loads the session history
   (last ~8 user/assistant pairs, `memory.SessionMemory`).
2. `memory.rewrite_query` detects follow-ups (short or pronoun-heavy:
   “what about its tests?”, “explain that file more”) and expands them
   with keywords from recent user turns plus previously cited file paths,
   so retrieval still lands on the right chunks. Standalone questions
   pass through unchanged.
3. `store.search` runs TF-IDF lexical search and embedding cosine search
   (in-memory, or Qdrant when configured) and fuses rankings with
   reciprocal-rank fusion. Confidence blends lexical overlap and semantic
   score.
4. If confidence is below the threshold, RepoMind refuses (“I couldn't
   find that in the ingested sources…”) rather than guessing.
5. Otherwise, if an LLM provider is configured, `llm.compose_answer`
   sends the retrieved context + recent history to that provider with
   instructions to answer naturally, cite `[source: …]`, and admit when
   the sources lack the answer; the reply is labelled with its engine
   (e.g. *via Sarvam AI sarvam-105b*). With no provider — or on any LLM
   error/timeout/invalid key — `answer.compose_extractive` quotes the
   most relevant lines per chunk with citations, and a brief note
   explains the fallback. Chat never fails because the LLM did.
6. The turn (with citations) is appended to session memory.

### LLM Settings & the key security model

`llm.py` holds a curated provider catalogue (`PROVIDERS`): None/extractive
(default), OpenAI (`gpt-5-mini`…), Anthropic Claude
(`claude-sonnet-5-5`…), Sarvam AI (`sarvam-105b`…), Google Gemini, Groq,
OpenRouter, Ollama (local, no key), and Custom OpenAI-compatible (base
URL + model + optional key). Every provider allows a custom model id.
Most are called as OpenAI-compatible chat completions over httpx (no
provider SDKs); Anthropic uses its Messages API (`x-api-key` +
`anthropic-version` headers, `system` + `messages`, text content blocks)
and Sarvam uses `https://api.sarvam.ai/v2/chat/completions` with the
`api-subscription-key` header.

Settings live in one in-memory `LLMSettings` object on the service:
`GET /llm/providers`, `GET/POST/DELETE /llm/settings`, `POST /llm/test`
(tiny ping; can test unsaved settings). The API key exists **only** in
that object — never on disk, in the index, in logs, or in any response
(only `key_set` + a masked `••••last4` hint); error messages are built
without provider response bodies so a key can't leak through them, and
the UI password fields clear after saving. Changing only the model keeps
the held key; switching providers never carries a key across; **Clear**
wipes it and reverts to extractive. Env vars (`REPOMIND_LLM_*` + the
provider key var; a bare `OPENAI_API_KEY` keeps the legacy behaviour)
set the startup default for self-hosting. Keys go only to the chosen
provider — on the public demo Space, prefer a local run for key use.

## Retrieval details

- **TF-IDF** is pure Python (no scikit-learn): sublinear term frequency,
  smoothed IDF, cosine similarity, stopword-filtered tokens. File paths
  are indexed alongside content, so “the billing tests” matches paths too.
- **Embeddings**: default is a deterministic hashing embedder — offline,
  instant, and what tests use. `REPOMIND_EMBEDDINGS=fastembed` switches to
  `BAAI/bge-small-en-v1.5` (384-dim, local, no API key) for true semantic
  search; if FastEmbed or the model is unavailable it falls back silently.
- **Qdrant** is optional: with `REPOMIND_QDRANT_URL` (server) or
  `REPOMIND_QDRANT=1` (embedded at `data/qdrant`), vectors are mirrored
  into a `repomind_chunks` collection and semantic search runs there,
  with automatic in-memory fallback if Qdrant is unreachable. Chunk text
  and TF-IDF stay in process memory either way.

## Tests

`python -m pytest -q` — fully offline:

- `test_chunking_documents.py` — chunk overlap/locators; PDF, DOCX, PPTX,
  XLSX fixtures generated in-test; CSV/HTML/JSON/text; unsupported types.
- `test_github.py` — URL parsing forms; filtering; mocked public download
  (no auth header); mocked private download (Bearer header sent); token
  never present in source records, listings, health, answers, or history;
  friendly 401/403/404 errors without the token.
- `test_chat.py` — grounded answers with citations; follow-up memory
  (“what about its tests?” retrieves the test file); session isolation;
  weak-retrieval refusal; document chat; bounded memory window.
- `test_api.py` — health/UI (incl. password token field), upload → chat →
  follow-up → delete flow, unsupported upload, private-repo ingest via
  API with the token absent from every response.
- `test_llm.py` — provider catalogue; settings set/get/clear with the key
  absent from every response/repr; mocked request shapes per provider
  (OpenAI-compatible Bearer, Anthropic Messages, Sarvam
  `api-subscription-key`, Ollama/custom endpoints); test-connection
  success/failure; extractive fallback on LLM error; env-var defaults;
  LLM API flow + settings panel in the UI.

## Limitations & next steps

- In-memory index and sessions: restarting clears sources and history.
  Persisting chunks/sessions (e.g. SQLite) is the natural next step.
- Caps (400 files / 4000 chunks / 500 KB per file / 25 MB per upload)
  keep free-tier demos responsive; huge monorepos are sampled docs-first.
- No OCR for scanned PDFs; no incremental re-ingest (remove + re-add).
- Possible upgrades: cross-encoder reranking, streaming answers,
  per-source chat scoping, GitHub App auth for org-wide private access.
