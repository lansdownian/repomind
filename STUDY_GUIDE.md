# RepoMind — Study Guide

These are my study notes for RepoMind: the concepts behind the project,
why each piece exists, and how a question travels through the system.
[PROJECT_GUIDE.md](PROJECT_GUIDE.md) is the code walkthrough and the
run-it-locally guide. This file is the slower version — read it when you
want to understand *why* the code is shaped the way it is, or when you
are preparing to explain the project to someone else.

A note on how to use it: every section names the real files and
functions involved, so you can keep the code open next to the notes.
Worked examples use small numbers on purpose. If you can recompute them
by hand, you understand the mechanism; the production code is the same
arithmetic with more terms.

## Contents

1. [The problem](#1-the-problem)
2. [Architecture at a glance](#2-architecture-at-a-glance)
3. [RAG fundamentals](#3-rag-fundamentals)
4. [Ingestion: getting text in](#4-ingestion-getting-text-in)
5. [Chunking](#5-chunking)
6. [Embeddings](#6-embeddings)
7. [TF-IDF](#7-tf-idf)
8. [Hybrid retrieval and reciprocal rank fusion](#8-hybrid-retrieval-and-reciprocal-rank-fusion)
9. [The vector store](#9-the-vector-store)
10. [Chat memory and follow-up rewriting](#10-chat-memory-and-follow-up-rewriting)
11. [Answering: extractive mode and LLM mode](#11-answering-extractive-mode-and-llm-mode)
12. [LLM provider integration](#12-llm-provider-integration)
13. [Security model](#13-security-model)
14. [The API and the interfaces](#14-the-api-and-the-interfaces)
15. [Testing strategy](#15-testing-strategy)
16. [Design decisions and tradeoffs](#16-design-decisions-and-tradeoffs)
17. [Limitations, and how I would scale this](#17-limitations-and-how-i-would-scale-this)
18. [Interview questions](#18-interview-questions)
19. [Glossary](#19-glossary)
20. [Suggested study path](#20-suggested-study-path)

---

## 1. The problem

Reading an unfamiliar codebase is slow. The README tells you what the
project claims to do; the truth is spread across a few hundred files.
The same is true of a folder of PDFs and Word documents: the answer to
"what is the refund window?" exists, but finding it means opening files
and searching by hand.

RepoMind lets you ask questions in plain language over two kinds of
source:

- a GitHub repository — public by URL, or private if you supply a
  token, and
- uploaded documents — PDF, Word, PowerPoint, Excel, CSV, HTML, JSON,
  Markdown, plain text, and source-code files.

Three requirements shaped everything else:

1. **Answers must show their work.** Every answer carries citations
   like `[source: src/billing.py, lines 12-48]` or
   `[source: policy.pdf, page 3]`. A fluent answer you cannot verify
   is worse than no answer when you are trying to learn a codebase.
2. **It must admit ignorance.** If the sources do not contain the
   answer, the correct behaviour is a refusal, not a plausible guess.
3. **It must work with no API key and no budget.** The default mode is
   fully local and extractive. An LLM is an optional upgrade the user
   configures with their own key, not a dependency.

A fourth requirement came from using it: conversation should feel like
conversation. "What about its tests?" is a reasonable follow-up, and
the system should know what "its" refers to. That is the chat-memory
piece, covered in section 10.

## 2. Architecture at a glance

There are two pipelines. Ingestion runs once per source and turns files
into an index. Chat runs per question and turns a message into a cited
answer. They meet at the chunk store.

```
INGESTION
  GitHub URL ──> download zipball ──> filter files ──┐
  Uploads ─────> parse per format ───────────────────┤
                                                      v
                              sections (page / slide / sheet / file)
                                                      v
                              chunking (line-aware, with overlap)
                                                      v
                              chunk store
                                - TF-IDF index (always)
                                - embedding vectors (in memory,
                                  optionally mirrored to Qdrant)

CHAT
  message ──> session memory ──> follow-up rewrite ──> hybrid search
                                                              |
                              confidence check <──────────────┘
                                    |
                    too weak ───────┴─────── strong enough
                        |                        |
                     refusal          extractive answer, or
                                      LLM answer over the same
                                      retrieved chunks
                                              |
                                       citations + engine label
```

The module map, in dependency order (lower modules know nothing about
the ones above them):

| Module | Responsibility |
|---|---|
| `config.py` | All tunables and env vars in one dataclass |
| `models.py` | `Section`, `Chunk`, `Source`, `ChatTurn`, `ChatResult` |
| `chunking.py` | Split sections into overlapping chunks with locators |
| `documents.py` | One parser per file format, all returning sections |
| `github_ingest.py` | URL parsing, zipball download, file filtering |
| `embeddings.py` | Tokenizer, hashing embedder, FastEmbed wrapper |
| `store.py` | TF-IDF + vector search, rank fusion, optional Qdrant |
| `memory.py` | Per-session history, follow-up query rewriting |
| `answer.py` | Extractive answer composition, the refusal text |
| `llm.py` | Provider catalogue, settings, provider HTTP calls |
| `service.py` | The `RepoMind` class that wires it all together |
| `api.py` | FastAPI endpoints, serves the web UI |
| `cli.py` | Terminal interface |
| `app.py` (repo root) | Gradio interface for the hosted demo |

The important structural decision: `service.py` is the only place that
knows the whole flow. The API, CLI, and Gradio app are thin shells over
the same `RepoMind` object, so behaviour cannot drift between
interfaces. When I add a feature, it goes in the service (or below),
and each interface just exposes it.

### Request lifecycle, end to end

Ingesting a repo:

1. `POST /ingest/github` in `api.py` validates the JSON body with a
   Pydantic model and calls `RepoMind.ingest_github(url, token=...)`.
2. `github_ingest.parse_github_url` normalises the input into a
   `RepoRef(owner, repo, ref)`.
3. `github_ingest.download_repo` fetches the zipball from codeload,
   extracts it in memory, and `filter_repo_files` decides what is
   worth indexing.
4. `service._index_download` chunks each file with
   `chunking.chunk_sections(..., line_numbers=True)`.
5. `store.add_source` embeds the chunks, builds TF-IDF statistics, and
   optionally mirrors vectors into Qdrant.
6. The API returns the `Source` record: name, file count, chunk count,
   and notes about anything skipped.

Asking a question:

1. `POST /chat` calls `RepoMind.chat(session_id, message)`.
2. `memory.rewrite_query` expands the message if it looks like a
   follow-up.
3. `store.search` runs lexical and semantic search and fuses them.
4. If the best confidence is below `config.min_confidence`, the reply
   is a refusal. Nothing is invented.
5. Otherwise the answer is composed extractively, or by the configured
   LLM over the retrieved chunks, with extractive fallback on error.
6. The turn, including its citations, is stored in session memory —
   the citations matter, because the next follow-up may need them.

## 3. RAG fundamentals

RAG stands for retrieval-augmented generation. The idea is simple: a
language model (or any answer composer) should not answer from its
training data when the question is about *your* files. Instead you
first **retrieve** the passages most likely to contain the answer, then
**generate** an answer conditioned on those passages.

Why not just paste the whole repo into a prompt? Three reasons.
Context windows are finite and a medium repo is millions of tokens.
Cost scales with tokens sent, so sending everything on every question
is wasteful. And models attend less reliably to the middle of very
long inputs, so more context is not automatically better context.
Retrieval is how you spend a small context budget on the right text.

RepoMind applies the pattern twice, which is worth noticing:

- With an LLM configured, it is textbook RAG: retrieve chunks, put
  them in the prompt with instructions to cite, generate.
- Without one, the "generation" step is extractive: pick the most
  relevant lines from the retrieved chunks and quote them with
  citations (`answer.compose_extractive`). The retrieval half is
  identical. This is why the no-key mode is still useful, and why the
  fallback when an LLM call fails is graceful rather than an error
  page.

### Grounding and citations

Grounding means the answer's claims come from the retrieved text, not
from the model's priors. Two mechanisms enforce it here:

- **Citations are structural, not decorative.** A `Chunk` knows its
  source, path, and locator (`models.Chunk.citation`), and that string
  is attached to the answer whether the composer is extractive or an
  LLM. In LLM mode the system prompt also instructs the model to cite
  inline, but the citation list returned by the API comes from the
  retrieved chunks themselves, so it cannot be fabricated.
- **The composer only sees retrieved text.** The extractive composer
  physically cannot quote anything else. The LLM prompt contains the
  top chunks and an instruction to answer only from them.

### Hallucination control and refusal

Hallucination is what happens when a system produces fluent text that
is not supported by any source. The main defence here is refusing
early: `service.chat` compares the top result's confidence against
`min_confidence` (0.08 by default) and returns `answer.REFUSAL` below
it. Note the ordering — the refusal decision is made from retrieval
scores *before* any composition, so a confident-sounding model never
gets the chance to improvise over weak evidence.

The threshold is a tradeoff, and it is worth being honest about it. Set
it too high and legitimate questions with unusual vocabulary get
refused. Set it too low and off-topic questions scrape together a
couple of keyword matches and produce a confident non-answer. 0.08 was
chosen by trying questions against real repos; it is a knob in
`config.py`, not a law of nature.

There is also an empty-store case: ask before ingesting anything and
you get told to ingest something first. Small thing, but "I have
nothing to search" and "I searched and found nothing relevant" are
different situations and deserve different messages.

## 4. Ingestion: getting text in

Everything downstream works on one abstraction: a `Section` is a piece
of text plus a locator string ("page 3", "slide 2", "sheet 'Sales'").
Parsers produce sections; chunking splits sections; citations are
built from locators. Adding a new format means writing one function
that returns sections — nothing else changes.

### GitHub: zipball, not clone

`download_repo` fetches
`https://codeload.github.com/{owner}/{repo}/zip/{ref}` and opens it
with `zipfile` in memory. Compared with `git clone` this needs no git
binary, no working directory management, and no cleanup. The tradeoff
is that you get a snapshot, not history — fine for question answering,
useless if you wanted to ask about commit history. `ref` defaults to
`HEAD`, which codeload resolves to the default branch; a branch, tag,
or SHA from the URL (`/tree/<ref>` or `owner/repo@ref`) is passed
through.

URL parsing (`parse_github_url`) accepts the forms people actually
paste: full URLs with or without scheme, `git@github.com:owner/repo`,
and the `owner/repo` shorthand. Two regexes handle it. Anything else
gets a friendly error showing the expected shape.

The HTTP fetch is behind a `Fetcher` callable — `(url, headers) ->
(status, body)`. Production uses `urllib`; tests inject a fake. This
one seam is what makes the whole GitHub path testable offline,
including the private-repo behaviour.

### Public vs private

Public repos need no credentials. For a private repo the user supplies
a token, which becomes an `Authorization: Bearer ...` header on that
single download. Error handling is where the care went:

- 401/403: the token is invalid, expired, or lacks access. The message
  says so and names the permission needed (fine-grained token,
  read-only Contents, scoped to the one repo).
- 404 with a token: GitHub deliberately returns 404 rather than 403
  for private repos you cannot see, so the message covers both
  possibilities: wrong URL, or token not scoped to this repo.
- 404 without a token: suggests adding one if the repo is private.

The token handling rules are in section 13.

### Filtering: most of a repo is not worth indexing

A repo zip contains plenty that would only pollute retrieval:
`node_modules`, build output, lockfiles, minified bundles, images,
compiled artifacts. `filter_repo_files` drops:

- anything under a skip directory (`.git`, `node_modules`, `dist`,
  `build`, `vendor`, `__pycache__`, `.venv`, and friends),
- known lockfiles (`package-lock.json`, `poetry.lock`, `go.sum`, ...),
- binary extensions, plus a null-byte sniff of the first 4 KB for
  binaries with innocent-looking names,
- minified files (`.min.js`, `.map`, ...),
- files over 500 KB, and anything that does not decode as UTF-8.

Caps keep the demo responsive: at most 400 files and 4000 chunks per
source. When capping, files are sorted docs-first — README, then other
Markdown/text, then source, then tests — because for "what does this
project do?" questions the README is worth more than the 401st source
file. Skips are counted and reported in the source notes, so the UI
can say "skipped 212 files" instead of silently indexing a subset.
Silent truncation is how tools lose trust; always report it.

One detail: oversized entries inside the zip are not read into memory
at all. `download_repo` checks `info.file_size` first and substitutes
a placeholder that the filter will count as skipped. A 2 GB file in a
repo should not become a 2 GB memory spike.

### Document parsers

`documents.parse_document(filename, data)` dispatches on extension.
Each parser is small; the interesting decisions are about locators and
failure modes.

| Format | Library | Sections | Locator |
|---|---|---|---|
| PDF | pypdf | one per page with text | `page N` |
| DOCX | python-docx | one section: paragraphs, then table rows as `a \| b \| c` | — |
| PPTX | python-pptx | one per slide (text frames + tables) | `slide N` |
| XLSX | openpyxl (read-only) | one per sheet, rows joined with ` \| ` | `sheet 'Name'` |
| CSV/TSV | stdlib `csv` | one section, rows joined with ` \| ` | — |
| HTML | stdlib `html.parser` | one section, script/style skipped | — |
| JSON | stdlib `json` | pretty-printed, so keys and values chunk sensibly | — |
| text/code | — | decoded as-is | — |

Points worth studying:

- **Lazy imports.** pypdf and friends are imported inside the parser
  functions. If a package is missing, only that file type fails, with
  a "pip install X" message (`_missing`). The app still starts.
- **Tables become pipe-joined lines.** It is not pretty, but it keeps
  a row's cells in the same chunk, which is what retrieval needs. The
  alternative — flattening cell by cell — destroys row structure.
- **Scanned PDFs fail honestly.** If no page yields text, the error
  says the PDF may be scanned images. There is no OCR; pretending
  otherwise would index an empty document and answer nothing.
- **Decoding fallback.** `_decode` tries UTF-8, then UTF-8 with BOM,
  then latin-1, which never fails. Uploaded text files in the wild
  are not reliably UTF-8.
- **Upload size cap** (25 MB) is checked in `service.ingest_document`
  before parsing, and per-file errors during a multi-upload do not
  sink the whole batch — the API returns successes and errors side by
  side.

### Metadata and locators

A chunk carries `source_id`, `source_name`, `path`, and `locator`.
That is the minimum needed to (a) cite precisely, (b) delete a source
cleanly, and (c) group results by origin. The locator is a
human-readable string rather than structured fields because its only
job is to be shown to a human. If I later wanted "jump to page"
links, structured locators would earn their keep; today they would be
ceremony.

## 5. Chunking

Retrieval works on chunks, not whole files, for two reasons. A whole
file is too big to put in a prompt and too unfocused to match a
specific question — a 3000-line module is "about" everything and
therefore about nothing. A single sentence is the opposite problem:
precise, but stripped of the context that makes it meaningful.

`chunking.chunk_section` splits a section into windows of about 1200
characters with about 200 characters of overlap, breaking on line
boundaries where possible. For repo files it records the line range
of each window, which becomes the citation locator.

### Why overlap

Suppose a function definition sits exactly on a chunk boundary: the
signature lands in chunk A, the body in chunk B. A question about that
function might retrieve either half and miss the other. Overlap means
boundary content appears in two chunks, so at least one retrieved
chunk contains the whole idea. The cost is a bigger index and some
near-duplicate results; 200/1200 (about 17%) is a reasonable middle.
No overlap is a classic beginner bug in RAG systems — answers go
missing at boundaries and it looks like a retrieval problem.

### Why line-aware

Code is read in lines, and citations like "lines 41-78" only make
sense if chunks align with lines. The chunker accumulates whole lines
until the window is full, then steps back far enough to overlap by
roughly 200 characters. The one exception is a single enormous line
(minified output that slipped through, a giant JSON blob): if a line
is more than twice the chunk size, it is hard-split by character
count, because a 50 KB "line" is not a line in any useful sense.

### Size tradeoffs

| Chunk size | Effect |
|---|---|
| Small (200-400 chars) | Precise matching, but fragments lose context; more chunks to store and search |
| Medium (1000-1500 chars) | A function or a few paragraphs; good default for code + docs |
| Large (4000+ chars) | Rich context per hit, but matches get diluted and prompts fill up fast |

1200 characters is roughly 300 tokens. With `top_k = 6`, a question
pulls at most about 1800 tokens of context — comfortable for any
provider, cheap, and focused. If answers feel thin, raising `top_k`
usually helps more than enlarging chunks, because it adds *different*
passages rather than more of the same one.

A more advanced approach is structure-aware chunking: split code on
function/class boundaries using a parser, split Markdown on headings.
That is genuinely better for code, and it is on the list in section
17. Line windows are the honest 80% solution.

## 6. Embeddings

An embedding turns a piece of text into a vector of numbers such that
texts with similar meaning land near each other. "How do refunds
work?" and "money-back policy" share no keywords, but a good embedding
model puts them close together, because it learned from large corpora
that they occur in similar contexts. Similarity between two vectors
is usually measured by cosine similarity: the dot product divided by
the product of lengths, which for unit-length vectors is just the dot
product. 1.0 means same direction, 0 means unrelated, negative means
opposite-ish.

RepoMind has two embedders behind the same tiny interface
(`embed(texts) -> list[list[float]]`, plus `name` and `dim`):

### Hashing embedder (default)

`embeddings.HashingEmbedder` is a bag-of-words hashing vector: each
token is MD5-hashed, the hash picks one of 384 dimensions, and a
second bit of the hash picks the sign. The vector is L2-normalised.
This is the classic "hashing trick" from old-school ML.

Be clear about what it is and is not. It captures token overlap, not
meaning — "refund" and "money-back" are unrelated dimensions. What it
buys: zero downloads, zero dependencies, deterministic output, instant
startup, and tests that run offline and never flake. Combined with
TF-IDF (section 7) it is a respectable lexical baseline. It exists so
the project runs anywhere, free, the moment you clone it.

Signed hashing deserves a sentence: without the sign, every token only
adds positive mass, and unrelated texts sharing a dimension by
collision look spuriously similar. Random signs make collisions cancel
out in expectation instead of accumulating.

### FastEmbed with BGE (optional, semantic)

Setting `REPOMIND_EMBEDDINGS=fastembed` switches to
`BAAI/bge-small-en-v1.5` via FastEmbed: a real sentence-embedding
model, 384 dimensions, runs locally on CPU, downloads once and caches.
No API key, because the model is open weights and inference is local.
This is the mode where paraphrased questions start working properly.

`make_embedder` wraps construction in a try/except and falls back to
hashing if FastEmbed or the model is unavailable. A missing optional
dependency should degrade quality, not crash the app. The health
endpoint reports which backend is actually active, so the degradation
is visible rather than silent.

Note both embedders produce 384-dimensional vectors. That is
deliberate: the Qdrant collection is created with the embedder's
dimension, and keeping dimensions equal means switching backends does
not require schema thought. (It does require re-ingesting, since the
vectors live in different spaces — vectors from different models are
never comparable, even at the same dimension.)

### Tokenisation

`embeddings.tokenize` lowercases, extracts `[a-z0-9_]+` runs, and
drops a small stopword list. Keeping underscores means
`refund_window` stays one token, which matters for code. The cost is
that `refundWindow` does not split into `refund` + `window`; camelCase
splitting would be a small, real improvement for code search.

## 7. TF-IDF

TF-IDF is the lexical half of retrieval, implemented from scratch in
`store.py` (no scikit-learn). It answers: "which chunks contain the
query's words, weighted by how distinctive those words are?"

Two ideas multiplied together:

- **Term frequency (TF):** how often a word appears in a chunk. More
  occurrences, more likely the chunk is about that word — but with
  diminishing returns, so the code uses `1 + log(count)` (sublinear
  TF). The tenth occurrence of "refund" tells you much less than the
  second.
- **Inverse document frequency (IDF):** how rare the word is across
  all chunks. "The" appears everywhere and means nothing; "webhook"
  appears in three chunks and means a lot. The code uses a smoothed
  form, `log((N + 1) / (df + 1)) + 1`, where `N` is the chunk count
  and `df` is how many chunks contain the term. Smoothing avoids
  division by zero and keeps every IDF positive.

A chunk's score for a query is the cosine similarity between the
query vector and the chunk vector in this weighted space
(`_lexical_scores`). Cosine normalisation stops long chunks from
winning just by containing more words.

### Worked example

Three chunks:

```
A: "refund window thirty days"
B: "refund issued after approval"
C: "shipping tracking number"
```

Query: "refund window". N = 3.

Document frequencies: refund 2, window 1, thirty 1, days 1, issued 1,
after 1, approval 1, shipping 1, tracking 1, number 1.

IDF values: refund = log(4/3) + 1 ≈ 1.29; window = log(4/2) + 1 ≈
1.69. Every other term also gets 1.69.

Query vector: refund 1.29, window 1.69. Its norm is
sqrt(1.29² + 1.69²) ≈ 2.13.

Chunk A vector (each term once, so TF factor is 1 + log 1 = 1):
refund 1.29, window 1.69, thirty 1.69, days 1.69. Norm ≈
sqrt(1.66 + 2.86 + 2.86 + 2.86) ≈ 3.20. Dot product with the query:
1.29² + 1.69² ≈ 4.52. Cosine ≈ 4.52 / (2.13 × 3.20) ≈ 0.66.

Chunk B shares only "refund": dot ≈ 1.66, norm ≈ 3.20, cosine ≈
0.24. Chunk C shares nothing: 0.

Ranking A > B > C, and notice *why*: A wins on matching both terms,
and "window" contributed more than "refund" because it is rarer. That
is the whole intuition. The code does exactly this, with sublinear TF
and path tokens mixed in (next paragraph).

### Path tokens, weighted

When a chunk is indexed, tokens from its file path are added to its
term counts three times (`add_source`). So `tests/test_billing.py`
contributes `tests`, `test`, `billing`, `py` with extra weight. This
is why "what about its tests?" and "the auth file" retrieve the right
files even when the file body never says the word "tests". File paths
are metadata humans use constantly; indexing them is nearly free and
pays off immediately. The ×3 is a hand-tuned constant — strong enough
to matter, not so strong that a path match beats a body full of the
query terms.

### What TF-IDF cannot do

Synonyms and paraphrase. "Money back" will not match "refund" unless
both phrases appear. That is precisely the gap embeddings fill, which
is why retrieval here is hybrid rather than either/or.

## 8. Hybrid retrieval and reciprocal rank fusion

`store.search` runs both searches — TF-IDF lexical and embedding
cosine — and merges the two ranked lists. The merge method matters
more than it looks.

The naive merge is a weighted sum of scores. The problem: the scores
live on different scales with different distributions. TF-IDF cosines
for a good match might be 0.6; embedding cosines for a good match
might be 0.85, and for a mediocre match 0.55. A fixed weight that
works for one corpus misbehaves on another, and every backend swap
(hashing vs BGE) shifts the scales again. You end up tuning constants
against your test queries and overfitting to them.

**Reciprocal rank fusion (RRF)** sidesteps calibration by using only
ranks. A chunk at rank `r` (0-based) in a list contributes
`1 / (60 + r)`; contributions from both lists add up. The 60 is the
standard constant from the original RRF paper — large enough that the
difference between rank 0 and rank 1 is small, small enough that rank
still matters.

### Worked example

Lexical ranking: A, B, C. Semantic ranking: B, A, D.

```
A: 1/60 + 1/61 ≈ 0.01667 + 0.01639 = 0.03306
B: 1/61 + 1/60 ≈ 0.03306
C: 1/62        ≈ 0.01613
D: 1/62        ≈ 0.01613
```

A and B tie at the top — both methods like them, which is exactly the
signal you want. C and D, liked by only one method, rank below. In
practice exact ties break by whichever score the confidence blend
prefers (below). The code takes the top `4 × top_k` from each list
into the fusion, then keeps `top_k` (6) results.

### Confidence is a separate number

Fusion decides *ordering*. The refusal decision needs a *score* that
means something absolute, so each result also gets a confidence:
`0.65 × lexical + 0.35 × max(0, semantic)`. Lexical overlap is the
more trustworthy signal for "is this actually about the query",
especially with the hashing embedder, whose cosines are really token
overlap in disguise. With BGE embeddings the semantic term earns its
weight. The top result's confidence is compared against
`min_confidence` in `service.chat`.

This split — ranks for ordering, calibrated-ish score for the
go/no-go decision — is the part I would keep even if everything else
changed.

## 9. The vector store

By default everything lives in process memory: dictionaries of chunks,
vectors, term counts, and document frequencies (`ChunkStore`). Search
is a linear scan. For a few thousand chunks of 384 floats, that scan
is milliseconds; there is no need for an index structure until you are
orders of magnitude bigger. Knowing when *not* to add infrastructure
is a design skill too.

Optionally, vectors are mirrored into Qdrant
(`REPOMIND_QDRANT_URL` for a server, `REPOMIND_QDRANT=1` for embedded
on-disk storage). When Qdrant is configured, semantic search runs
there (`query_points` with cosine distance) and returns chunk ids;
chunk text and TF-IDF stay in memory regardless. Points use a UUID5
derived from the chunk id, so re-upserting the same chunk overwrites
rather than duplicates, and the payload carries `chunk_id` and
`source_id` so deletion by source is a filtered delete.

Why bother, if in-memory works? Three reasons, in increasing order of
honesty: it demonstrates the production pattern; it persists vectors
across restarts in embedded mode; and it scales past the point where
a Python linear scan is acceptable, using approximate nearest
neighbour indexes (HNSW) internally. For this project's size it is
optional infrastructure, and the code treats it that way: any Qdrant
failure — at startup, upsert, query, or delete — flips `_qdrant` to
`None` and continues in memory. The health endpoint reports the
active backend so you can tell which mode you are in.

Deletion is worth a look (`remove_source`): document frequencies must
be decremented for every term in the removed chunks, or IDF values
drift for everything that remains. Forgetting this is a subtle bug
class in hand-rolled indexes — search keeps working, just slightly
wrong, forever.

## 10. Chat memory and follow-up rewriting

A chat session keeps the last 8 user/assistant pairs
(`memory.SessionMemory`, a `deque` with `maxlen`). Eight is a
compromise: enough for a thread of follow-ups, small enough that
stale context from twenty questions ago does not pollute retrieval,
and bounded memory per session. Sessions are keyed by `session_id`
and fully isolated — the web UI generates one per page load, the CLI
uses `"cli"`, the Gradio demo uses a fixed id (a known simplification
of the shared demo; see section 17).

### The retrieval problem with follow-ups

Retrieval needs a standalone query. "What about its tests?" contains
almost no searchable content: after stopword removal, `tests` is
basically it. Searching that raw would match any test file in any
ingested repo. So before searching, `memory.rewrite_query` decides
whether the message is a follow-up and, if so, expands it with
context from recent turns.

Detection is deliberately simple heuristics:

- the message has at most 3 content words, or
- it contains a referential hint: *it, that, this, those, these,
  they, them, its, there, more, what about, how about*.

Expansion pulls keywords from the last few user turns (most frequent
content words, via `_keywords`), and — only when the follow-up seems
to point at a file ("explain that file more") and is not asking about
tests/docs — the file paths cited in recent answers. That condition
exists because of a real failure mode: adding cited paths to *every*
follow-up made "what about its tests?" retrieve the previously cited
source file instead of the tests. Path expansion helps "that file"
questions and hurts topic-shift questions, so it is gated.

Standalone questions pass through unchanged. This matters: rewriting
everything would inject stale keywords into fresh topics. The
rewritten query is returned in the API response (`rewritten_query`),
so the behaviour is inspectable rather than magic.

### Worked example

```
User:  How does refund approval work?
       -> rewritten: (unchanged, standalone)
       -> retrieves billing/refund chunks, cites src/billing.py

User:  What about its tests?
       -> follow-up detected ("what about", "its")
       -> keywords from recent user turns: refund, approval, work
       -> path expansion skipped (mentions tests)
       -> rewritten: "What about its tests? refund approval"
       -> TF-IDF path weighting makes tests/test_billing.py rank high

User:  Explain that file more
       -> follow-up detected ("that", "more")
       -> keywords + cited path src/billing.py added
       -> rewritten: "Explain that file more refund approval src/billing.py"
       -> retrieves more of billing.py
```

### Why not use the LLM to rewrite?

The standard production approach is to ask an LLM to rewrite the
follow-up into a standalone question. It is better when it works. But
RepoMind's default mode has no LLM, and memory should not depend on
one. Heuristics cover the common shapes ("what about X", "explain
that", short fragments) with zero cost and predictable behaviour.
When an LLM *is* configured, it additionally receives recent history
in the prompt, so it can resolve references in the answer even if
retrieval was merely good rather than perfect. The two mechanisms
complement each other: rewriting fixes retrieval, history fixes
phrasing.

## 11. Answering: extractive mode and LLM mode

### Extractive composition

`answer.compose_extractive` takes the top 4 retrieved chunks, picks up
to 4 lines from each that share vocabulary with the query
(`_relevant_lines`, scored by token overlap, then restored to original
order), trims each excerpt to about 420 characters, and formats them
under path headers with citations. It reads like quoted evidence
rather than prose, because it is quoted evidence. For learning a
codebase that is often what you want: the actual lines, with a pointer
to where they live.

Its weakness is synthesis. "How do X and Y interact?" wants a
paragraph that connects two files; extractive mode shows you both
files and lets you connect them. That is the honest trade for zero
cost and zero hallucination risk.

### LLM composition

`llm.compose_answer` builds a prompt from three parts:

- a system prompt (`llm.SYSTEM_PROMPT`): answer only from the provided
  context, cite inline as `[source: path]`, say plainly when the
  context lacks the answer, use history to resolve follow-ups;
- recent history (last 8 turns, each truncated to 2000 characters so
  one huge answer cannot blow up the next prompt);
- a user message containing the top 5 chunks (each truncated to 1500
  characters, prefixed with its citation) and the question.

Truncation limits are unglamorous and essential: without them, prompt
size depends on whatever got ingested, and costs and latency follow.

### Fallback and engine labelling

If the LLM call raises `LLMError` — bad key, rate limit, timeout,
unreachable host — `service.chat` catches it, composes extractively,
and attaches a note explaining what happened. The chat never fails
because a provider did. Every result carries an `engine` label
(`extractive`, or e.g. `Sarvam AI sarvam-105b`) which both UIs show
under the answer. Knowing which engine produced an answer is part of
trusting it, and it makes bug reports ("the Claude answers cite
wrongly") actionable.

## 12. LLM provider integration

The settings feature lets the user pick a provider and model, paste
their own API key, and make that the default engine. Providers:
OpenAI, Anthropic Claude, Sarvam AI, Google Gemini, Groq, OpenRouter,
local Ollama, any custom OpenAI-compatible endpoint, or none
(extractive). The implementation is one file, `llm.py`, with no
provider SDKs — plain HTTPS via httpx.

### The catalogue is data, not code

`PROVIDERS` is a tuple of frozen `Provider` dataclasses: id, display
name, `kind`, endpoint, curated model list, env var name for the key,
whether a key is required, whether to show a base-URL field, and a
note for the UI. Adding a provider that speaks the OpenAI-compatible
dialect is adding one entry. The UIs render their dropdowns from this
catalogue (via `GET /llm/providers` or directly in Gradio), so the
frontend never hardcodes provider knowledge.

`kind` is the dispatch key, and there are only three real kinds:

| Kind | Providers | Wire format |
|---|---|---|
| `openai` | OpenAI, Gemini, Groq, OpenRouter, Ollama, custom | `POST .../chat/completions`, `Authorization: Bearer <key>`, system message in the messages array |
| `anthropic` | Anthropic Claude | `POST https://api.anthropic.com/v1/messages`, `x-api-key` + `anthropic-version` headers, `system` as a top-level field, `max_tokens` required |
| `sarvam` | Sarvam AI | OpenAI-shaped body to `https://api.sarvam.ai/v2/chat/completions`, key in the `api-subscription-key` header |

The lesson: "OpenAI-compatible" has become the de facto standard
dialect, and most providers speak it, sometimes at a path like
Gemini's `/v1beta/openai/`. The two that differ do so in small,
containable ways — a header name, where the system prompt goes, how
the response is nested. A `kind` field plus three small branches
(`_headers`, payload construction, `_parse_openai` /
`_parse_anthropic`) covers all of it. Pulling in eight SDKs would add
eight dependency trees to send what is ultimately one JSON POST.

Details that bite if you skip them:

- **Anthropic requires the first message to be from the user**, so
  leading assistant turns are dropped from history before sending.
- **Anthropic responses are content blocks**, a list where text blocks
  must be filtered and joined; OpenAI-style responses nest text at
  `choices[0].message.content`, and some providers return that content
  as a list of parts. Both parsers handle their shapes and raise a
  friendly `LLMError` on anything unexpected.
- **Endpoint derivation for base URLs** (`_endpoint`): users paste
  `http://localhost:11434/v1`, or the full `.../chat/completions`, or
  a bare host. Normalising all three saves a category of support
  questions.
- **Custom model ids** are allowed for every provider. Curated lists
  go stale the week a provider ships a new model; a text field is the
  escape hatch.

### Settings lifecycle

`LLMSettings` holds provider id, model, key, base URL, and where the
key came from (`ui` or `env`). `build_settings` validates a change
and resolves the key in a deliberate order: key supplied now, else
the key already held *for the same provider* (so changing only the
model does not force re-entry), else the provider's env var. Switching
providers never carries a key across — an OpenAI key must never be
sent to another provider because the user changed a dropdown.

`settings_from_env` builds the startup default from
`REPOMIND_LLM_PROVIDER` / `REPOMIND_LLM_MODEL` / `REPOMIND_LLM_BASE_URL`
plus the provider's key var. A bare `OPENAI_API_KEY` with no provider
setting still enables OpenAI answers, preserving the behaviour from
before the settings feature existed. Unknown provider ids fall back
to extractive instead of crashing startup — a typo in an env var
should not take the app down.

`POST /llm/test` sends a tiny "Reply with OK" completion. It can test
unsaved settings, so users find out a key is wrong before saving it
as default. Test-connection is a small feature that prevents a large
class of "it just doesn't work" confusion.

### Error translation

Provider errors are mapped to messages a user can act on
(`_friendly_http_error`): 401/403 means check the key, 404 usually
means the model id does not exist for that key, 429 means wait.
Timeouts and connection failures get their own messages. Crucially,
error text is built from the status code and provider name only —
never from the provider's response body, which is one less place a
key could leak back. `_scrub` additionally strips the key from any
message as a belt-and-braces measure.

## 13. Security model

RepoMind handles two secrets: GitHub tokens and LLM API keys. The
rules are the same for both, and they are worth stating as rules:

1. **Memory only.** Secrets live in process memory for the shortest
   time that works: a GitHub token for one download, an API key in
   the in-memory settings object. Never written to disk, the index,
   session history, or logs.
2. **Never echoed.** API responses expose `key_set` and a masked hint
   (`••••` plus last 4 characters) — enough for a user to confirm
   *which* key is loaded, useless to anyone else. Error messages are
   constructed to be secret-free.
3. **Sent to exactly one place.** A GitHub token goes to GitHub; an
   API key goes to the provider the user selected. The
   no-carry-across-providers rule in `build_settings` enforces this
   even against user mistakes.
4. **Least privilege, and say so in the UI.** The token guidance asks
   for a fine-grained personal access token scoped to the single repo
   with read-only Contents permission. If that token leaks, the blast
   radius is read access to one repo, not the account.
5. **Clearing works.** The UI password fields clear after saving;
   "Clear key" wipes the held key and reverts to extractive; a process
   restart wipes everything, by design.

The honest caveat, stated in the README and both UIs: on a hosted
demo, anything pasted into a form is visible to that host's process.
That is true of every web app, but users forget it. For private repos
and real API keys, run RepoMind locally. The CLI follows the same
thinking: `--token` prompts with hidden input (`getpass`), and LLM
keys come from environment variables only, never CLI arguments, because
arguments land in shell history and process listings.

What this model does *not* cover, because the app is single-user by
design: authentication, per-user isolation, rate limiting, and
transport security. Those belong to the deployment layer (a reverse
proxy, the hosting platform) or to a future multi-user version
(section 17). Naming what you have not built is part of a security
model.

## 14. The API and the interfaces

### FastAPI layer

`api.py` is deliberately thin. Pydantic models (`GitHubIngestRequest`,
`ChatRequest`, `LLMSettingsRequest`, `LLMTestRequest`) validate input
shapes; handlers call the service and translate domain errors
(`GitHubError`, `DocumentError`, `LLMError`) into HTTP 400s with the
friendly message as `detail`. Endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, source/chunk counts, active backends, LLM engine |
| `POST /ingest/github` | ingest a repo, optional token |
| `POST /ingest/upload` | multipart document upload, per-file errors |
| `GET /sources`, `DELETE /sources/{id}` | list / remove (`all` clears) |
| `POST /chat` | ask a question in a session |
| `GET /chat/{session_id}/history` | inspect a session's memory |
| `GET /llm/providers` | provider catalogue for building UIs |
| `GET/POST/DELETE /llm/settings` | read / set / clear the default LLM |
| `POST /llm/test` | ping a provider without saving |
| `GET /` | the single-page web UI |

Uploads are `multipart/form-data` with a list of `UploadFile`s; each
file is read fully into memory (bounded by the 25 MB cap) and parsed
independently. Partial success is a first-class outcome: three files
ingest, one fails with its error reported, the request as a whole
succeeds. Only when *everything* fails does the endpoint return 400.

The web UI (`static/index.html`) is one file, vanilla JS, no build
step. It talks to the same API documented above — there is no private
frontend API. That constraint keeps the API honest: if the UI needs
it, it is in the public surface.

### Gradio app

`app.py` at the repo root builds a Gradio interface over the same
`RepoMind` service object for the hosted demo. Two deployment details
are encoded in it: the `spaces` import is guarded so the file also
runs locally, and a tiny `@spaces.GPU` probe function exists because
the free hosting tier refuses to start without one, even though the
app itself is CPU-only. Provider/model dropdowns are wired with
change handlers that update model choices and field visibility from
the catalogue. The demo uses one fixed session id, which means
visitors share chat memory — acceptable for a demo, listed as a
limitation, and exactly the kind of thing section 17 addresses.

### CLI

`cli.py` covers repo/file/local ingestion, `--ask` for one-shot
questions, and an interactive loop. It exists for three reasons:
debugging without a browser, scripting (`--ask` plus exit codes), and
proving the service layer really is interface-independent. If a
feature cannot be expressed in the CLI, it probably leaked UI concerns
into the core.

## 15. Testing strategy

The suite (55 tests) runs fully offline in a couple of seconds. That
property is designed in, via the seams mentioned earlier: the
injectable GitHub `Fetcher`, the embedder interface with a
deterministic default, and httpx calls that tests monkeypatch.

What each file covers:

| File | Covers |
|---|---|
| `test_chunking_documents.py` | overlap and line locators, empty input, PDF/DOCX/PPTX/XLSX parsing, CSV/HTML/JSON/text, unsupported types |
| `test_github.py` | URL forms, filtering, public download sends no auth header, private sends the token, token absent from records/responses, friendly auth errors |
| `test_chat.py` | grounded answers with citations, follow-up memory, session isolation, weak-retrieval refusal, chat before ingestion, bounded memory window |
| `test_api.py` | health + UI served, upload → chat → follow-up → delete flow, unsupported upload, private ingest via API with token never echoed |
| `test_llm.py` | catalogue, set/get/clear without echoing keys, validation, per-provider request shapes and headers, test connection, extractive fallback, env defaults, malformed proxy env |

Techniques worth copying:

- **Fixtures generated in-test.** The PDF/DOCX/PPTX/XLSX tests build
  real files with the same libraries that parse them, in memory. No
  binary blobs committed to the repo, and the fixture content is
  readable in the test.
- **Assert on the negative.** Several tests exist purely to prove a
  secret appears *nowhere*: not in source records, listings, health,
  answers, history, settings responses, or `repr`. Security properties
  need tests or they regress silently.
- **Mock at the seam, not inside.** GitHub tests fake the fetcher;
  LLM tests fake `httpx.post` and assert on URL, headers, and payload
  shape per provider. The code under test runs for real.
- **A shared fixture repo** (`tests/conftest.py`) builds a tiny
  billing/auth codebase so chat tests ask realistic questions,
  including the follow-up "what about its tests?" that exercises
  memory + path weighting together.

What is not tested: real provider calls (no keys in CI, and provider
behaviour is their contract to keep), Qdrant against a live server,
and the Gradio UI beyond import. Those are verified manually against
the deployed demo.

## 16. Design decisions and tradeoffs

| Decision | Alternative | Why this way |
|---|---|---|
| Extractive default, LLM optional | LLM required | Works free, offline, no key; fallback is then free too |
| Hybrid TF-IDF + embeddings | Embeddings only | Exact identifiers (function names, error codes) match lexically; paraphrase matches semantically |
| Rank fusion (RRF) | Weighted score sum | No score calibration across backends |
| Hashing embedder default | BGE default | Instant, offline, deterministic; semantic mode is one env var |
| In-memory store default | Qdrant required | Right-sized for thousands of chunks; Qdrant optional |
| Zipball download | `git clone` | No git binary, no disk state; snapshot is enough |
| Heuristic query rewriting | LLM rewriting | Memory works with no LLM configured; predictable |
| Plain httpx, no provider SDKs | Official SDKs | One POST shape covers 8 providers; fewer dependencies |
| Secrets in memory only | Persist settings | Restart wipes keys; nothing to leak from disk |
| Docs-first file cap | First-come cap | README is the highest-value file for orientation questions |
| Refusal below confidence | Always answer | A wrong confident answer costs more trust than a refusal |
| One service layer, three thin UIs | Logic per interface | Behaviour cannot drift between web, CLI, demo |

The thread running through these: default to the option that works
with nothing — no key, no network, no extra services — and make every
upgrade opt-in. It keeps the project runnable by anyone who clones
it, which for a portfolio/demo project is most of the point.

## 17. Limitations, and how I would scale this

Current limitations, stated plainly:

- **In-memory everything.** Restarting clears sources, sessions, and
  LLM settings. Fine for a demo; annoying for daily use.
- **Single-user.** One process, one settings object, demo visitors
  share a session. No auth, no isolation.
- **Caps sample big repos.** 400 files / 4000 chunks, docs-first. A
  huge monorepo is represented, not fully indexed.
- **No OCR, no incremental ingest.** Scanned PDFs yield nothing;
  updating a source means remove and re-add.
- **Line-window chunking**, not structure-aware. A function split
  across chunks relies on overlap to stay findable.
- **No streaming.** LLM answers arrive whole.

How I would scale it, roughly in order:

1. **Persist state.** SQLite for sources/chunks/sessions is enough for
   a long time; vectors in Qdrant with the chunk store as source of
   truth. Settings persistence only with encrypted-at-rest keys and
   explicit user opt-in — otherwise keep the memory-only rule.
2. **Incremental ingestion.** Hash file contents (`Chunk.content_hash`
   already exists), re-chunk only changed files, delete vanished
   ones. For GitHub, compare against the previous snapshot or use the
   API's tree endpoint with blob SHAs.
3. **Structure-aware chunking.** Parse code with tree-sitter, chunk on
   function/class boundaries, keep the enclosing symbol name in the
   locator. Split Markdown on headings. This is the single biggest
   retrieval-quality upgrade available.
4. **Reranking.** Retrieve 30 candidates, rerank with a cross-encoder,
   keep 6. Cross-encoders read query and passage together and are
   much more accurate than either first-stage method; they are just
   too slow to run over the whole corpus, which is why they sit
   second.
5. **Better query handling.** LLM-based follow-up rewriting when a
   provider is configured, falling back to heuristics; query expansion
   with identifiers extracted from the codebase (camelCase splitting
   in the tokenizer is the cheap version).
6. **Multi-user.** Auth, per-user stores and settings, per-session
   isolation in the demo, rate limits, and background ingestion jobs
   with progress instead of blocking requests.
7. **Streaming answers** over server-sent events, and an evaluation
   harness: a labelled set of questions per test repo, measuring
   retrieval hit rate and citation accuracy on every change. Without
   evals, retrieval tuning is vibes.

## 18. Interview questions

Short answers, the way I would give them out loud.

**What is RAG, and why not fine-tune instead?**
Retrieval-augmented generation: fetch relevant passages at question
time and condition the answer on them. Fine-tuning bakes knowledge
into weights — expensive to update, hard to cite, and the model still
cannot show its sources. For "answer questions about this repo, which
changed yesterday", retrieval wins on freshness, cost, and
verifiability.

**How does your retrieval work?**
Hybrid. TF-IDF lexical search plus embedding cosine search, merged
with reciprocal rank fusion. Lexical catches exact identifiers;
embeddings catch paraphrase. Fusion by rank avoids calibrating scores
across the two systems.

**Why reciprocal rank fusion instead of adding scores?**
The scores are not commensurable — different ranges, different
distributions, and they shift when you swap embedding backends. Ranks
are always comparable. RRF rewards chunks both methods like, which is
the signal I actually want.

**How do you stop hallucination?**
Three layers: retrieve first and only compose over retrieved text;
cite structurally from chunk metadata, not from model output; and
refuse before composing when retrieval confidence is too low. The
extractive default cannot hallucinate at all — it quotes.

**Why chunk at 1200 characters with overlap?**
Roughly a function or a few paragraphs: focused enough to match,
complete enough to answer from. Overlap stops ideas that straddle a
boundary from being split into two useless halves. Both numbers are
config, tuned by trying real questions.

**Hashing embeddings — are they any good?**
They capture token overlap, not meaning. They exist so the app runs
offline with no downloads and tests are deterministic. The semantic
mode is FastEmbed with BGE-small, local inference, same interface.
Being explicit about which mode is active matters more than pretending
the default is semantic.

**How does chat memory work without an LLM?**
The last 8 turns per session are kept. Follow-ups are detected
heuristically — short, or pronoun-heavy — and expanded with keywords
from recent questions and, when the follow-up points at a file, the
paths cited in recent answers. Then retrieval runs on the expanded
query. When an LLM is configured it also sees the history, so phrasing
resolves too.

**How do you support 8 LLM providers without 8 SDKs?**
Most providers speak the OpenAI chat-completions dialect. The
catalogue is data — endpoint, models, env var — and a `kind` field
dispatches the three wire formats that actually differ: OpenAI-style,
Anthropic Messages, and Sarvam's header variant. One httpx POST each.

**Where do API keys and GitHub tokens live?**
Process memory only. Never disk, logs, index, or responses — the API
exposes only a masked hint. Tokens are used for a single download;
keys are sent only to the selected provider and never carried across
a provider switch. Restart wipes everything. On a public demo I tell
users to run locally for real secrets.

**What happens when the LLM provider errors?**
The answer falls back to extractive composition with a note saying
why, and the engine label shows what actually answered. Chat never
fails because a provider did.

**How is it tested without network or keys?**
Seams: the GitHub fetcher is injectable, httpx is monkeypatched, the
default embedder is deterministic, and document fixtures are generated
in-test. 55 tests, fully offline. Several tests assert secrets appear
nowhere in any output.

**Why in-memory storage? When would that break?**
Thousands of chunks scan in milliseconds; an external store would be
infrastructure in search of a problem. It breaks at persistence
(restart loses state) and at multi-user scale. Qdrant mirroring is
already wired for vectors; SQLite for chunks/sessions is the next
step.

**What would you improve first?**
Structure-aware chunking with tree-sitter, then a cross-encoder
reranker, then an evaluation harness so retrieval changes are
measured instead of guessed. In that order because chunk quality
bounds everything downstream.

**How do citations stay accurate in LLM mode?**
The citation list in the response is built from retrieved chunk
metadata, not parsed from the model's text. The model is also
instructed to cite inline, but even if it forgets or fumbles, the
structural citations are correct.

**Biggest tradeoff you made?**
Defaulting to extractive, offline, in-memory everything. It caps
answer fluency and scale out of the box, in exchange for the project
running anywhere, free, with no keys — and every upgrade (semantic
embeddings, Qdrant, an LLM) being one setting away.

## 19. Glossary

- **Chunk** — a slice of a section, the unit of retrieval and
  citation. Here: ~1200 chars, line-aligned, with a locator.
- **Citation / locator** — where a chunk came from: path plus page,
  slide, sheet, or line range.
- **Confidence** — blended lexical/semantic score of the top result;
  compared against a threshold to decide answer vs refusal.
- **Context window** — how much text a model can consider at once;
  also, loosely, the recent history kept for a chat session.
- **Cosine similarity** — dot product of unit vectors; 1 = same
  direction, 0 = unrelated.
- **Cross-encoder / reranker** — a model that scores query+passage
  jointly; accurate, slow, used to reorder a short candidate list.
- **Embedding** — a vector representation of text where proximity
  reflects similarity of meaning (or, for hashing, of tokens).
- **Extractive answer** — an answer composed by quoting retrieved
  text, as opposed to generating new prose.
- **Grounding** — constraining an answer to retrieved sources.
- **Hallucination** — fluent output unsupported by any source.
- **Hybrid retrieval** — combining lexical and semantic search.
- **IDF** — inverse document frequency; rare terms weigh more.
- **Ingestion** — turning a source (repo, document) into indexed
  chunks.
- **Locator** — see citation.
- **OpenAI-compatible API** — the chat-completions request/response
  dialect many providers implement.
- **Overlap** — text shared between consecutive chunks so boundary
  content survives in at least one chunk.
- **RAG** — retrieval-augmented generation.
- **Reciprocal rank fusion** — merging ranked lists by summing
  `1 / (k + rank)` per list.
- **Section** — a parser's output unit (page, slide, sheet, file)
  before chunking.
- **Session memory** — the last N turns kept per chat session.
- **TF-IDF** — term frequency × inverse document frequency; classic
  lexical relevance scoring.
- **Top-k** — how many retrieved chunks are kept (here, 6).
- **Vector store** — a database/index for nearest-neighbour search
  over embeddings (here, in-memory or Qdrant).
- **Zipball** — a zip archive of a repo snapshot from GitHub's
  codeload service.

## 20. Suggested study path

Read in this order; each step assumes the previous ones.

1. `models.py` and `config.py` — the vocabulary and the knobs. Ten
   minutes, and everything else gets easier.
2. `chunking.py` with section 5 above. Then break it: set overlap to
   0, ingest a repo, and watch boundary questions fail.
3. `embeddings.py` and the TF-IDF half of `store.py`, with sections
   6-8. Recompute the worked examples, then find the same arithmetic
   in `_lexical_scores` and `search`.
4. `memory.py` with section 10. Trace "what about its tests?" through
   `rewrite_query` by hand.
5. `service.py` top to bottom — now the orchestration reads as a
   summary of everything you already understand.
6. `github_ingest.py` and `documents.py` with section 4. Note where
   the test seams are.
7. `llm.py` with sections 12-13. Compare the three wire formats; find
   every place a key could leak and check why it cannot.
8. `api.py`, `cli.py`, `app.py` — confirm they are thin. If you can
   explain why each handler is five lines, you have the architecture.
9. The tests, file by file, as executable documentation. Then write
   one test of your own for a behaviour you care about.

Experiments that teach more than re-reading:

- Ingest a repo you know well and ask questions you know the answers
  to. Note which fail, and whether retrieval or composition is at
  fault. The `rewritten_query` and `confidence` fields in the API
  response are your debugging tools.
- Switch `REPOMIND_EMBEDDINGS=fastembed` and re-ask paraphrased
  questions. Feel the difference semantic search makes.
- Lower `min_confidence` to 0 and ask off-topic questions. Watch
  confident nonsense appear. That is why the threshold exists.
- Configure two different LLM providers and compare answers and
  citation discipline on the same questions.
