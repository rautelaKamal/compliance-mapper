# Contracts (weeks 1-3)

These formats are shared by ingestion, database, eval and leakage code. Change them only
deliberately and update every user. Field names below for OpenCRE come from real API
responses recorded in `docs/opencre-data.md` — do not add fields that do not exist there.

## 0. Shared code that already exists (Phase 0) — use it, don't copy it

| Module | What it gives you |
|---|---|
| `compliance_mapper/config.py` | `database_url()`, path constants `RAW_DIR`, `PROCESSED_DIR`, `RESULTS_DIR`, `TOPICS_JSONL`, `SECTIONS_JSONL` |
| `compliance_mapper/records.py` | `Topic`, `Section`, `Link` dataclasses; `read_topics()`, `read_sections()`, `write_jsonl()`; `EXPERT_LINK = "Linked To"` |
| `compliance_mapper/topic_text.py` | `build_topic_text(topic, sections, exclude_standard)` and `variant_name(exclude_standard)` — the ONLY place topic text is built |
| `compliance_mapper/embedding.py` | `Embedder` protocol, `FakeEmbedder` (tests), `BgeM3Embedder` (real, lazy import) |
| `compliance_mapper/memory.py` | `peak_rss_mb()`, `mps_allocated_mb()` for peak-memory reports |
| `tests/fixtures/tiny/` | `topics.jsonl`, `sections.jsonl` — a tiny dataset in the contract format |

## 1. Ingestion JSONL (written to `data/processed/`)

UTF-8, one JSON object per line, sorted by key fields so files are deterministic.

### `topics.jsonl` — one line per CRE, sorted by `cre_id`

```json
{"cre_id": "616-305", "name": "Development processes for security", "description": null,
 "parent_cre_ids": ["155-155"], "related_cre_ids": ["..."], "tags": ["family:standard"]}
```

| field | type | source in API |
|---|---|---|
| `cre_id` | str | CRE `id` (format `NNN-NNN`) |
| `name` | str | CRE `name` |
| `description` | str \| null | OpenCRE CREs have **no description field** (verified). Always `null` unless the API is shown to provide one. |
| `parent_cre_ids` | list[str], sorted | CRE links with `ltype == "Is Part Of"` (this CRE's parents) ∪ CREs that list this one under `ltype == "Contains"` |
| `related_cre_ids` | list[str], sorted | CRE links with `ltype == "Related"` |
| `tags` | list[str] | CRE `tags` |

### `sections.jsonl` — one line per standard section, sorted by (`standard_name`, `section_id`)

```json
{"standard_name": "ASVS", "section_id": "V1.1.1",
 "section_text": "Verify the use of a secure software development lifecycle ...",
 "hyperlink": "https://github.com/OWASP/ASVS/...", "opencre_doc_id": "ASVS:V1.1.1:...",
 "links": [{"cre_id": "616-305", "link_type": "Linked To"}]}
```

| field | type | source in API |
|---|---|---|
| `standard_name` | str | standard doc `name` (e.g. `"ASVS"`, `"NIST 800-53 v5"`) |
| `section_id` | str | `sectionID` if non-empty, else `section`. Must be unique within a standard; ingestion merges exact duplicates (same id, same text → union of links). Real collisions (same id, different text — seen in ENISA, ETSI, ISO 27001, MITRE ATLAS, NIST AI 100-2) get `section_id = "<section_id> <section_text>"`; every renamed key is listed in `docs/data-summary.md`. |
| `section_text` | str | `section` (may be only a title, e.g. `"CM-2 BASELINE CONFIGURATION"`); `""` if absent |
| `hyperlink` | str \| null | `hyperlink` |
| `opencre_doc_id` | str | the doc's `id` field, kept for traceability |
| `links` | list of `{cre_id, link_type}`, sorted | links whose `document.doctype == "CRE"`; `link_type` = `ltype` verbatim (seen: `"Linked To"`, `"Automatically linked to"`) |

## 2. Postgres schema (`migrations/001_core.sql`)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE topics (
    cre_id          text PRIMARY KEY,
    name            text NOT NULL,
    description     text,
    parent_cre_ids  text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE standard_sections (
    standard_name   text NOT NULL,
    section_id      text NOT NULL,
    section_text    text NOT NULL,
    hyperlink       text,
    text_search     tsvector GENERATED ALWAYS AS (to_tsvector('english', section_text)) STORED,
    PRIMARY KEY (standard_name, section_id)
);

CREATE TABLE section_topic_links (
    standard_name   text NOT NULL,
    section_id      text NOT NULL,
    cre_id          text NOT NULL REFERENCES topics (cre_id),
    link_type       text NOT NULL,
    PRIMARY KEY (standard_name, section_id, cre_id, link_type),
    FOREIGN KEY (standard_name, section_id) REFERENCES standard_sections (standard_name, section_id)
);

-- One row per (topic, text variant, model). variant = 'exclude:<standard_name>'.
CREATE TABLE topic_embeddings (
    cre_id          text NOT NULL REFERENCES topics (cre_id),
    variant         text NOT NULL,
    model           text NOT NULL,
    topic_text      text NOT NULL,
    text_search     tsvector GENERATED ALWAYS AS (to_tsvector('english', topic_text)) STORED,
    embedding       vector(1024) NOT NULL,
    PRIMARY KEY (cre_id, variant, model)
);
CREATE INDEX topic_embeddings_hnsw ON topic_embeddings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX topic_embeddings_fts ON topic_embeddings USING gin (text_search);
CREATE INDEX standard_sections_fts ON standard_sections USING gin (text_search);
```

Migrations are plain SQL files applied in filename order and recorded in a
`schema_migrations(filename text primary key, applied_at timestamptz)` table.

Week 3 adds `migrations/002_mappings.sql`: one `mappings` row per live mapping (the review
queue and the saved decisions; written only by `compliance_mapper/decisions.py`).
`migrations/003_mapping_provenance.sql` (2026-12-09) adds two nullable columns to it,
`embedding_model` and `prompt_version`: copies of the proposal's fields of the same names
(section 7), which CHECK constraints keep equal to the proposal JSON. Rows saved before
003 keep `NULL` in both: pre-6b rows, made by the live service before step 6b went live
(base `BAAI/bge-m3`, prompt v3), which did not record them. (Step 6b went live in
`285ad72`, a few hours before 003; the project's database held no mapping at all when 003
was applied on 2026-12-09, so no step-6b mapping has `NULL`.) The
LangGraph checkpointer's own tables (`checkpoints`, `checkpoint_blobs`,
`checkpoint_writes`, `checkpoint_migrations`) are created in the same database by
`PostgresSaver.setup()` when the live service starts, not by our migrations.

## 3. Eval case (`compliance_mapper/eval_cases.py`, JSON/JSONL)

```json
{"case_id": "ASVS:V1.1.1", "standard_name": "ASVS", "section_id": "V1.1.1",
 "query_text": "Verify the use of a secure software development lifecycle ...",
 "gold_cre_ids": ["616-305"]}
```

- One case per section of the held-out standard that has non-empty `section_text` and at
  least one **expert** link (`link_type == "Linked To"`).
- `case_id` = `f"{standard_name}:{section_id}"`; `query_text` = `section_text`;
  `gold_cre_ids` = sorted unique CRE ids of its expert links.
- Cases are sorted by `case_id`.

## 4. Search

```python
SearchFn = Callable[[str, int, str], list[tuple[str, float]]]


def search(query_text: str, k: int, exclude_standard: str) -> list[tuple[str, float]]:
    """Return up to k (cre_id, score) pairs, best first."""
```

- `score` = cosine similarity (higher is better). Sorted by score desc, ties by `cre_id` asc.
- Returns exactly `min(k, number_of_topics_in_variant)` results (no silent loss from
  approximate-index filtering).
- Reads only rows with `variant == variant_name(exclude_standard)` (= `"exclude:<X>"`).
  If that variant has no rows, raise `ValueError` — never fall back.
- The DB implementation is built by
  `compliance_mapper.search.make_db_search(conn, embedder, model_name) -> SearchFn`.

## 5. Topic text (leakage rule, implemented in `compliance_mapper/topic_text.py`)

`build_topic_text(topic, sections, exclude_standard)` =
topic `name`, then `description` if not null, then the `section_text` of sections linked
to the topic by an **expert** link, from standards **other than** `exclude_standard`,
de-duplicated, ordered by (`standard_name`, `section_id`), joined by newlines, cut at
`max_chars` (default 2000). The held-out standard's sections never appear.

## 6. Eval result file (`results/<run_name>.json`)

```json
{"run_name": "...", "config": {"search": "...", "model": "...", "standard": "...", "k_max": 10},
 "metrics": {"n_cases": 0, "recall@1": 0.0, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0},
 "metrics_ci": {"recall@1": [0.0, 0.0], "recall@5": [0.0, 0.0], "recall@10": [0.0, 0.0], "mrr": [0.0, 0.0]},
 "ci_method": {"method": "percentile bootstrap over cases", "n_resamples": 1000, "seed": 20261129, "level": 0.95},
 "cases": [{"case_id": "...", "gold_cre_ids": ["..."], "retrieved": [["cre_id", 0.0]],
            "first_hit_rank": null}]}
```

- recall@k (per case) = |gold ∩ top-k| / |gold|; reported value = mean over cases.
- MRR = mean over cases of 1 / (rank of first gold topic), 0 if none in the top `k_max`.
- JSON written with sorted keys and 2-space indent so re-runs diff cleanly.
- `metrics_ci` (added in week-2 step 0.3): 95% percentile-bootstrap interval of each metric
  over cases, 1,000 resamples, fixed seed (`compliance_mapper/bootstrap.py`). Two runs on the
  same cases are compared with `scripts/compare_runs.py` (paired bootstrap of per-case
  differences).

## 7. Live service (week 3)

Shared types: `compliance_mapper/live_models.py` (Pydantic). The workflow, the HTTP API
and the MCP server all speak them, so each is built and tested on its own with fakes.

The live service runs the adopted step 6b (owner, 2026-12-09, after the final TEST run):
step 1b's retriever with the fine-tuned bge-m3 of seed 1, then step 5's verifier (prompt
v4). `LIVE_EMBEDDING=base` in `.env` swaps in the public `BAAI/bge-m3` for a clone
without the owner's Hugging Face token (step 5's configuration); missing, empty or
`finetuned` keeps step 6b, any other value stops the start, and the start-up log says
which is active. `VerifierResult` and `MappingProposal` carry `none_fit: bool | None`
(default `None`): `true` when the verifier says none of the candidates fits, `false` when
at least one does, `None` with no usable verifier answer and in proposals saved before the
field existed. `MappingProposal` also carries `embedding_model: str | None` (the name the
live index rows are stored under: `"step6-seed1"` or `"BAAI/bge-m3"`) and
`prompt_version: str | None` (`"v4"`). The workflow sets both on every new proposal; they
are `None` only in proposals saved before they existed (2026-12-09, migration 003), i.e.
before step 6b went live.

| piece | module | gets (injected) | gives |
|---|---|---|---|
| live index | `topic_text.LIVE_VARIANT` = `"live:all-standards"`, rows under model `step6-seed1` (or `BAAI/bge-m3` for base) | — | topic text with **every** standard's expert-linked sections, embedded with the active model; used only by the live service, never by an eval (eval code only ever builds `exclude:<X>`) |
| embedding model | `live_wiring.live_embedding()`, `live_model.py` | `LIVE_EMBEDDING` from the repo `.env`; fine-tuned: the local folder `data/models/step6-seed1/` (from `scripts.fetch_step6_model --seed 1`, read token `HF_TOKEN` from `.env`); base: `BAAI/bge-m3` in the local Hugging Face cache | the embedder and its index model name. Fine-tuned (default): seed 1's bge-m3, checked at start (pinned SHA-256 of the weights, every file against the training manifest); base: checked in the cache. Loaded on the first mapping; a missing or different model stops the start, never a fallback to the other model, never a download |
| retrieve | `live.make_retrieve(...)` | DB connection, embedder | `RetrieveFn`: query → top 10 `Candidate`s (step 1b over the live variant) |
| verify | `live.make_verify(...)` | LLM calls in order (Groq; Gemini 3.6-flash follows only if `.env` says `LIVE_GEMINI_FALLBACK=on`), each answering in prompt v4's schema | `VerifyFn`: (query, candidates) → `VerifierResult` (prompt v4, final order as in step 4, plus `none_fit`; an answer without a true/false `none_fit` is malformed and the next LLM is tried) |
| topic lookup | `live.make_topic_lookup(...)` | DB connection | `TopicLookup`: cre_id → `TopicDetail` or None; each section's text passes through `restricted.shown_text` (full text only for allow-listed standards; `docs/API.md`) |
| workflow | `workflow.py` (LangGraph) | `RetrieveFn`, `VerifyFn`, threshold, topic-exists check, checkpointer, decision store, embedding model name and prompt version (required: written into every proposal) | `MappingWorkflow`: `start`, `pending`, `review` |
| HTTP API | `api.py` (FastAPI) | `MappingWorkflow`, `TopicLookup`, the API token (`MAPPER_API_TOKEN` from the repo `.env`, at least 32 characters) | `POST /map`, `GET /review`, `POST /review/{thread_id}`, `GET /topics/{cre_id}` (each needs `Authorization: Bearer <token>`, else 401), `GET /health` (no token) |
| MCP server | `mcp_server.py` | `MappingWorkflow`, `TopicLookup` | tools `map_control` (its result has `none_fit`, when true the review note says so first, and `embedding_model` and `prompt_version`), `get_topic` |
| remote MCP server (week 4) | `mcp_remote.py` | the deployed API's base URL (HTTP, standard library) and its token (`COMPLIANCE_MAPPER_API_TOKEN`, sent when set; the API needs it) | the same two tools, same names, descriptions and result types; `RemoteWorkflow` implements only `start` (`POST /map`) |
| review UI (week 4) | `ui/` (Next.js) | the API's base URL and token (`MAPPER_API_URL`, `MAPPER_API_TOKEN`, both server-side only) | `ui/lib/api-types.ts` mirrors `live_models.py` and `api.py` by hand: change them together |
| tracing | `tracing.py` | the repo `.env` | LangChain callbacks for the live service only |

Rules:
- `config.LIVE_AUTO_ACCEPT_THRESHOLD` is `None` (no scored step reached a threshold), so
  every mapping is a `PendingReview`. With a threshold, auto-accept would follow step 5's
  rule (`verifier.is_auto_accepted`): never when `none_fit` is true. `SavedDecision.action == "auto_accept"` exists for later:
  it saves the top candidate only (`cre_ids = [top]`, reviewer `"auto"`).
- The workflow's topic check is a plain `Callable[[str], bool]` (`live.make_topic_exists`).
- The real parts are put together in one place, `live_wiring.build_live_services()`.
- The store (`mappings` table) is the record of truth. If a mapping is pending but its
  run is not paused (a save or checkpoint write failed half-way), `review()` saves the
  checked decision straight to the store, so nothing stays stuck in the queue.
- `verifier_error` keeps only the error type and HTTP status of a provider error, never
  its message (it can name the account), because it is stored, returned and traced.
- The roadmap's "one query-rewrite retry" before the human-review pause (CLAUDE.md,
  week 3) is **not built: unmeasured, adds an LLM call** (owner, 2026-12-03). Step 5's
  `none_fit` is the signal it would retry on (README, future work).
- `ReviewDecision`: `accept` confirms ids among the proposal's candidates; `reject` has
  no ids; `correct` names any existing topic ids. The workflow raises
  `InvalidDecisionError`, `UnknownThreadError` or `AlreadyDecidedError`.
- Scored runs never use the live service: no fallback, no tracing, no live variant.
