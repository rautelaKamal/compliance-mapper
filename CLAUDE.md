# compliance-mapper — rules for every session

Takes one security rule in plain English (e.g. "All admin logins need an OTP"), maps it to
the matching topic(s) (CREs) in OWASP OpenCRE (https://opencre.org), and shows the linked
sections of other standards through those topics. Low-confidence results go to a human
review queue instead of guessing.

The core value is MEASUREMENT. OpenCRE's expert links between standard sections and topics
are the answer key. Every change is scored with recall@k and MRR against that key.

## Roadmap (4 weeks)

- **W1** data in Postgres + leakage check + defensible test set + plain embedding-search
  baseline + eval v1 (first recall@5). No LLM calls at all.
- **W2** Postgres full-text + hand-written RRF hybrid, bge-reranker, LLM verifier (Gemini
  free tier, Groq fallback, via LangChain, Pydantic structured output), confidence
  threshold, ablation table.
- **W3** LangGraph workflow (one query-rewrite retry, then human-review interrupt, state in
  Postgres), FastAPI (`/map`, `/review`), LangSmith tracing, published MCP server.
- **W4** Next.js UI, Docker, GitHub Actions eval gate, deploy, README, demo video.

Do not pull later-week work forward. Ask the owner before doing anything outside the
current week's scope.

## Code freeze (owner, 2026-12-09)

The mapper's code is frozen since CI went green on `92e0130` (2026-12-09). Change nothing
without the owner.

- Declared exception (owner, 2026-12-10): a UI-only polish in `ui/` (look and layout, Map
  page, Review queue, a new About page). No change to the API contract, retrieval, the
  verifier, scoring, `results/` or any number in a doc. The UI's security checks (host
  check, token forwarding, body limits, Sec-Fetch-Site check) stay as they are. The same
  exception covers, also on 2026-12-10, three copy fixes and dark mode (`ui/` only).
- Declared exception (owner, 2026-12-10), robustness, no behaviour change: the live
  service's connection pool checks a connection before handing it out
  (`check=ConnectionPool.check_connection` in `live_wiring.open_pool`), so a Postgres
  restart no longer turns into 500s (seen live on 2026-12-09). Same pools, connections and
  queries; retrieval, the verifier, scoring and `results/` are untouched.
- Declared exception (owner, 2026-12-10), the UI's 502 fix, `ui/lib/server/forward.ts` only:
  every request to the API sends `connection: close` (the UI keeps no idle connection: 0 s,
  below uvicorn's `timeout_keep_alive` of 5 s; Node's `fetch` default was 4 s, measured),
  and a GET that breaks at the connection level before any answer (ECONNRESET, EPIPE, a
  closed keep-alive connection, socket hang up) is sent once more. A POST is never retried.
  The host check, token forwarding, body limits and Sec-Fetch-Site check are unchanged.
  After this fix the code is frozen again, `ui/` included.

## Never add

Pinecone, FAISS, LlamaIndex, fine-tuning, Kubernetes, Redis.

One exception to fine-tuning (owner, 2026-12-05): **step 6**, the pre-declared fine-tuned
embedding model (`docs/STEP6.md`, declared in `docs/ABLATION.md`). Training runs on a free
Kaggle or Colab GPU (`step6/`). Its weights are never in git and never downloaded in tests
or CI; the CI eval gate stays on base `BAAI/bge-m3`. No other fine-tuning.

## Hard constraints

- **Machine**: M1 MacBook Air, 8 GB RAM. Load one model at a time. Batch embeddings
  (16–32). fp16 on MPS if available, else CPU. Report peak memory for model runs.
- **Money**: everything free, no credit card, no paid APIs.
- **Week-1 stack only**: Python 3.12 + uv, Postgres 17 + pgvector in Docker
  (`pgvector/pgvector:pg17`), sentence-transformers with `BAAI/bge-m3` (1024-dim dense),
  psycopg 3, pytest, ruff, mypy, GitHub Actions. HTTP via the standard library.
- **No invented facts**: never invent API endpoints, field names or numbers. Verify
  OpenCRE's API by calling it. What exists is recorded in `docs/opencre-data.md`. If
  something does not exist, say so and stop that branch of work.
- **Every number in any doc comes from a script in this repo** that anyone can re-run.
  Never write a result you did not produce. Generated docs say which script made them.
- **Explainable code**: the owner must be able to explain every line of the search and
  eval code in an interview. Small pure functions, no clever abstractions, no ORM, a
  plain-English docstring on each function saying what it does and why.
- No model-weight downloads in tests or CI (use the fake embedder). Exception: the
  reranker-tokenizer test downloads tokenizer files only (`tests/test_rerank_tokenizer.py`).
  Second exception (owner, 2026-12-03): the CI eval gate (`.github/workflows/eval-gate.yml`,
  `docs/EVAL-GATE.md`) downloads `BAAI/bge-m3` at the revision pinned in
  `compliance_mapper/eval_gate.py`, cached in GitHub Actions, and runs it offline
  (`HF_HUB_OFFLINE=1`). Its reference is built on the laptop on CPU in fp32, not fp16 on
  MPS, so it matches the CI runner. Tests never download weights.
- Licence (owner, 2026-12-03): no section text of ISO 27001, Cloud Controls Matrix or ETSI
  in any tracked file (`compliance_mapper/restricted.py`). Generated docs and fixtures
  print `[text omitted: licence]` instead. Known exception, accepted by the owner
  (2026-12-03): two ISO 27001 ids of the form `5.10 <title>` (OpenCRE gives two sections
  the id 5.10, so ingest appends the title) are case ids in the locked
  `splits/pool-iso-27001-cwe.json`, and every ISO run copies case ids into `results/`.
  Commits before `2807ac5` still hold some of those titles; the owner decided (2026-12-03)
  not to rewrite history. Every other source's licence and credit line: `NOTICE.md`; a
  new source gets a row there.

## Leakage rules (most important)

- When testing on standard X, the search index must NEVER contain X's sections or X's
  links. Topic text is built by `compliance_mapper/topic_text.py` with
  `exclude_standard=X`; embeddings are stored per variant `exclude:<X>`.
- Topic text = topic name + description (OpenCRE has none, see `docs/opencre-data.md`)
  + optionally text of OTHER standards' sections linked to the topic. Never text from
  the held-out standard.
- The answer key is expert links only (`link_type == "Linked To"`). Machine-made
  `"Automatically linked to"` links are never gold.
- Search must fail loudly if the `exclude:<X>` variant is missing — never fall back to a
  variant that contains X.
- Check `docs/leakage-report.md` before choosing or changing the test standard.

## Evaluation rules (binding: `docs/EVAL-RULES.md`)

- Read `docs/EVAL-RULES.md` before running or comparing any eval. It can only change
  with a dated change-log entry.
- Tune and compare on the **DEV** half only (`--split dev`). The **TEST** half
  (`--split test --final-test-run --reason ...`) is scored exactly once, at the end of the project, with the final
  settings, and never used to choose settings. Never regenerate `splits/*.json`.
- Headline = recall@5 on the NIST TEST half with its 95% CI; NIST query text =
  title + OSCAL statement. ASVS is the "easy case", reported separately.
- A change is an improvement only if the paired bootstrap 95% CI of the recall@5
  difference on DEV is entirely above zero (`scripts/compare_runs.py`).
- Near-miss and "XX-1 Policy and Procedures"-excluded numbers are diagnostics, never the
  headline.

## Where things are

- Shared formats and signatures: `docs/CONTRACTS.md` (change it only deliberately, and
  update all code that depends on it).
- Verified OpenCRE facts: `docs/opencre-data.md`.
- Raw API cache: `data/raw/` ; normalized JSONL: `data/processed/` (both gitignored).
- Eval outputs: `results/<run_name>.json`.

## Commands

```bash
uv sync                      # dev deps (no torch)
uv sync --extra embed        # adds sentence-transformers/torch for real embedding
uv sync --extra llm          # adds LangChain/Pydantic for the LLM verifier (step 4)
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
docker compose up -d --wait  # Postgres 17 + pgvector on localhost:5433
docker compose --profile api up -d --wait   # also the API image on localhost:8000 (docs/DOCKER.md)
cd ui && npm ci && npm run lint && npm run typecheck && npm test && npm run build   # review UI
uv run python -m scripts.run_eval --standard "NIST 800-53 v5" --run-name <name> \
  --backend db --embedder bge-m3 --split dev --query-text title+statement
uv run python -m scripts.compare_runs results/A.json results/B.json   # paired CI
uv run python -m scripts.verify_candidates --dry-run   # LLM verifier: exact call count, no calls
```
