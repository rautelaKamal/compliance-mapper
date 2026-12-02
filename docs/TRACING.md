# Tracing (LangSmith): live service only, off by default

Code: `compliance_mapper/tracing.py`. Tests: `tests/test_tracing.py` (no network).
Contract: `docs/CONTRACTS.md` section 7 ("tracing").

## In one paragraph

The live service (the LangGraph workflow behind the FastAPI app and the MCP server) can
send a trace of every mapping to LangSmith, so a slow or odd answer can be inspected
step by step. It is **off unless you switch it on** in the repo's `.env`. Scored runs
(`scripts/verify_candidates.py`, every eval) are **never** traced. When it is on,
**the rule texts you map leave this machine and are stored by LangSmith**, together with
the verifier's full prompts and answers.

## What gets traced (only when it is on)

`tracing.live_callbacks()` returns one `LangChainTracer`. The workflow passes it in the
`callbacks` of the config of every graph invoke. LangChain hands those callbacks down to
everything that runs inside the graph, including the chat model called inside a node
without any config (`llm_client.make_llm_call` → `structured.invoke(prompt)`). That is
tested with a real one-node LangGraph graph and a fake chat model
(`test_callbacks_reach_the_chat_model_inside_a_graph_node`).

One graph invoke is one trace: in `test_the_live_tracer_gets_every_run_of_one_graph_invoke`
the graph run, the node run and the model run all carry the same trace id. A trace holds:

- the query: the plain-English rule text, as sent to `POST /map` or `map_control`;
- the input and output of every node (the query, the candidate topics, the verifier's
  result, the proposal);
- the verifier LLM's full prompt (the rule text and the candidate topics' text) and its
  raw answer, with token usage;
- the reviewer's decision, including the reviewer's name and note: `review()` resumes the
  paused graph with the same callbacks (`compliance_mapper/workflow.py`), so every review
  is traced too. A decision saved straight to the store, when a run was not paused
  (`_save_directly`), is not a graph run and is not traced;
- runtime details langsmith adds to each run by default (SDK version, platform, Python
  version: `omit_traced_runtime_info` in langsmith 0.16.3 `Client`).

The LLM API key is not in the prompt. With a fake key, the key did not appear in what
LangChain attaches to a model run: the model's serialized form (`dumpd`), its invocation
parameters or its LangSmith parameters. Checked offline for both
`llm_client.make_chat_model` models (langchain-core 1.8.5, langchain-groq 1.2.1,
langchain-google-genai 4.5.3). This was a one-off check, not a test in this repo.

## How to switch it on

In the repo's `.env` (names listed in `.env.example`; read **only** from that file, never
from the shell):

| name | value | meaning |
|---|---|---|
| `LIVE_TRACING` | `on` / `off` / empty | the opt-in. Anything else makes `live_callbacks()` raise, so a typo like `yes` is noticed |
| `LANGSMITH_API_KEY` | your LangSmith key | needed. `LIVE_TRACING=on` without it logs a warning and traces nothing |
| `LANGSMITH_PROJECT` | a project name | optional; empty = `compliance-mapper-live` |
| `LANGSMITH_ENDPOINT` | an API URL | optional; empty = `https://api.smith.langchain.com`, langsmith 0.16.3's own default |

Then restart the live service: the callbacks are built once, at start-up. To switch it off,
set `LIVE_TRACING=off` (or remove the line) and restart.

Do **not** export `LANGSMITH_TRACING` (or `LANGCHAIN_TRACING_V2`, ...) instead. Those
switch on tracing for every LangChain call in every process started from that shell, a
scored run included, and the scored-run guard then refuses to run (see below).

## Why a scored run can never be traced

1. **Scored code never imports the tracing module.** `scripts/verify_candidates.py` and
   `compliance_mapper/llm_client.py` import neither `compliance_mapper.tracing` nor
   `langsmith` (checked on their source by
   `test_scored_run_code_never_imports_tracing`). No callbacks, no tracer.
2. **Nothing is put into the environment.** `tracing.py` does not import `os` (tested).
   It reads `.env` with `env_file.parse_env_text` and passes the key to an explicit
   `langsmith.Client`, so it cannot switch on LangChain's global tracing for the process
   or for a shell (`test_os_environ_is_unchanged`).
3. **The guard is unchanged.** A real scored run stops before any call while
   `LANGSMITH_TRACING`, `LANGSMITH_TRACING_V2`, `LANGCHAIN_TRACING`,
   `LANGCHAIN_TRACING_V2` or `LANGSMITH_GATEWAY` is set
   (`llm_client.BLOCKED_ENV_VARS`, `verify_candidates.refuse_blocked_env`; still in place:
   `test_the_guard_still_blocks_the_langsmith_variables`).
4. **The `.env` names switch nothing on by themselves.** `LIVE_TRACING` is our own name;
   langsmith does not read it. A `LANGSMITH_API_KEY` alone does not switch tracing on:
   langsmith 0.16.3 decides that from `LANGSMITH_TRACING_V2` / `LANGSMITH_TRACING` (and
   the `LANGCHAIN_` forms) only (`langsmith/utils.py`, `tracing_is_enabled`). So even if
   `.env` were loaded into a shell (`uv run --env-file .env`; `uv run` does not do that
   by default), nothing would be traced.

## What langsmith still reads from the shell

`make_tracer` passes the key, the API URL and the tracing mode (`"langsmith"`)
explicitly. langsmith 0.16.3 uses the environment only for arguments left as `None`, so
a shell `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT`, `LANGSMITH_TRACING_MODE`/`OTEL_*` or a
langsmith CLI profile cannot change where the traces go. Some settings have no such
argument here and are still read from the shell by langsmith itself. Do not set them in
the shell that starts the live service:

- `LANGSMITH_RUNS_ENDPOINTS` (or `LANGCHAIN_RUNS_ENDPOINTS`): sends a **copy of every
  run** to other endpoints ("replicas", `langsmith/run_trees.py`);
- `LANGSMITH_WORKSPACE_ID`: the workspace header;
- `LANGSMITH_TRACING_SAMPLING_RATE`, `LANGSMITH_HIDE_INPUTS`, `LANGSMITH_HIDE_OUTPUTS`:
  trace fewer runs, or blank their inputs/outputs.

## How traces are sent

Building the `langsmith.Client` makes no request in the calling thread. It starts
langsmith's background sender thread, which right away asks the server for its settings
(`GET /info`, with the key). Checked on langsmith 0.16.3 (`client.py` `Client.__init__`
and `Client.info`, `_internal/_background_thread.py` `tracing_control_thread_func`) and
observed with requests intercepted. Runs are put on a queue (`Client.create_run`) and
sent by that thread, so a request does not wait for LangSmith. When the process ends
normally, the sender thread sends what is still queued (it is not a daemon thread unless
`LANGSMITH_USE_DAEMON=true`).

Call `live_callbacks()` once at start-up and reuse the list: each call with tracing on
builds a new Client with its own sender thread.

## Cost

Quoted from LangSmith's pages, fetched 2026-12-03:

- <https://www.langchain.com/pricing>, Developer plan: "$0 / seat per month", "Maximum of
  1 seat (free)", "Up to 5k base traces / mo, then pay-as-you-go". Also: "Base traces have
  a shorter retention period of 14 days."
- <https://docs.langchain.com/langsmith/billing>: "Personal organizations are limited to
  5,000 free traces per month until a credit card is added."

So the free plan needs no card, and without a card it stops at 5,000 traces a month. This
project adds no card (everything free). Not verified: what happens to traces beyond 5,000
without a card (the pages do not say), the price per trace after that (the pricing page
gives none), and exactly how LangSmith counts a "trace" for billing. Our own count: one
graph invoke is one trace (see above), so about two per mapping: one for `/map`, one for
its review.
