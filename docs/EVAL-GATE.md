# CI eval gate

The workflow `.github/workflows/eval-gate.yml` fails the build when the adopted retriever
(**step 1b**: dense bge-m3 + Postgres full-text on the query's first line, fused with RRF
k=60, depth 50; `docs/ABLATION.md`) gets worse on a small, fixed DEV subset.

Code: `compliance_mapper/eval_gate.py` (rules and checks), `scripts/eval_gate.py` (commands).
Tests: `tests/test_eval_gate.py` (fake embedder, no model download). Committed fixture and
reference: `eval_gate/`. This page holds no result numbers: the reference value is written
to `eval_gate/reference.json` by `scripts/eval_gate.py build-reference`.

## The rule

The gate measures **recall@5 over all gate cases together** and

- **passes** if `measured >= reference - tolerance` (both rounded to 6 decimals, like every
  metric in `results/`), with a slack of 2e-6 (`ROUNDING_SLACK`) so the three roundings can
  never fail a loss of exactly one case (`tests/test_eval_gate.py` checks every possible
  82-case reference); a loss of 1.01 cases always fails;
- **fails** (exit 1) otherwise;
- **refuses** (exit 2, nothing measured) if its inputs cannot be trusted: a case that is
  not DEV, a TEST-half section or a restricted standard's section in the fixture, a subset
  that is not the rule's, a fixture file that differs from the one the reference was made
  from, a topic text with no committed vector, another model or revision, or
  `HF_HUB_OFFLINE` not set.

It prints the measured value, the reference, the tolerance, the threshold, PASS/FAIL, each
standard's value, and every case whose recall@5 changed since the reference.

## Which cases (fixed on 2026-12-03, before any gate number existed)

- Source: the **DEV half** of the committed split files only (`splits/*.json`; never
  regenerated, `docs/EVAL-RULES.md` section 4).
- Rule, per standard: sort its DEV case ids by `sha256("eval-gate-2026-12-03:<case_id>")`
  and keep the first n (`select_gate_case_ids`). A hash, not `random`, so the choice never
  depends on the Python version.
- **N = 82**: combined DEV (NIST dev 150 + ISO 27001 dev 46 + CWE dev 58 = 254 cases, the
  decision set of `docs/EVAL-RULES.md` section 6) scaled to 100 with each standard's share
  kept (NIST 59, ISO 27001 18, CWE 23), then **ISO 27001 dropped** (owner, 2026-12-03: its
  text may not be committed; see below): **NIST 800-53 v5 59, CWE 23** (`GATE_COUNTS`).
  Each standard's pick is its own, so NIST and CWE keep the same cases. Query text as in
  the scored runs: NIST = title + OSCAL statement, CWE = OpenCRE section text.
- Why this size: one case is 1/82 of recall@5, so the gate notices a net loss of two cases,
  while 82 queries stay cheap on a CPU runner. It is a regression alarm, not a new
  measurement: DEV numbers and their CIs still come from `scripts/run_eval.py` on all 254
  DEV cases (ISO 27001 included; its text stays local).
- Enforcement: `check` re-derives the subset from `splits/*.json` and refuses unless the
  committed cases are exactly that subset and every one is a DEV case. Refusal messages
  give counts only, never case ids, so no TEST case text can reach a CI log.

## No TEST-half data in CI

The index of a scored run holds the text of other standards' sections, including sections
that are TEST cases of another split (for example, ISO 27001 TEST sections are in the
`exclude:NIST 800-53 v5` index). Their text is a TEST query and their links are a TEST
answer key, so the gate fixture **leaves out every section that is a TEST case of any split
file** (`fixture_sections`), and `check` refuses a fixture that holds one.

The fixture also **leaves out every section of ISO 27001, Cloud Controls Matrix and ETSI**
(`fixture_sections`, `compliance_mapper/restricted.py`): the owner decided on 2026-12-03
that their text may not be committed.

Consequence: the gate's index is step 1b's index **minus those sections**, so the gate value
is not comparable with the numbers in `docs/ABLATION.md`. It is only compared with its own
reference, made from the same fixture by the same code.

## Same code path as a scored run

`check` and `build-reference` both call `compliance_mapper.eval_gate.measure`, which uses the
functions a scored run uses: `loader.load_records` → `embed_topics.embed_variant` (topic text
from `topic_text.build_topic_text`, one `exclude:<X>` variant per gate standard) →
`hybrid.make_hybrid_search` with `first_line` and the module defaults → `runner.run_eval`
(which refuses cases of another standard than the held-out one). It always works in a
**throwaway database** created and dropped through the server's `postgres` maintenance
database, never in `compliance_mapper`.

**Topic vectors are committed** (`eval_gate/vectors.npy`, one float32 row per distinct topic
text of the two variants (`exclude:NIST 800-53 v5`, `exclude:CWE`), keyed by the text's SHA-256 in `eval_gate/vectors.json`). In CI,
`embed_variant` gets them from `LookupEmbedder`; query vectors are computed live by the real
model. Why committed vectors and not "embed every run, cache the vectors":

- every run costs the same; there is no slow cache-miss run (GitHub evicts caches not used
  for a week, and pull requests get their own cache scope);
- the reference and CI use byte-identical topic vectors, so the only machine difference
  left is the query vectors, which is what lets the tolerance stay at one case;
- a change to topic text cannot be silently re-embedded: its text has no vector, so the
  gate refuses until the reference is rebuilt (and the change is scored on DEV).

The cost: the real model's topic-embedding run is not repeated in CI (the query side
exercises the same `BgeM3Embedder`), and the vectors file is a binary in git.

## The model in CI

- `BAAI/bge-m3` at commit `5617a9f61b028005a4858fdac845db406aefb181` (`MODEL_REVISION`:
  `refs/main` in the local Hugging Face cache). Which files the scored runs read is not
  recorded (the cache also holds a converted `model.safetensors` from the Hub's
  `refs/pr/130`), so the gate never compares with their numbers: its reference is built
  from exactly these pinned files, and CI compares only with that. It is fetched with
  `huggingface_hub.snapshot_download(repo_id, revision=<commit>, allow_patterns=MODEL_FILES)`,
  which never follows a moving branch and fetches only the files sentence-transformers
  reads (not the ONNX copy or the images in the same repo). The model is then loaded from
  that local folder by the project's `BgeM3Embedder` on **CPU, fp32**, max length 512,
  batch size 16.
- Cache: `actions/cache/restore` then, on a miss only, `download-model` and
  `actions/cache/save` right away (so a failing gate still leaves the model cached). Path
  `~/.cache/huggingface/hub` (`HF_HUB_CACHE`); key `hf-<os>-bge-m3-<revision>`, so a new
  revision never reuses an old cache.
- The gate step runs with `HF_HUB_OFFLINE=1`: no Hub request at all. No LLM, no OpenCRE, no
  LangSmith is imported or called.

## Why the gate stays on base `BAAI/bge-m3` (owner, 2026-12-09)

Since the final TEST run the live service runs step 6b, whose retriever embeds with the
fine-tuned bge-m3 of seed 1 (`compliance_mapper/live_model.py`), unless `.env` says
`LIVE_EMBEDDING=base` (the public base model, for a clone without the owner's token;
README, "Which embedding model"). The gate keeps measuring step 1b with the base model,
on purpose:

- **The weights are private and CI has no secrets.** They live only in the owner's
  private Hugging Face repo, and CLAUDE.md (owner, 2026-12-05) says they are never in git
  and never downloaded in tests or CI. No workflow in `.github/workflows/` uses a secret,
  and the gate runs on every pull request; giving it the read token would put a
  credential for private weights into the CI of a public GitHub repository.
- **What it guards is the code both models share.** The gate is a regression alarm for
  the scored retrieval code: topic text, the leakage rule, dense and full-text search,
  RRF fusion and the eval runner. Step 6b's scored runs used that same code; only the
  vectors differ, so a code change that breaks retrieval shows up with the base model
  too. The live service's own pieces (the live index's text and `live.live_ranking`)
  are not run by the gate; they are covered by the unit tests.
- **The fine-tuned weights cannot drift silently anyway.** They are pinned by SHA-256:
  the live service checks the pin (and every file against the training manifest) at
  start and refuses other weights, and their live index can only be built with them
  (`scripts.embed_topics --live`). The TEST run recorded the same pin in
  `results/test/` (`embed_weights_sha256`).
- **Its value was never comparable with the scored numbers**: it uses a fixture without
  restricted or TEST-half sections and is compared only with its own reference (above).

What it therefore does not check: retrieval quality with the fine-tuned model, and the
LLM verifier (no LLM call in CI). Those were measured once, in the scored DEV and TEST
runs (`docs/ABLATION.md`, `docs/TEST-RESULTS.md`).

## Tolerance: one case's worth (1/N, N = 82)

The reference is made with the same committed topic vectors and the same CPU fp32 model, so
the only difference between the lead's run and CI is floating-point rounding of the query
vectors on two different CPUs (and of pgvector's distance). That can only flip a near-tie
between two topics; one case's worth absorbs one such flip. Two cases lost is a fail. The
tolerance is computed in code (`tolerance_for`) and `check` refuses a `reference.json`
whose tolerance differs. Changing it needs an owner decision.

## Commands

Lead, once, on the laptop (heavy jobs one at a time):

```bash
uv run python -m scripts.eval_gate build-fixture     # no model: data/processed -> eval_gate/
uv sync --all-extras   # a plain sync is exact: extras not named would be uninstalled
uv run python -m scripts.eval_gate download-model    # pinned files; nothing if already cached
HF_HUB_OFFLINE=1 uv run python -m scripts.eval_gate build-reference   # real model, CPU fp32
HF_HUB_OFFLINE=1 uv run python -m scripts.eval_gate check   # must print PASS
```

`download-model` is the only command that uses the network. `build-reference` embeds every
distinct topic text once and records the run's timings and peak memory in
`eval_gate/reference.json`.

## When the gate fails or refuses

- **FAIL**: retrieval got worse on the gate cases. The printed case list shows which. Fix the
  change, or, if the change is wanted, score it on all DEV cases first
  (`docs/EVAL-RULES.md` section 6) and rebuild the reference only after it is adopted.
- **REFUSED, "no committed vector"**: topic text changed. Same as above: score on DEV, then
  rebuild the reference.
- **Rebuilding**: delete `eval_gate/reference.json`, re-run `build-fixture` (only if the data
  or the splits changed) and `build-reference`, and commit `eval_gate/` with the reason.
- A gain above the reference prints a note; it is not a claim of improvement.

## Third-party text in `eval_gate/`

`eval_gate/sections.jsonl` and `eval_gate/cases.jsonl` hold OpenCRE topic names and short
section texts of the standards OpenCRE links (most are titles; ASVS sections are full
requirements; NIST queries add the official control statement). The exact number of
sections and characters per standard is in `eval_gate/manifest.json` (`text_by_standard`),
written by `build-fixture`. Sources and terms checked on 2026-12-03:

| source | terms found |
|---|---|
| OpenCRE topic names and links | repository licensed CC0 1.0 (<https://github.com/OWASP/OpenCRE/blob/main/LICENSE>). CC0 covers OpenCRE's own work, not the standards' texts it quotes. |
| NIST SP 800-53 titles, OSCAL statements, other NIST SPs | works of NIST employees are not subject to copyright in the US; foreign rights reserved, with a worldwide royalty-free right to reprint granted; NIST asks for attribution (<https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications>). OSCAL content: public domain / CC0 (`docs/opencre-data.md`). |
| CWE | free to use; copies must reproduce MITRE's copyright designation and the licence (<https://cwe.mitre.org/about/termsofuse.html>). |
| OWASP ASVS 4.0.3 | CC BY-SA 3.0: attribution, licence notice, share alike (the v4.0.3 frontispiece and <https://github.com/OWASP/ASVS/blob/v4.0.3/LICENSE.md>; the master branch, a later version, is CC BY-SA 4.0). |
| ISO/IEC 27001 control titles | **left out.** ISO: "All ISO publications are also protected by copyright ... Any unauthorized use such as copying, scanning or distribution is prohibited" (<https://www.iso.org/copyright.html>). |
| Cloud Controls Matrix, ETSI | **left out**: not cleared for redistribution. |

Owner decision (2026-12-03): commit the fixture without ISO 27001, Cloud Controls Matrix
and ETSI (`compliance_mapper/restricted.py`). The other sources in the fixture (ENISA,
BIML, MITRE ATLAS, NIST AI 100-2 and the other OWASP projects) were checked on 2026-12-03:
none forbids reuse; licences, credit lines and open questions are in `NOTICE.md`.

Attribution for the committed text: CWE™ content © The MITRE Corporation, used under the
CWE Terms of Use (<https://cwe.mitre.org/about/termsofuse.html>). OWASP ASVS text © the OWASP
ASVS project, version 4.0.3 licensed CC BY-SA 3.0 (<https://creativecommons.org/licenses/by-sa/3.0/>);
the fixture keeps only expert-linked requirements of the DEV half, unchanged. NIST text:
National Institute of Standards and Technology, republished courtesy of NIST. Topic names
and links: OWASP OpenCRE (<https://opencre.org>), CC0 1.0.
