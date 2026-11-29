# What OpenCRE's API actually provides

Verified by calling the live API on 2026-11-29 (Phase 0 probes). Agent A extends this
with a full crawl. Anything not listed here has not been verified.

## Endpoints checked

| URL | Result |
|---|---|
| `GET /rest/v1/` | 200, returns the HTML web app shell — **not** an API index |
| `GET /rest/v1/standards` | 200, JSON list of 25 standard names |
| `GET /rest/v1/standard/<name>?page=N` | 200, `{"page", "total_pages", "standards": [...]}` — 20 docs per page (ASVS: 14 pages, CWE: 45, NIST 800-53 v5: 15) |
| `GET /rest/v1/standard/OpenCRE?page=1` | "Resource Not found" although `OpenCRE` is in the standards list |
| `GET /rest/v1/all_cres?page=N&per_page=M` | 200, `{"data", "page", "total_pages"}` (per_page=5 → 105 pages; per_page=50 → 11 pages) |
| `GET /rest/v1/id/<cre_id>` | 200, `{"data": <CRE doc>}` |
| `GET /rest/v1/root_cres` | 200, `{"data": [...]}` |
| `GET /rest/v1/cre_csv` | 200 `text/csv`, ~30 KB: the CRE hierarchy as columns `CRE 0..CRE 4` (`id|name`) plus `standard|name,id,hyperlink` columns |

## Fields seen

**CRE (topic) document**: `doctype` (`"CRE"`), `id` (e.g. `"616-305"`), `name`, `tags`,
`links`. **There is no `description` field** — not in `all_cres` (50 sampled) and not in
`/id/<cre_id>`. So topic text cannot include an official description.

CRE→CRE link `ltype` values seen: `Contains`, `Is Part Of`, `Related`.
CRE→Standard link `ltype` values seen: `Linked To`, `Automatically linked to`.

**Standard section document**: `doctype` (`"Standard"`), `id` (composite string
`name:sectionID:section:hyperlink`), `name` (standard name), `sectionID` (may be `null`,
e.g. NIST 800-53 v5), `section` (text — a full requirement for ASVS, only a title for
NIST 800-53 and CWE), `hyperlink`, `tags`, `links`.

Standard→CRE link `ltype` values seen: `Linked To` (ASVS, NIST 800-53 v5, CWE) and
`Automatically linked to` (CWE). Only `Linked To` is treated as an expert link.

## Standards listed by `/rest/v1/standards`

NIST 800-53 v5, OWASP Cheat Sheets, MITRE ATLAS, SAMM, OWASP Top 10 2021, ETSI, CWE,
OWASP Top10 for LLM, ISO 27001, NIST SSDF, Secure Headers, BIML, OWASP Proactive Controls,
ASVS, NIST AI 100-2, Cloud Controls Matrix, OWASP AI Exchange, NIST 800-63,
OWASP Web Security Testing Guide (WSTG), CAPEC, ENISA, OWASP Top10 for ML,
DevSecOps Maturity Model (DSOMM), PCI DSS, OpenCRE.

## Full crawl findings (Agent A, 2026-11-29)

Crawled with `uv run python -m scripts.fetch_opencre` (≥1 s between requests, User-Agent
`compliance-mapper/0.1`, retry with backoff on 429/5xx/timeouts, every response cached
under `data/raw/`), then `scripts.normalize_opencre` and `scripts.make_data_summary`.
**All counts below are produced by those scripts and printed in `docs/data-summary.md`**;
re-run them to reproduce. Items marked _(manual probe)_ were single calls made while
exploring and are not repeated by the scripts.

### Endpoints and paging

| URL | What we got |
|---|---|
| `GET /rest/v1/all_cres?page=N&per_page=100` | 6 pages, 522 CREs, no CRE on two pages. Asking for `per_page=1000` still returned 100 per page with `total_pages` 6 — **the server caps per_page at 100** _(manual probe)_. `page` comes back as a number. |
| `GET /rest/v1/standard/<name>?page=N` | Works for 24 of the 25 listed names; page counts per standard are in `docs/data-summary.md`. `page` comes back as a **string** (`"1"`), `total_pages` as a number. |
| `GET /rest/v1/standard/OpenCRE?page=1` | HTTP **404**, body `Resource Not found` (recorded in `data/raw/crawl-status.json`). Not retried, not crawled. |
| `GET /rest/v1/standard/<name>?format=csv` | HTTP **503** Heroku "Application Error" page after ~40 s, three times (ASVS, OWASP Top 10 2021, SAMM) _(manual probe)_. No CSV export of standard sections was obtained. |
| `GET /rest/v1/cre_csv` | 200 `text/csv`. Columns `CRE 0`..`CRE 4`, `standard\|name`, `standard\|id`, `standard\|hyperlink`. **The `standard\|...` columns are empty in every row**, so this CSV contains the CRE hierarchy only — no sections and no section links. |
| `GET /rest/v1/id/<cre_id>` | Not needed: every CRE id that any section links to is already in `/all_cres`. |

### Which source is complete

- **Section→CRE links (standard pages) and CRE→section links (`/all_cres`) match exactly**:
  every unique (doc id, CRE id, link type) triple appears on both sides, overall and for
  every standard (per-standard table in `docs/data-summary.md`). So the paged API is
  complete from either direction; we take sections and links from the standard pages.
- **CRE hierarchy**: the parent→child pairs from `/cre_csv` and from the API links
  (`Is Part Of` ∪ reverse of `Contains`) are the same set, and both cover the same CRE ids.
  `Contains` and `Is Part Of` counts are equal, i.e. each hierarchy edge is stored on both
  CREs.
- The CSV exports add nothing the paged API lacks.

### Fields

- **CREs**: only `doctype`, `id`, `name`, `tags`, `links`. **No CRE has a description or
  any other field.** 4 CREs have no `tags` key at all (normalized to `[]`).
- **CRE links** point at doctype `CRE` (`Contains`, `Is Part Of`, `Related`), `Standard`
  (`Linked To`, `Automatically linked to`) and **`Tool`** (`Automatically linked to`
  only; names `ZAP Rule` and `OWASP WrongSecrets`). Tools are not in `/standards` and are
  not crawled or used.
- **Standard pages** contain only doctype `Standard` docs, each with `name` equal to the
  standard requested. Section links point only at doctype `CRE`, with `Linked To` or
  `Automatically linked to`.
- Section fields **beyond** the contract's list: `version` (CAPEC, PCI DSS), `subsection`
  (DSOMM, OWASP Top10 for LLM) and `description` (DSOMM only; text like
  `Description:None\n Risk:...\n Measure:...`). The contract does not use them.
- Section fields sometimes **absent**: `sectionID` (e.g. all of NIST 800-53 v5 and OWASP
  Cheat Sheets), `hyperlink` (→ `null`), and `links` (e.g. many CWE docs have no `links`
  key → `[]`). No section has empty `section` text.
- **DSOMM**: `section` holds the category (e.g. `Application Hardening`), `sectionID` is a
  UUID, the activity title is in `subsection` and its text in `description`. So DSOMM's
  contract `section_text` is only a category name.

### Link types per standard (answer-key coverage)

- Only `Linked To` (expert): ASVS, BIML, Cloud Controls Matrix, ENISA, ETSI, ISO 27001,
  MITRE ATLAS, NIST 800-53 v5, NIST 800-63, NIST AI 100-2, NIST SSDF, OWASP AI Exchange,
  OWASP Proactive Controls, OWASP Top 10 2021, OWASP Top10 for LLM, OWASP Top10 for ML,
  OWASP WSTG, SAMM.
- Mixed: CWE (mostly automatic), OWASP Cheat Sheets (one automatic link).
- **Only `Automatically linked to` — no expert links, so unusable as a test standard**:
  CAPEC, PCI DSS, DSOMM.
- Secure Headers: one section, no links.

### section_id duplicates and collisions

- Exact duplicates (same standard, `section_id` and text) occur only in OWASP Top10 for
  LLM, where one risk has several docs that differ only in `subsection`; they are merged
  with the union of their links, as the contract says.
- **Real collisions** (same `section_id`, different text) occur in ENISA (`sectionID` is
  a table label such as `Table 5:`), ETSI and NIST AI 100-2 (one clause number covers
  several items), ISO 27001 (`5.10`) and MITRE ATLAS (`AML.M0008`, the two texts differ
  only in letter case). The contract's rule cannot make these unique, so normalization
  sets those rows' `section_id` to `<section_id> <section_text>` (workaround, not in the
  contract); nothing is dropped. Every renamed key is listed in `docs/data-summary.md`.
