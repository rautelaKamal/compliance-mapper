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
