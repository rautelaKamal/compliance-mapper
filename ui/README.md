# compliance-mapper review UI

A small Next.js app (App Router, TypeScript strict) for the live mapping service
(`compliance_mapper/api.py`, documented in [`docs/API.md`](../docs/API.md)).

| page | what it does | API calls |
|---|---|---|
| `/` Map a control | a rule goes in (1 to 4000 characters, the API's rule); the suggested topics come out in final order with name, topic id, verdict, confidence and retriever rank, plus the verifier used or its error; the review form for that mapping follows | `POST /map`, then the review form's calls |
| `/review` Review queue | the mappings waiting for a human, oldest first; each opens its proposal and the review form | `GET /review` |
| review form | reviewer name (required); accept (tick one or more proposed topics), reject (no ids) or correct (add topic ids one at a time, each checked and named first); optional note | `GET /topics/{id}` for each corrected id, `POST /review/{thread_id}` |
| topic details | inline under a candidate ("Show"), or `/topics/{cre_id}`: the topic's name and the sections of standards experts linked to it (standard, section id, text, link) | `GET /topics/{cre_id}` |

What every page says plainly, because it is how the service works today:

- every mapping is an **unreviewed suggestion** until a human decides: auto-accept is off
  (`auto_accept_threshold` is `null`), so each one waits in the review queue;
- the LLM verifier's verdict (match / related / no match) and confidence are suggestions too;
- when `verifier` is `null`, `verifier_error` says why, and the candidates are in search
  (retriever) order without verdicts;
- when the verifier says none of the candidates fits (`none_fit` is `true`), the proposal
  shows a "Verifier: no candidate fits" warning and its review-queue item a "verifier: no
  candidate fits" badge; `false` and `null` (no verifier answer, or an older proposal) add
  nothing.

API errors are shown with their status and the API's `detail`: 401 (the API refused the
UI's token), 404 (unknown mapping or topic), 409 (already decided), 422 with a text (the
workflow refused the decision) or a list (the body was invalid; one "where: what" line per
issue), 413, 500 (also: this server has no token), and 502 (see below).

## How the browser reaches the API

```
browser ──> this app: /api/map, /api/review, /api/review/{id}, /api/topics/{id}
              (route handlers in app/api/, run on the server)
                 └──> lib/server/forward.ts ──> MAPPER_API_URL + /map, /review, ...
                      (adds Authorization: Bearer <MAPPER_API_TOKEN>)
```

The FastAPI app has no CORS settings, so a page on another origin cannot call it from the
browser. The browser therefore calls only this app (same origin). Four route handlers
forward each call to the API on the server and hand back the API's status, body and content
type unchanged. They forward only those four endpoints, nothing else on the API.

- `MAPPER_API_URL`: the API's base URL. Default `http://127.0.0.1:8000`, the API's own
  default (`python -m compliance_mapper.api`). It is a server-only variable: the name has no
  `NEXT_PUBLIC_` prefix, so Next.js never puts it into browser code, and
  `lib/server/forward.ts` imports `server-only`, so the build fails if a browser component
  ever imports it. It is read on each request, so `next start` picks it up at run time.
- `MAPPER_API_TOKEN`: the API's bearer token (section "The API token" below). Server-only
  and read on each request, like `MAPPER_API_URL`; every forwarded request carries
  `Authorization: Bearer <token>`.
- If the API cannot be reached, the route answers 502 `{"detail": "could not reach the
  mapping API"}`; the API's address goes to the server log only.
- The two POST routes forward only what this app's own pages send (`readJsonPost`), because
  `POST /map` spends LLM quota and `POST /review/{id}` saves a decision: a body not declared
  `content-type: application/json` gets 415, a browser request whose `Sec-Fetch-Site` names
  another site gets 403, and a body over the API's 64 kB limit gets 413, all without asking
  the API. So a page on another site cannot map or decide through this app: it could only
  send JSON after a CORS preflight, which this app never allows, and an HTML form cannot
  send JSON at all. A request without `Sec-Fetch-Site` (curl, scripts) is forwarded.
- Every route first checks the `Host` header: only `127.0.0.1`, `localhost` or `[::1]`
  (any port) is accepted, anything else gets 421 without asking the API. A page on another
  site could otherwise point its own domain at this machine (DNS rebinding); the browser
  would treat it as same-origin, and these routes would add the API token for it.
- An id of `.` or `..` gets 404 without asking the API: `fetch` would resolve it away and
  reach another path.
- The GET routes are marked `dynamic = "force-dynamic"`: never cached, never called at build
  time (`next build` lists all four `/api` routes as dynamic).
- The forwarding sets no timeout of its own. `POST /map` runs retrieval and an LLM call, so
  it can take a while.

## The API token

The API needs `Authorization: Bearer <token>` on every endpoint except `GET /health`
([`docs/API.md`](../docs/API.md), "Authentication"). The token belongs to this app's
server, never to the browser:

- **Where it goes**: `MAPPER_API_TOKEN` in `ui/.env.local`. Copy
  [`.env.example`](.env.example) to `.env.local` and fill it in; Next.js loads `.env.local`
  by itself. `.gitignore` ignores every `.env*` file except `.env.example`, which holds no
  values. Restart the UI server after changing it.
- **It must match the API's**: the same value as `MAPPER_API_TOKEN` in the repo's `.env`.
  A different value gets the API's 401, shown as "The API refused the UI's token (401)".
  After the API's token is rotated (`docs/API.md`), put the new one here too.
- **Missing or blank**: every `/api` route answers 500 `{"detail": "the UI server has no
  MAPPER_API_TOKEN (set it in ui/.env.local)"}` without calling the API, and the server
  log gets one line without any value.
- **Never sent to the browser, never logged**: it is a server-only variable (no
  `NEXT_PUBLIC_` prefix) read only in `lib/server/forward.ts`, which imports
  `server-only`. It goes only into the `Authorization` header of the request to the API.
  The answers passed back to the browser carry the API's status, body and content type,
  and the API never puts the token in an answer. Tests check both.

## No login yet

The token protects the API, not this UI: the UI has no login of its own, and it adds the
token to every request it forwards. So anyone who can open the UI can map rules (which
spends LLM tokens) and save review decisions **with the token**. Never make the UI
reachable from the internet as it is, and run it only on a trusted machine.

`next dev` and `next start` listen on **all** network interfaces by default (Next.js
16.4.6, `next dev --help`: `-H, --hostname ... (default: 0.0.0.0)`), so other machines on
the same network can open the UI. So the `dev` and `start` scripts in `package.json` pass
`-H 127.0.0.1`: `npm run dev` and `npm start` listen on this machine only
(http://127.0.0.1:3000). Do not run `next dev` or `next start` directly.

The deploy plan ([`docs/DEPLOY.md`](../docs/DEPLOY.md), D2) keeps a hosted copy behind
Vercel Authentication; this README makes no claim about it beyond that.

## Types

The API's shapes are written **by hand** in one file, [`lib/api-types.ts`](lib/api-types.ts),
from the Pydantic models in `compliance_mapper/live_models.py` and the `/map` envelopes in
`compliance_mapper/api.py`, with the same field names. They are not generated from the
OpenAPI schema: a generator would add a build step and a dependency for about ten small
types. If the models change, update that file; the API's `GET /openapi.json` shows the
current schema to compare against. The UI trusts the API to send these shapes and does not
re-check them at run time.

## Commands

Node 22 (the code was checked with Node 22.15 and npm 10.9). Run them in `ui/`.

```bash
npm ci                 # install exactly what package-lock.json pins
cp .env.example .env.local   # then set MAPPER_API_TOKEN (the API's token) in .env.local
npm run dev            # http://127.0.0.1:3000, needs the API running (docs/API.md)
MAPPER_API_URL=http://127.0.0.1:8001 npm run dev   # API somewhere else
npm run lint           # ESLint (Next.js rules + extra jsx-a11y rules), fails on any warning
npm run typecheck      # next typegen, then tsc --noEmit
npm test               # Vitest, once
npm run build          # production build
npm start              # serve the build on this machine only
```

Next.js telemetry is off: every script sets `NEXT_TELEMETRY_DISABLED=1`, and so does CI
(`.github/workflows/ui.yml`).

## Tests

Vitest with Testing Library in jsdom (set up as in the Next.js Vitest guide). No test calls a
real server: each one replaces `fetch` with a fake that answers from a fixed table
(`tests/fake-fetch.ts`) and records the requests, so a test can check the exact URL and JSON
body sent. The sample data in `tests/fixtures.ts` is made up.

| file | covers |
|---|---|
| `tests/proposal-view.test.tsx` | candidates render in final order with verdict, confidence and retriever rank; the "unreviewed" note; the verifier-error case; the "no candidate fits" warning (shown only for `none_fit: true`); opening a topic's sections |
| `tests/map-control.test.tsx` | the rule is sent trimmed; results and review form appear; blank rule not sent; 422 list and 502 shown; the saved decision replaces the form, and the proposal's note then no longer says nothing is decided |
| `tests/review-form.test.tsx` | the request body of accept, reject and correct; correct checks each id first (404 for an unknown one); Enter in the id field; missing name or action, and the message going away once the form changes; 404, 409, 422 (text and list) and 413 answers shown |
| `tests/review-queue.test.tsx` | list in the API's order, the "no candidate fits" badge (only for `none_fit: true`), empty queue, error, deciding removes an item, refresh, two saves that finish out of order |
| `tests/topic-detail.test.tsx` | name, linked sections table, links open in a new tab, a non-http address is not a link, 404 |
| `tests/lib.test.ts` | the pure helpers: request body builder, error text (including the 401 title), detail parsing, formatting |
| `tests/forward.test.ts` | the server-side forwarding and the four route handlers, against a fake API; the 415, 403, 413 and dot-id 404 refusals; the token: sent as `Authorization: Bearer` on every forwarded request, a missing or blank one gives 500 without calling the API, the API's 401 passed back, and the token never in an answer to the browser or in the server log |

## Pinned versions

Exact versions (`.npmrc` has `save-exact=true`); `package-lock.json` pins the rest.

| package | version | why this one |
|---|---|---|
| next | 16.4.6 | newest release that was over two weeks old when this was set up (16.5.0 was one day old) |
| react, react-dom | 19.3.1 | |
| typescript | 5.9.3 | `eslint-config-next` 16.4.6 uses `typescript-eslint`, which accepts TypeScript `>=4.8.4 <6.1.0` |
| eslint | 9.39.5 | plugins in `eslint-config-next` (react, import, jsx-a11y) list ESLint up to 9 as peers; npm marks 9.x as no longer supported |
| eslint-config-next | 16.4.6 | matches `next` |
| vitest | 5.1.1 | `npm audit` marks Vitest 0.0.95 to 4.1.10 critical (through `tinypool`) and `@vitest/mocker` up to 4.1.11 moderate; with 5.1.1 it finds none. See the npm note below |
| vite | 7.3.8 | Vitest 5.1.1 accepts Vite 6, 7 or 8; Vite 7 works, Vite 8 was not tried |
| @vitejs/plugin-react | 5.2.0 | supports Vite 7 |
| jsdom | 29.1.1 | jsdom 30+ needs Node `^22.22.2` |
| @testing-library/react, /dom, /user-event | 16.3.3, 10.4.2, 14.6.8 | |
| @types/node, @types/react, @types/react-dom | 22.20.5, 19.3.0, 19.3.0 | |

**npm note.** npm 10.9.2 and 10.9.10 stop with `Cannot read properties of null (reading
'edgesOut')` when they have to *resolve* Vitest 4.1.12 or 5.1.1 (while following optional
peer dependencies). npm 11.21.1 resolves it, so the lockfile was written with
`npx npm@11.21.1 install -D vitest@5.1.1`. Installing *from* that lockfile works with npm 10:
`npm ci` with npm 10.9.2 installs it and `npm audit` finds 0 vulnerabilities. So `npm ci`
works with the npm that comes with Node 22, as in CI, but to add or change a dependency use
`npx npm@11.21.1 install ...`.

## Accessibility

Every input has a label, radio and checkbox groups sit in a `fieldset` with a `legend`, and
every action is a real `<button>` or link, so the pages work with the keyboard alone. Errors
use `role="alert"`; the mapping progress line is a `role="status"` region; after a decision
is saved, focus moves to its heading. Tables have captions and column headers. State is
always written in words, never shown by colour alone, and text colours have at least 4.5:1
contrast with their background. Buttons whose visible word is short ("Show", "Review",
"Open", "Remove") have an `aria-label` that starts with that word and names the item.

## Files

```
app/layout.tsx                 frame: skip link, navigation, "no login yet" footer
app/page.tsx                   page 1, Map a control
app/review/page.tsx            page 2, Review queue
app/topics/[creId]/page.tsx    one topic on its own page
app/api/**/route.ts            the four forwarding route handlers
components/                    MapControl, ReviewQueue, ProposalView, ReviewForm,
                               TopicPicker, TopicDetailView, SavedDecisionView,
                               ApiErrorMessage, NavLinks
lib/api-types.ts               the API's shapes (hand-written)
lib/api-client.ts              browser-side calls to /api/...
lib/api-errors.ts              status + detail -> readable text
lib/review-request.ts          review form -> POST /review body
lib/format.ts                  small display helpers
lib/server/forward.ts          server-only forwarding to MAPPER_API_URL, with the token
tests/                         Vitest tests, fake fetch, made-up fixtures
.env.example                   template for .env.local: MAPPER_API_URL, MAPPER_API_TOKEN
```
