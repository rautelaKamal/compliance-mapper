# compliance-mapper review UI

A small Next.js app (App Router, TypeScript strict) for the live mapping service
(`compliance_mapper/api.py`, documented in [`docs/API.md`](../docs/API.md)).

| page | what it does | API calls |
|---|---|---|
| `/` Map | a rule goes in (1 to 4000 characters, the API's rule), typed or filled from four example rules; while it maps, a status line ("Searching 522 topics… verifying with the LLM"), the seconds elapsed and a quiet skeleton; the suggested topics come out as a ranked list in final order: rank, name, topic id, verdict badge, the confidence (bar and %, shown only for match and related, so a percentage next to "no match" can never read as a match score), the search's own rank, and "Show" to open the topic's linked sections under the row; the review form follows | `POST /map`, then the review form's calls |
| `/review` Review queue | the mappings waiting for a human, oldest first, one row each: the rule (cut to one line), the top suggestion with its verdict badge, a "verifier: no candidate fits" or "verifier error" mark when it applies, and the age; a row opens a side panel (a full-screen sheet on phones) with the whole proposal and the review form | `GET /review` |
| review form | the decision as three choices (Accept: tick one or more proposed topics; Reject: no ids; Correct: add topic ids one at a time, each checked and named first), reviewer name (required), optional note, one "Save decision" | `GET /topics/{id}` for each corrected id, `POST /review/{thread_id}` |
| topic details | inline under a candidate ("Show"; without the topic's name and id again, which the row shows), or `/topics/{cre_id}`: the topic's name and the sections of standards experts linked to it (standard, section id, text, link) | `GET /topics/{cre_id}` |
| `/about` About | the problem in one sentence, the pipeline as a diagram, the final TEST result (recall@5 baseline → step 6b on the combined TEST set, the biggest number on the page, with the NIST headline and its CI under it, as EVAL-RULES section 5 asks), the auto-accept result and links to the repo and docs; every number is read from the committed `results/test/*.json` when the app is built (`lib/final-results.ts`), none is typed by hand | none: built once, static |

What every page says plainly, because it is how the service works today:

- every mapping is an **unreviewed suggestion** until a human decides: auto-accept is off
  (`auto_accept_threshold` is `null`), so each one waits in the review queue;
- the LLM verifier's verdict (match / related / no match) and confidence are suggestions too;
- when `verifier` is `null`, `verifier_error` says why, and the candidates are in search
  (retriever) order without verdicts;
- when the verifier says none of the candidates fits (`none_fit` is `true`), the proposal
  shows an amber "Warning: No good fit" banner ("The AI thinks none of these fit; consider
  searching manually.") and its review-queue row a "verifier: no candidate fits" badge;
  `false` and `null` (no verifier answer, or an older proposal) add nothing.

## Look and feel

Calm and plain (owner, 2026-12-10): neutral greys and one indigo accent for primary actions
and links, in a light and a dark theme. Colour means status only (match green, related
amber, no match grey, errors red), and every status also has a word, so nothing depends on
colour. Every colour, size and space is a CSS variable in [`app/tokens.css`](app/tokens.css):
one set per theme, with the same names, each colour's contrast recorded next to it and
checked by `tests/contrast.test.ts` (WCAG AA in both themes: 4.5:1 for text, 3:1 for a
control's edge, the focus ring and the confidence bar). `app/globals.css` holds the base styles
and the shared classes (`btn`, `field`, `panel`, `message`, `page-header`, ...), and each
component's own styles sit in a CSS Module next to it. No CSS framework and no new
dependency. The font is Inter through Next.js's built-in `next/font/google`: the font files
are fetched once when the app is built and then served by this app, so a browser never asks
Google for them (the build needs internet access for that).

**Light and dark.** The page follows the operating system's setting (`prefers-color-scheme`)
until the reader picks System, Light or Dark with the switch at the end of the top bar; the
choice is kept in `localStorage` (`compliance-mapper:theme`; if the browser blocks storage,
it falls back to System). A small script in `<head>` (`lib/theme.ts`, a fixed string with no
user input) sets `data-theme` on `<html>` before the first paint, so the page never flashes
in the wrong theme; `<html>` alone carries `suppressHydrationWarning` for that attribute.
Without JavaScript the page is light.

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
- Each request to the API asks for its connection to be closed after the answer
  (`connection: close`), so this server never keeps an idle connection and never reuses one
  the API has closed (owner, 2026-12-10). Before, Node's `fetch` kept an idle connection for
  4 s (its default, measured) and the API (uvicorn, `timeout_keep_alive` 5 s, its default)
  closes one after 5 s; that 1 s margin slipped once and a `GET /topics` got a 502. Node's
  `fetch` has no setting for its own idle time without adding the `undici` package.
- A GET whose connection breaks before any answer (a reset, a closed keep-alive connection,
  a socket hang up) is sent once more; a second failure gives the same 502. A POST is never
  sent twice: `POST /map` spends LLM quota and `POST /review` saves a decision.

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
npm run build          # production build (needs ../results/test/ for /about, and internet for the font)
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
| `tests/proposal-view.test.tsx` | candidates render in final order with verdict, confidence (%) and search rank; the "unreviewed" note; the verifier-error case; the "no good fit" banner (shown only for `none_fit: true`, without advice once decided); the rule shown unless the review panel already shows it; opening a topic's sections |
| `tests/map-control.test.tsx` | the rule is sent trimmed; results and review form appear; blank rule not sent; 422 list and 502 shown; the saved decision replaces the form, and the proposal's note then no longer says nothing is decided |
| `tests/map-examples.test.tsx` | the four example rules; a chip fills the field without sending, and the filled rule is what is sent; the empty state before the first mapping, and not under an error |
| `tests/map-progress.test.tsx` | the "Searching 522 topics… verifying with the LLM" status, the disabled button, the skeleton and the seconds counter (outside the status region) while mapping |
| `tests/map-candidate-list.test.tsx` | a row's sections load only when opened; `aria-expanded` and `aria-controls`; collapse and reopen; a 404 inside the row |
| `tests/review-form.test.tsx` | the request body of accept, reject and correct; correct checks each id first (404 for an unknown one); Enter in the id field; missing name or action, and the message going away once the form changes; 404, 409, 422 (text and list) and 413 answers shown; the "Decision" radio group; verdict in the accept list, with the confidence only for match and related; "waiting since" left out when the panel already shows it |
| `tests/review-queue.test.tsx` | list in the API's order, the "no candidate fits" badge (only for `none_fit: true`), empty queue with its link to Map, error, the count in the status line, deciding removes an item and closes the panel, refresh, two saves that finish out of order |
| `tests/review-row.test.tsx` | one queue row: the rule, top suggestion, verdict badge, marks and age; "no suggestion" without candidates; Tab reaches it and Enter or Space opens its panel |
| `tests/review-panel.test.tsx` | the side panel: a modal dialog whose heading takes focus, the page behind it inert, Tab stays inside, Esc (also while typing) and Close close it and put focus back on the row, a decision closes it |
| `tests/age.test.ts` | "just now", minutes, hours and days at their boundaries; an unreadable date; the exact-time label |
| `tests/topic-detail.test.tsx` | name, linked sections list, links open in a new tab, a non-http address is not a link, 404; without the title (`showTitle={false}`) the list heading takes its level |
| `tests/layout.test.tsx` | the navigation (Map, Review queue, About) and `aria-current` on the current page; the footer note; the frame (skip link first, `main#main`, the font class); the theme switch at the end of the top bar; the head theme script and `suppressHydrationWarning` on `<html>` only |
| `tests/theme.test.tsx` | the stored preference (missing, unknown, blocked storage: System), all six theme resolutions, the head script against a fake window, the switch (System by default, each choice sets the theme and stores it, a stored Dark is shown, System follows the operating system and stops when left), and no hydration warning |
| `tests/contrast.test.ts` | reads both token sets in `app/tokens.css` and checks every pair in `lib/contrast.ts` (text, status badges, borders, focus ring, confidence bar) in both themes; both sets name the same colours |
| `tests/about.test.tsx` | the About page with made-up numbers: the problem sentence, the four pipeline steps, the big number and its label, the NIST headline with its CI, the step table, the auto-accept line ("off" only when no threshold was chosen), the links |
| `tests/final-results.test.ts` | the pooled recall@5 (case-weighted mean of the stored per-standard values); the loader on the real committed files, headline included; a missing file, a DEV split, a missing CI or mismatched case totals stop it |
| `tests/ui-primitives.test.tsx` | the verdict badge (always a word), the confidence bar (a whole percentage read as "% confidence", the bar hidden from screen readers) and the rule that shows a confidence only for match and related |
| `tests/lib.test.ts` | the pure helpers: request body builder, error text (including the 401 title), detail parsing, formatting |
| `tests/forward-retry.test.ts` | the 502 fix: a GET retried once after a reset or a closed keep-alive connection succeeds (directly and through its route), a second failure is the same 502, a POST is never sent twice, a refused connection is not retried, every request asks for `connection: close` |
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
every action is a real `<button>` or link, so the pages work with the keyboard alone; every
focusable element shows a 2 px accent ring. Errors use `role="alert"`; the mapping progress
line is a `role="status"` region; after a decision is saved, focus moves to its heading.
Tables have captions and column headers. State is always written in words, never shown by
colour alone, and text colours have at least 4.5:1 contrast with their background
(`app/tokens.css`). Buttons whose visible word is short ("Show", "Hide", "Open", "Close",
"Remove") have an `aria-label` that starts with that word and names the item. A candidate's
"Show" button says whether its sections are open (`aria-expanded`). The review panel is a
modal dialog: the page behind it is `inert`, Tab stays inside it, focus moves to its heading
when it opens and back to the row when Esc or Close shuts it.

## Files

```
app/layout.tsx                 frame: skip link, top bar, the page, "no login yet" footer
app/tokens.css                 the design tokens: every colour, size and space, light and dark
app/globals.css                base styles and the shared classes (btn, field, message, ...)
app/icon.svg                   the site icon
app/page.tsx                   Map
app/review/page.tsx            Review queue
app/about/page.tsx             About, built once from results/test/*.json
app/topics/[creId]/page.tsx    one topic on its own page
app/api/**/route.ts            the four forwarding route handlers
components/                    MapControl, ReviewQueue, ProposalView, ReviewForm,
                               TopicPicker, TopicDetailView, SavedDecisionView,
                               ApiErrorMessage, NavLinks
components/map/                example rules, progress, empty state, ranked candidate list
components/review/             the queue row and the review side panel
components/about/              the About page's parts
components/shell/              top bar, theme switch and footer
components/ui/                 the verdict badge, the confidence bar and when to show it
lib/age.ts                     "3 min ago" and the exact time, for the queue
lib/theme.ts                   the theme preference, its storage and the head script
lib/contrast.ts                WCAG contrast and the colour pairs tests/contrast.test.ts checks
lib/final-results.ts           the About page's numbers, read from results/test/ at build
lib/api-types.ts               the API's shapes (hand-written)
lib/api-client.ts              browser-side calls to /api/...
lib/api-errors.ts              status + detail -> readable text
lib/review-request.ts          review form -> POST /review body
lib/format.ts                  small display helpers
lib/server/forward.ts          server-only forwarding to MAPPER_API_URL, with the token
tests/                         Vitest tests, fake fetch, made-up fixtures
.env.example                   template for .env.local: MAPPER_API_URL, MAPPER_API_TOKEN
```
