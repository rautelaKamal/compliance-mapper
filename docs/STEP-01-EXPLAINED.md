# Step 1 explained (week 1, for a beginner)

This explains what was built in week 1, why it was built this way, and the ideas you need
to talk about it confidently. The real results are in
[`WEEK-1-RESULTS.md`](WEEK-1-RESULTS.md); this document uses small made-up examples
(marked **toy**) so you can follow the arithmetic by hand.

---

## 1. The problem in one paragraph

Security teams write rules like *"All admin logins need an OTP"*. Auditors ask "which
ASVS / NIST / ISO requirements does this cover?". OWASP **OpenCRE** already links
thousands of sections of different standards to about 500 shared **topics** (called CREs,
e.g. *Multi-factor authentication*). If we can map a rule to the right topic, the links
give us every matching section in every standard for free. Week 1 answers one question:
**how good is a plain embedding search at finding the right topic, measured honestly?**

## 2. The parts, and why each is built this way

| Part | What it does | Why this way |
|---|---|---|
| **Ingestion** (`scripts/fetch_opencre.py`, `compliance_mapper/normalize.py`) | Downloads every topic and every standard's sections + links from OpenCRE's API, caches each response in `data/raw/`, and writes two clean files: `topics.jsonl`, `sections.jsonl`. | Cache = we are polite to OpenCRE (1 request/second) and re-runs work offline. JSONL with sorted keys = the same data always gives the same bytes, so changes are visible in a diff. We also checked the data two ways (links seen from the standard side and from the topic side match exactly). |
| **Contracts** (`docs/CONTRACTS.md`) | Fixes the file formats, table schema and the `search()` signature. | Four parts were built in parallel by different agents; a written contract is what let them fit together without rework. |
| **Postgres + pgvector** (`migrations/001_core.sql`) | Tables for topics, sections, links and topic embeddings. | One database for data, vectors and (in week 2) full-text search. No extra vector database to run or pay for. |
| **Topic text** (`compliance_mapper/topic_text.py`) | Builds the text that represents a topic: its name + the text of sections from *other* standards linked to it. | OpenCRE topics have **no description** (we checked), so a name alone is very thin. Borrowing linked sections adds meaning — but must never borrow from the standard we test on (see leakage). |
| **Embeddings per variant** (`compliance_mapper/embed_topics.py`) | Stores one set of topic vectors per held-out standard, labelled `exclude:<standard>`. | When testing on NIST, the search can only read vectors built without NIST. A missing variant is an error, never a silent fallback. |
| **Search** (`compliance_mapper/search.py`) | Embeds the query, then one SQL query ranks topics by cosine similarity. | Exact search (every row compared) instead of the approximate HNSW index: with ~500 topics it takes milliseconds, and our recall numbers then measure the model, not index error. |
| **Reference search** (`compliance_mapper/numpy_search.py`) | Same search in plain numpy, no database. | A second, independent implementation. If SQL and numpy disagree, one has a bug. They agree (see results). |
| **Eval** (`compliance_mapper/metrics.py`, `eval_cases.py`, `runner.py`) | Turns each section of the test standard into a question ("which topic?"), runs the search, scores it with recall@k and MRR, writes `results/<run>.json`. | Hand-written metrics with hand-worked unit tests, so every line can be explained. Deterministic output, so re-runs can be compared byte for byte. |
| **Leakage analysis** (`compliance_mapper/leakage.py`) | Measures, per standard, how much of its wording the index would still contain. | Decides which standard is a fair test (section 5 below). |
| **Report generators** (`scripts/make_*.py`) | Write every doc that contains numbers. | Rule: no number is typed by hand. |

## 3. What an embedding is

An **embedding** is a list of numbers (a vector) that a model produces for a piece of
text, such that texts with similar *meaning* get similar vectors. Our model, `BAAI/bge-m3`,
turns any text into 1024 numbers.

**Toy example** with 3 numbers instead of 1024:

| text | vector |
|---|---|
| "admin login needs one-time password" | a = [1, 2, 0] |
| "multi-factor authentication" | b = [2, 1, 1] |
| "store backups offsite" | c = [0, 0, 3] |

The first two are about the same idea, so their vectors point in a similar direction; the
backup text points somewhere else.

## 4. Cosine similarity

**Cosine similarity** measures how closely two vectors point in the same direction:
1 = same direction, 0 = unrelated (at right angles), −1 = opposite.

cos(a, b) = (a · b) / (|a| × |b|)

- a · b ("dot product") = multiply matching positions and add: 1×2 + 2×1 + 0×1 = **4**
- |a| (length) = √(1² + 2² + 0²) = √5 ≈ **2.236**; |b| = √(2² + 1² + 1²) = √6 ≈ **2.449**
- cos(a, b) = 4 / (2.236 × 2.449) ≈ **0.730** → similar
- cos(a, c) = (1×0 + 2×0 + 0×3) / (…) = **0** → unrelated

We store vectors already scaled to length 1, so cosine is just the dot product. In
Postgres, pgvector's `<=>` operator gives cosine *distance* (= 1 − similarity), which is
why the SQL says `1 - (embedding <=> query)`.

## 5. Leakage, and how we checked it

**Leakage** = the test accidentally contains the answer. If the text we search over was
written using the test questions' own wording, the search can win by matching words it has
already seen, and the score looks better than the system really is.

Two ways it can happen here:

1. **Direct:** testing on NIST while the index holds NIST's own sections. We prevent this
   by construction: `build_topic_text(..., exclude_standard="NIST 800-53 v5")` drops every
   NIST section, and the eval can only read the `exclude:NIST 800-53 v5` vectors.
2. **Indirect:** the topic *names*, or another standard's sections, were written in the
   test standard's words. Exclusion can't remove those, so we measured them:
   - **5-gram containment** — a 5-gram is five words in a row. **Toy:** the 7-word section
     "verify that the application uses multi factor" has 3 five-word phrases ("verify that
     the application uses", "that the application uses multi", "the application uses multi
     factor"). If one of them appears in the topic text, containment = 1/3 ≈ 0.333. Five identical words in a row are rarely a
     coincidence, so this detects copying.
   - **Name echo** — CRE names are 2–4 words, so they never contain a 5-gram. Instead we
     ask: what share of the section's meaningful words appear in the *name* of its right
     topic, minus the same share for wrong topics? **Toy:** section words {admin, login,
     password, rotate}; right topic name "Password rotation" contains {password} → 1/4 =
     0.25; wrong topics share 0.00 on average → name echo 0.25.
   - **Cosine gap** — average similarity to the right topic minus to wrong topics.

We compare three versions of the topic text: **excluded** (what the index really holds),
**no exclusion** (shows how bad it would be without the rule) and **name only**.

Findings in short: exclusion removes verbatim copying for every candidate standard; OWASP
AI Exchange can't be used (its section texts *are* CRE names); ASVS has no copying but its
words echo the CRE names much more than NIST's do, so it is reported separately as the
"easy case"; NIST 800-53 v5 is the main test standard. Exact numbers:
[`leakage-report.md`](leakage-report.md).

## 6. recall@k

For one question: **recall@k = (number of right topics in the top k) / (number of right
topics)**. The reported number is the average over all questions.

**Toy:** right topic = {B}; the search returns [X, Y, B, Z, W].
- recall@1 = 0/1 = **0** (B is not first)
- recall@5 = 1/1 = **1** (B is in the top 5)

With two right topics {A, B} and the same list, recall@5 = 1/2 = **0.5** (only B found).

In our test standards every question has exactly one right topic, so recall@5 simply
means "how often is the right topic in the top 5". This matters for the product: a human
reviewer can check five suggestions quickly.

(These examples are the same as the hand-worked tests in `tests/test_metrics.py`.)

## 7. MRR (mean reciprocal rank)

For one question: **reciprocal rank = 1 / (position of the first right topic)**, or 0 if
no right topic is in the top 10. **MRR** is the average over questions. It rewards
putting the right answer *near the top*, not just somewhere in the list.

**Toy** with three questions:

| question | first right topic at | reciprocal rank |
|---|---|---|
| 1 | position 1 | 1/1 = 1 |
| 2 | position 3 | 1/3 ≈ 0.333 |
| 3 | not in top 10 | 0 |

MRR = (1 + 0.333 + 0) / 3 ≈ **0.444**.

## 8. Reading the week-1 results

See the table in the [README](../README.md#week-1-results). Three things to say about it:

1. The NIST number is low and the ASVS number is much higher. The gap mixes two causes we
   can't yet separate: ASVS's wording echoes the CRE names, and ASVS questions are full
   sentences while NIST questions are short titles like "MP-6 Media Sanitization".
2. Many NIST misses are not nonsense: often the search picks a more specific neighbour of
   the right topic (e.g. "Backup" for "System Backup", where the expert chose
   "Contingency planning"), or the title is "XX-1 Policy and Procedures", where only the
   two-letter family code carries the meaning.
3. This is the honest starting line that week 2's changes (keyword search, re-ranking, an
   LLM verifier) will be measured against.

---

## 9. Interview questions with model answers

**1. What does your system do, in one sentence?**
It maps a plain-English security rule to OWASP OpenCRE topics, and through OpenCRE's links
shows the matching sections of other standards; it's evaluated against OpenCRE's own
expert links.

**2. Where does your answer key come from, and what did you leave out?**
OpenCRE's expert links (`Linked To`) between standard sections and topics. I excluded the
`Automatically linked to` links: they're machine-made, so scoring against them would
measure agreement with someone else's model, not with experts. For CWE that's most of the
links, which is why CWE has far fewer test cases than sections.

**3. What is leakage and why is it the most important thing in week 1?**
Leakage is when the test data leaks into what the system searches, so it can find the
answer by matching text it already holds. If I tested on ASVS with ASVS's sections inside
the topic texts, the score would be inflated, and every later improvement would be
measured against a fake baseline. So I made exclusion structural (separate vector sets per
held-out standard, an error if one is missing) and measured indirect leakage per standard
before choosing the test standard.

**4. Why NIST 800-53 and not ASVS as the main test?**
By a rule fixed before looking at results: lowest 5-gram leakage among standards with
enough measurable cases. NIST also has the most test cases and the lowest name echo.
ASVS has no verbatim copying, but its words match the CRE names much more strongly than
NIST's, so I report it separately as the easy case.

**5. Your 5-gram score said ASVS doesn't leak. Why didn't you trust it?**
Because it's blind to the main remaining route: CRE names are shorter than five words, so
a name can never share a 5-gram with anything. With no topic descriptions, names are
exactly where ASVS wording could hide. I added a name-echo measure and said clearly that
it was added after seeing the data, and that it only labels ASVS, it doesn't pick the test
standard.

**6. Why exact search instead of the HNSW index?**
HNSW is approximate, and with a filter (`variant = 'exclude:NIST...'`) pgvector can return
fewer than k results, because it filters after picking candidates. With ~500 topics per
variant, an exact scan is milliseconds and gives the true ranking, so recall measures the
model rather than index error. The index exists for when the table grows.

**7. How do you know the search code is correct?**
Three ways: unit tests on a tiny fixture with a fake embedder (including "no ASVS text in
the ASVS-excluded variant" and "DB ranking equals brute-force ranking"); an independent
numpy implementation run on the real model that agrees with the SQL search on
recall@1/5/10; and a re-run that produces the same result file.

**8. What's the difference between recall@5 and MRR, and why report both?**
recall@5 asks "is the right topic in the first five?" — it matches the product, where a
reviewer sees a short list. MRR also cares *where* it is: first place scores 1, third
scores 1/3. Two systems can have the same recall@5 and different MRR; MRR tells you which
one ranks better at the very top.

**9. What do the worst misses tell you?**
That the answer key has a granularity issue: experts often linked a broad topic, while the
search picks a specific one that looks right ("Backup" vs "Contingency planning"). And
that some queries carry no meaning in their words ("SI-1 Policy and Procedures"). So part
of the error is the task definition, not the model. That points week 2 towards keyword
search, using the topic hierarchy, and possibly counting near misses separately.

**10. How would someone reproduce your numbers?**
Clone, then run the six command lines in the README: they crawl OpenCRE (cached), normalise,
load Postgres, compute leakage and embeddings, run the evals and regenerate the reports.
No number in the docs is typed by hand: each comes from a script that reads `results/`.
OpenCRE's data changes over time, so a fresh crawl may shift counts slightly, which is why
the crawl date is recorded.
