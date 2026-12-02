# Company-policy rules (hand-labelled test set)

`rules.jsonl` holds 30 short security rules written the way a company's internal policy or
a customer contract would say them ("Company laptops must lock the screen after 5 minutes
without use"). They are a small, realistic test for the live service, separate from the
standard sections (NIST 800-53, ISO 27001, CWE, ASVS) used in the main evaluation.

The rules were written from scratch, without looking at OpenCRE topic names or any
standard's text, so that a match cannot come from shared wording (the reason ASVS is the
"easy case"). Some are clearly about one thing, some cover two things at once, and a few
are deliberately vague.

## One rule per line

Each line is one JSON object with these keys, in this order:

| key | meaning |
| --- | --- |
| `rule_id` | `P01` … `P30`. Never renumber. |
| `text` | The rule. Do not reword it once labelling has started. |
| `area` | A rough area label for your convenience only. Not used for scoring. |
| `gold_cre_ids` | The correct OpenCRE topics (you fill this). Starts as `[]`. |
| `labelled_by` | Who did the labelling (you fill this). Starts as `null`. |
| `notes` | Free text, e.g. why no topic fits. Starts as `""`. |

## How to label

1. Read the rule, then browse the topics at <https://www.opencre.org>, or locally in
   `data/processed/topics.jsonl` once the data pipeline has run. No API calls are needed.
2. A **gold topic** is a topic an expert would link this rule to, the same way OpenCRE's
   experts link a standard's section to a topic. A rule may have more than one gold topic
   (common for rules that cover two things).
3. Write the CRE ids as strings in `gold_cre_ids`, for example
   `"gold_cre_ids": ["123-456", "654-321"]`. CRE ids always look like `123-456`.
4. If no topic fits, leave `gold_cre_ids` as `[]` and say so in `notes`
   (for example `"notes": "no topic fits: too vague"`).
5. Set `labelled_by` to your name or initials as a string.
6. Keep each rule on one line, and run the format check afterwards:
   `uv run pytest -q tests/test_policy_rules.py`.

## The binding rule

All labels are set **before any run** of the service on these rules, and are **never
changed after seeing results**. Otherwise the test would measure the labels, not the
service.
