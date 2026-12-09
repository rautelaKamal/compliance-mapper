# Third-party text in this repository

This repository quotes short texts from security standards: section ids, section titles
and, for a few standards, requirement text, as OWASP OpenCRE (<https://opencre.org>)
exports them. The NIST 800-53 statements used as query text come from NIST's OSCAL
content instead (`usnistgov/oscal-content` at commit `5006f18`, recorded in
`eval_gate/manifest.json`). Each excerpt stays under its own source's licence, listed
below. This file covers only that quoted text. The project's own code is under the MIT
licence (`LICENSE`), which does not cover the text listed here.

Checked on 2026-12-03 by reading each source's own licence statement at the link given.
This is a light check, not legal advice. Owner rule (2026-12-03): text whose licence
clearly forbids reuse is not committed (see "Left out" and
`compliance_mapper/restricted.py`).

## Where the quoted text is

- `eval_gate/sections.jsonl` and `eval_gate/topics.jsonl`: the CI eval gate's fixture
  (`docs/EVAL-GATE.md`). Sections are copied unchanged from OpenCRE's data. A topic text
  joins an OpenCRE topic name with the texts of the sections linked to that topic, so one
  topic text can mix several of the sources below.
- `docs/*.md`: generated reports quote queries, topic texts and section titles.
- `splits/*.json` and `results/*.json`: case ids, made of the standard's name and the
  section id; NIST 800-53 ids include the control title.
- `tests/`, and a few strings in `compliance_mapper/` and `scripts/`: short examples.
- Step 6's training data (written by `scripts/build_training_pairs.py`, described in
  `docs/STEP6-DATA.md`): section texts and topic texts of the training standards only.
  It holds no ISO 27001, Cloud Controls Matrix or ETSI text (`docs/STEP6.md`).

## Sources and licences

| Source | Quoted here | Licence or terms (as read on 2026-12-03) |
|---|---|---|
| OWASP OpenCRE | topic names and ids; links between topics and sections | CC0 1.0 ([LICENSE](https://github.com/OWASP/OpenCRE/blob/main/LICENSE)). CC0 covers OpenCRE's own work, not the standards' text it quotes. |
| NIST SP 800-53 Rev. 5; NIST SSDF (SP 800-218); NIST SP 800-63 | 800-53 control titles and OSCAL statements; SSDF task text; 800-63 section numbers only | "Works authored by NIST employees are not subject to Copyright protection within the United States; foreign rights are reserved", with a royalty-free, worldwide right to reprint ([NIST statement](https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications)). OSCAL content: public domain / CC0 (`docs/opencre-data.md`). |
| NIST AI 100-2 E2023, *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations* (January 2024) | section titles (for example "Evasion Attacks") | The same NIST statement, which also says: "Some works published by NIST may have been written by third parties and may be subject to copyright protection." Three of its four authors are listed with Northeastern University and Robust Intelligence, Inc. **Unclear**; kept (see "Open questions"). |
| CWE™ (The MITRE Corporation) | weakness ids and names | CWE Terms of Use; its licence paragraph is quoted below ([terms](https://cwe.mitre.org/about/termsofuse.html)). |
| MITRE ATLAS™ | technique and mitigation ids and names (`AML.T…`, `AML.M…`) | Apache License 2.0, "Copyright 2021-2026 MITRE" ([atlas-data LICENSE](https://github.com/mitre-atlas/atlas-data/blob/main/LICENSE); licence text: <https://www.apache.org/licenses/LICENSE-2.0>). |
| ENISA, *Securing Machine Learning Algorithms* (December 2021) | control titles | "© European Union Agency for Cybersecurity (ENISA), 2021" and "Reproduction is authorised provided the source is acknowledged." (the report's copyright notice; also ENISA's [legal notice](https://www.enisa.europa.eu/about-enisa/legal-notice)). [Publication page](https://www.enisa.europa.eu/publications/securing-machine-learning-algorithms). |
| BIML, *An Architectural Risk Analysis of Large Language Models: Applied Machine Learning Security*, v1.0, January 24, 2024 (Gary McGraw, Harold Figueroa, Katie McMahon, Richie Bonett) | risk names | CC BY-SA 4.0, stated on page 2 ([PDF](https://berryvilleiml.com/results/BIML-LLM24.pdf)). |
| BIML, *An Architectural Risk Analysis of Machine Learning Systems: Toward More Secure Machine Learning*, v1.0 (1.13.20) (Gary McGraw, Harold Figueroa, Victor Shepardson, Richie Bonett); its risks are also on [berryvilleiml.com/results/interactive](https://berryvilleiml.com/results/interactive) | risk names | CC BY-SA 3.0, stated on page 2 ([PDF](https://berryvilleiml.com/results/ara.pdf)). |
| OWASP Application Security Verification Standard 4.0.3 | requirement ids and text | CC BY-SA 3.0: "Copyright © 2008-2021 The OWASP Foundation. This document is released under the Creative Commons Attribution ShareAlike 3.0 license" ([v4.0.3 frontispiece](https://github.com/OWASP/ASVS/blob/v4.0.3/4.0/en/0x01-Frontispiece.md); also [LICENSE.md at v4.0.3](https://github.com/OWASP/ASVS/blob/v4.0.3/LICENSE.md)). The master branch (a later version) is CC BY-SA 4.0. |
| OWASP Web Security Testing Guide v4.2 | test ids only | CC BY-SA 4.0 ([LICENSE](https://github.com/OWASP/wstg/blob/master/LICENSE)). |
| OWASP Cheat Sheet Series | cheat sheet names | CC BY-SA 4.0 ([LICENSE.md](https://github.com/OWASP/CheatSheetSeries/blob/master/LICENSE.md)). |
| OWASP SAMM | stream ids and names | CC BY-SA 4.0 ([license.txt](https://github.com/owaspsamm/core/blob/develop/license.txt)). |
| OWASP Top 10 2021 | category names | CC BY-SA 4.0 ([LICENSE](https://github.com/OWASP/Top10/blob/master/LICENSE)). |
| OWASP Top 10 Proactive Controls 2018 (v3) | control ids only (C1 to C10) | "This document is released under the Creative Commons Attribution ShareAlike 3.0 license" (the v3 PDF in [www-project-proactive-controls/v3](https://github.com/OWASP/www-project-proactive-controls/tree/master/v3)). |
| OWASP Machine Learning Security Top 10 (2023) | risk names | CC BY-SA 4.0 ([LICENSE](https://github.com/OWASP/www-project-machine-learning-security-top-10/blob/master/LICENSE)); mltop10.info is built from that repository's `docs/`. |
| OWASP Top 10 for LLM Applications | risk names | CC BY-SA 4.0 ([LICENSE.md](https://github.com/OWASP/www-project-top-10-for-large-language-model-applications/blob/main/LICENSE.md)); genai.owasp.org: "Unless otherwise specified, all content on the site is Creative Commons Attribution-ShareAlike v4.0". |
| OWASP AI Exchange | control and threat names | CC0 1.0: "OWASP AI Exchange by The AI security community is marked with CC0 1.0 meaning you can use any part freely without copyright and without attribution" ([AI security overview](https://owaspai.org/docs/ai_security_overview/)). Credited here anyway, as the page asks. |
| OWASP DevSecOps Maturity Model (DSOMM) | one category name, as an example of a field in `docs/opencre-data.md` | GPL-3.0 ([DevSecOps-MaturityModel-data LICENSE](https://github.com/devsecopsmaturitymodel/DevSecOps-MaturityModel-data/blob/main/LICENSE)). |

Creative Commons licences: CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>,
CC BY-SA 3.0 <https://creativecommons.org/licenses/by-sa/3.0/>, CC0 1.0
<https://creativecommons.org/publicdomain/zero/1.0/>. Excerpts are quoted as OpenCRE exports
them; generated reports may shorten them, and topic texts join them with other excerpts.

## Credit lines

- Topic names and links: OWASP OpenCRE, <https://opencre.org>.
- NIST text: National Institute of Standards and Technology. Republished courtesy of the
  National Institute of Standards and Technology.
- CWE: Copyright © 2006–2026, The MITRE Corporation. CWE, CWSS, CWRAF, and the CWE logo are
  trademarks of The MITRE Corporation. Licence, quoted from the CWE Terms of Use:

  > CWE™ is free to use by any organization or individual for any research, development,
  > and/or commercial purposes, per these CWE Terms of Use. Accordingly, The MITRE
  > Corporation hereby grants you a non-exclusive, royalty-free license to use CWE for
  > research, development, and commercial purposes. Any copy you make for such purposes is
  > authorized on the condition that you reproduce MITRE’s copyright designation and this
  > license in any such copy. CWE is a trademark of The MITRE Corporation.

- MITRE ATLAS: Copyright 2021-2026 MITRE, licensed under the Apache License, Version 2.0.
- ENISA: Source: European Union Agency for Cybersecurity (ENISA), *Securing Machine
  Learning Algorithms*, 2021.
- BIML: the two reports above, © their authors, Berryville Institute of Machine Learning,
  <https://berryvilleiml.com>, under the licences named.
- OWASP projects: © the OWASP Foundation and each project's contributors, under the
  licences named, <https://owasp.org>.

## Left out

- ISO/IEC 27001, Cloud Controls Matrix and ETSI: their section text is not committed (owner
  decision, 2026-12-03; ISO: "Any unauthorized use such as copying, scanning or
  distribution is prohibited", <https://www.iso.org/copyright.html>). Generated files print
  `[text omitted: licence]`. Known exception, accepted by the owner on 2026-12-03: two ISO
  27001 ids of the form `5.10 <title>` stay in the locked split and the results that copy
  its case ids (`CLAUDE.md`).
- Git history: commits before `2807ac5` still hold some of those titles (in generated docs
  and in a test fixture); `2807ac5` removed them from the current files. The owner decided
  on 2026-12-03 not to rewrite history, since only titles were found.
- PCI DSS, CAPEC and Secure Headers: none of their text is committed, and their licences
  were not checked. For PCI DSS, every current file and every past commit was searched on
  2026-12-03: the first 40 characters of each PCI DSS text in
  `data/processed/sections.jsonl`, matched with `git grep -F` against each commit of
  `git rev-list --all`. No match.
- What the running service shows (owner, 2026-12-03): `GET /topics/{cre_id}`, used by the
  UI and the MCP clients, returns full section text only for the standards in the table
  above; ISO 27001, Cloud Controls Matrix and ETSI show their section id and title; any
  other standard, PCI DSS included, shows its section id and `[text omitted: licence]`
  (`compliance_mapper/restricted.py`, `shown_text`).

## Open questions (not settled by this check)

1. **NIST AI 100-2 E2023** has authors from outside NIST, and NIST says such works "may be
   subject to copyright protection". Only short section titles are quoted.
2. **Share-alike.** Topic texts and generated reports place CC BY-SA excerpts next to text
   under other terms. Whether such a joined text is "adapted material", which CC BY-SA
   would require to be shared under CC BY-SA, is not settled here.
3. **OWASP AI Exchange.** The content is marked CC0 1.0, while the owaspai.org footer says
   "All Rights Reserved"; the content's own marking is taken as its licence.
4. **MITRE ATLAS.** The atlas.mitre.org site needs JavaScript, so its own terms page was
   not read; the licence above is the one of its data repository. Apache 2.0 asks that
   recipients get a copy of the licence; this file links to it and does not copy it.
5. **Model weights trained on this text (step 6, owner, 2026-12-05).** Step 6 fine-tunes
   `BAAI/bge-m3` on the section texts and topic texts of its training standards
   (`docs/STEP6.md`; the list: `docs/STEP6-DATA.md`). Every standard under CC BY-SA in
   the table above has expert links (`docs/data-summary.md`), so all of them are
   training standards: ASVS, BIML, OWASP Cheat Sheets, OWASP Proactive Controls, OWASP
   Top 10 2021, OWASP Top10 for LLM, OWASP Top10 for ML, OWASP Web Security Testing
   Guide (WSTG) and SAMM. The other training standards are under the terms in the same
   table: NIST SP 800-63, NIST SSDF and NIST AI 100-2 (the NIST statement; AI 100-2 is
   question 1), ENISA, MITRE ATLAS (Apache 2.0) and OWASP AI Exchange (CC0). Five of these
   (BIML, OWASP Top10 for ML, NIST 800-63, NIST AI 100-2, MITRE ATLAS) are validation
   standards: they only score the grid points and never enter a training input; they are
   listed here to be safe. Whether
   weights trained on CC BY-SA text are "adapted material" that share-alike would reach
   is an open question; this check does not settle it. The base model's own licence also
   applies to weights made from it; it is not checked here. Until the question is
   settled: the weights are **not published**; the only durable copy is a **private**
   Hugging Face Hub repo of the owner's (the private Kaggle notebook's output zips are
   deleted once that copy is verified), plus seed 1's copy on the laptop, which the live
   service loads since 2026-12-09 (`data/models/`, gitignored, mounted read-only into the
   API container); they are never committed to git and never
   downloaded in tests or CI. The training data holds no ISO 27001, Cloud Controls Matrix
   or ETSI text. DevSecOps Maturity Model (GPL-3.0), PCI DSS and CAPEC have automatic
   links only in OpenCRE (`docs/data-summary.md`), so none of their text is in it.
