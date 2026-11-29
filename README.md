# compliance-mapper

Map one security rule in plain English (e.g. "All admin logins need an OTP") to the matching
topic(s) in [OWASP OpenCRE](https://opencre.org), and through those topics show the linked
sections of other standards. Every change is measured with recall@k and MRR against
OpenCRE's expert links.

Week 1 of 4 is in progress: data, leakage check, embedding baseline, eval v1.
See `CLAUDE.md` for rules and roadmap, `docs/CONTRACTS.md` for formats.
