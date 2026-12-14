# Decisión-MX — review protocol (required before publication)

`mx_curado` (85 decisions) was drafted with AI assistance and is **not yet human-validated**. `mx_cumplimiento`
labels come from code, but the rules encode WATR policy and need a fiscal reviewer's sign-off.

1. Two reviewers (one fiscal/legal, one operations) label every curated question blind, without seeing the gold.
2. Agreement with the gold and between reviewers is recorded per item (`review.csv`: id, reviewer, answer, note).
3. Items where either reviewer disagrees with the gold are fixed, converted to multiple accepted answers
   (`gold` as a list), or removed. Target: ≥ 95% two-reviewer agreement.
4. Rules in `wdm/data/sat_mx.py` and the policies in `DATA_LICENSES.md` are reviewed against the current RMF,
   Anexo 20 (Guía de llenado CFDI 4.0) and LFT/REPSE guidance; any change bumps the benchmark version.
5. Expansion to v1: add 200+ cases from real, anonymized WATR workflows (no personal data), keep 20% sealed.
