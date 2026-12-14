---
license: apache-2.0
language:
- es
- en
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: mlx
pipeline_tag: text-classification
tags:
- decision-model
- system-one
- typed-decisions
- calibrated-probabilities
- es-MX
- cfdi
- sat
- repse
---

# WATR Decision MX 4B (draft)

Open decision model for Mexican Spanish. Given a state (text/JSON) and typed questions (`noul`, `choice`, `score`), it
returns a calibrated probability for every option in a single forward pass, without generating text. Request format is
compatible with TypeSafe Jev and Cloudflare Clef (System One schema).

- **Developed by:** WATR (We Are The Robots), Mexico City
- **Base model:** Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0), LoRA rank 16 on all blocks, merged
- **Languages:** Spanish (Mexico) first; English
- **License:** Apache-2.0 (pending counsel confirmation of training-data obligations; see DATA_LICENSES.md)

## Intended use

Routing and triage, intent classification, compliance pre-checks (CFDI fields, REPSE, SAT lists), moderation,
lead scoring, LLM-as-judge scoring and agent guardrails in Mexican business workflows. Not a chat model.

## Out of scope / limitations

- **Not tax, legal or labor advice.** Compliance outputs are pre-checks; a qualified person must confirm decisions with
  fiscal or legal effect. SAT lists and REPSE status must come from the live official sources (e.g. SAT69/REPSia MCP
  tools); the model only reasons over the state it is given.
- Up to 26 options per question; text/JSON only in v0 (no images).
- Synthetic compliance data follows WATR policies documented in DATA_LICENSES.md; organisations with different
  policies should fine-tune or override.

## Evaluation (Decisión-MX v0)

| Model | mx_cumplimiento | mx_curado | minds14_banca_es | massive_es | pawsx_es | typed_decisions_es | Decisión-MX score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 zero-shot | 0.858 | 0.953 | 0.928 | 0.843 | 0.720 | 0.612 | 0.819 |
| WATR Decision MX 4B, quick profile (7,050 decisions) | 0.966 | 0.965 | 0.953 | 0.912 | 0.833 | 0.711 | 0.890 |
| **WATR Decision MX 4B, medium profile (24,407 decisions)** | 0.974 | 0.965 | 0.959 | 0.940 | 0.882 | 0.787 | 0.918 |
| Cloudflare clef-flash | — | — | — | — | — | — | — |
| TypeSafe Jev | — | — | — | — | — | — | — |

## Training data

License-filtered mix (see DATA_LICENSES.md for licences and attribution): DecisionBank (permissive rows),
SN92 specialists (CC BY 4.0, open-weight labelers), MASSIVE es (CC BY 4.0), PAWS-X es, Typed Decisions ES (Apache-2.0),
and WATR's rule-labelled es-MX compliance generator over official SAT catalogs. No outputs of Jev or other TypeSafe
products. Attribution: DecisionBank (Geuter et al., 2026, arXiv 2610.17205); REAX / decisionmodels SN92 specialists;
MASSIVE (FitzGerald et al., 2022); PAWS-X (Yang et al., 2019; Google LLC); MINDS-14 (Gerz et al., 2021).
