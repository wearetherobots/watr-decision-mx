# WATR Decision MX (v0.1.4)

An open, **Jev-compatible decision model for Mexican Spanish**, plus **Decisión-MX**, the first es-MX benchmark for
typed decisions. The model reads a state (text or JSON) and typed questions — `noul` (sí/no), `choice` (one of named
options), `score` (ordered levels) — and returns a calibrated probability for every option in **one forward pass,
with zero output tokens**. Same request shape as TypeSafe Jev and Cloudflare Clef, so clients only change the base URL.

| | |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0, standard attention). Qwen3.5 is **not trainable** with MLX (see Known limits) |
| Method | LoRA (rank 16, all blocks) trained on the option-letter logits at the answer position (soft targets), temperature-calibrated per question type |
| Training hardware | Apple silicon via MLX (target: M5, 128 GB). The Linux CPU build of MLX runs the same code for tests |
| Data policy | Commercially usable sources only (Apache/MIT/BSD/CC-BY/CC0, filtered per row); **no Jev/TypeSafe outputs**; no NC or research-only rows. See `DATA_LICENSES.md` |
| Output license (intended) | Apache-2.0 for code and weights, subject to counsel sign-off |

## How it works

```
state + question + lettered options ──► chat template ──► Qwen3 backbone ──► hidden state of the LAST token
                                                                                    │
                                     softmax(logits[A..Z] / T_kind) ◄── LM head (B×V, not B×T×V)
```

- The prefix is built by `wdm/prompt.py` and is **identical in training and inference** (Qwen3 chat template with
  `enable_thinking=False`), so there is no train/serve skew.
- Training loss = cross-entropy over the K option letters only; option order is shuffled for `choice`/`noul`
  (removes position bias), kept for `score` (ordinal).
- Calibration fits one temperature per type on a held-out split (`wdm/calibrate.py`).

## Run it on the M5

```bash
cd watr-decision-mx
./scripts/setup_m5.sh            # Python 3.12 venv via uv (mlx-lm needs Python >= 3.11; macOS ships 3.9)
source .venv/bin/activate

# A. Pipeline check (7,050 decisions, ~2.0M tokens): downloads the 8 GB base model, probes, trains, benchmarks
PROFILE=quick ./scripts/run_m5.sh        # -> runs/wdm-4b-quick   (done 2-3 Dec 2026: 126.7 min of training)

# B. Spanish-focused overnight run (24,407 decisions, 71.2% Spanish, ~6.5M tokens, 3,100 steps)
PROFILE=medium ./scripts/run_m5.sh       # -> runs/wdm-4b-medium  (~7 h at 281 tok/s; less with a free GPU)

# C. Full mix (59,557 decisions, 49.6% Spanish, ~18.3M tokens)
PROFILE=standard ./scripts/run_m5.sh     # -> runs/wdm-4b-standard
```

| Profile | Decisions | Spanish | Tokens/epoch | Long English rows |
|---|---:|---:|---:|---|
| quick | 7,050 | 53.7% | ~2.0M | kept (up to 1,536 tokens) |
| medium | 24,407 | 71.2% | ~6.5M | dropped (English rows capped at ~600 estimated tokens) |
| standard | 59,557 | 49.6% | ~18.3M | kept |

The benchmark files are byte-identical for every profile, so runs are directly comparable.

**Interrupted run:** run the same command again. The trainer saves a checkpoint every 250 steps
(`SAVE_EVERY`) and `--resume` (on by default in `run_m5.sh`, `RESUME=0` to start over) reloads the newest one and
continues the learning-rate schedule from that step; optimizer moments restart. The script also runs `caffeinate`
so the Mac does not idle-sleep; keep it on power.

`run_m5.sh` runs: build data → memory/speed probe → zero-shot baseline of the base model → LoRA training → calibration → benchmark.
Output is unbuffered, every scoring step prints progress with peak memory, and any step aborts if MLX peak memory passes
60% of RAM (`WDM_MAX_GB` overrides; `BATCH_TOKENS` sets tokens per training step, default 4096).
Each step can also be run by hand:

```bash
python -m wdm.data.build --profile standard                    # data/ + bench-data/ (+ .cache/ ≈ 0.6 GB)
python -m wdm.evaluate --out runs/baseline-4b                       # zero-shot reference
python -m wdm.train_mlx --data data --probe 3                   # worst-case memory + speed, saves nothing
python -m wdm.train_mlx --data data --out runs/wdm-4b-v0
python -m wdm.calibrate --adapter runs/wdm-4b-v0
python -m wdm.evaluate --adapter runs/wdm-4b-v0 --out runs/wdm-4b-v0/eval
python -m wdm.server   --adapter runs/wdm-4b-v0 --port 8017
```

Measured on an M5 Max (128 GB) whose GPU was shared with another training job: median 281 tok/s (range 94–420),
peak 52.9 GB. The probe and the trainer print the real `tok/s`, peak memory and an ETA every 10 steps and dev accuracy every 200 steps; if dev loss is still falling at the
end, add `--epochs 1.5`. If loss plateaus early, try `--lr 5e-5`. Adapters are standard mlx-lm adapters, so
`mlx_lm.fuse --model Qwen/Qwen3-4B-Instruct-2507 --adapter-path runs/wdm-4b-v0 --save-path models/watr-decision-mx-4b` produces a
standalone model (serve it with `--model models/watr-decision-mx-4b` and no `--adapter`).

## API (Jev / System One compatible)

```bash
curl -s localhost:8017/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "watr-decision-mx",
  "state": {"canal": "whatsapp", "mensaje": "Me cobraron dos veces la mensualidad de octubre"},
  "questions": {
    "reembolso": {"type": "noul", "instructions": "¿El cliente pide un reembolso?"},
    "area": {"type": "choice", "instructions": "¿Qué área atiende?",
             "criteria": {"facturacion": "Cobros y reembolsos", "soporte": "Fallas técnicas"}},
    "urgencia": {"type": "score", "instructions": "¿Qué tan urgente es?", "criteria": ["Baja", "Media", "Alta"]}
  }}'
```

The response carries `answers.{name}` with `noul` = P(sí); `choice`, `confidence`, `probabilities` for choice; and `score`
(expected level), `level`, `probabilities`, `legend` for score, plus `usage.output_tokens = 0`. `/v1/decisions` is an alias.
Set `WDM_API_KEY` to require `Authorization: Bearer <key>`. Up to 26 options per question; text/JSON states only in v0.

## Decisión-MX benchmark

| Subset | Decisions | What it measures | Labels |
|---|---:|---|---|
| `mx_cumplimiento` | 800 | 16 SAT/CFDI/nómina/REPSE/69-B families, **unseen phrasings** | rules over official SAT catalogs |
| `mx_curado` | 85 | es-MX business cases (atención, cobranza, RH, fraude, TI, ventas, legal, logística) | hand-written, pending 2-reviewer sign-off (`bench/REVIEW.md`) |
| `minds14_banca_es` | 486 | banking call intents, human transcripts | human |
| `massive_es` | 600 | assistant intents (8 candidates each) | human |
| `pawsx_es` | 600 | paraphrase yes/no (human-translated test) | human |
| `typed_decisions_es` | 2,000 | Spanish translation of the public Typed Decisions benchmark (agent ops, support, invoices, security) | soft gold distributions |

Headline: **Decisión-MX score** = macro accuracy over subsets; also reported: macro-F1, ECE, ECE-soft, KL, ms/decision.

**Calibration on soft-labelled subsets.** `typed_decisions_es` carries a label distribution per item (the labelers
put 0.66 on their top option on average). Plain ECE compares confidence with agreement on the top label, so there it
is not a calibration measure: a model that reproduces the labelers exactly scores ECE 0.33, and a model that is
always right at 0.99 confidence scores 0.01. `ECE-soft` compares confidence with the probability that the predicted
option is right under the target distribution, and `KL` is the NLL above the entropy of the targets. On one-hot
subsets ECE-soft equals ECE. To refresh the metrics of earlier runs without a GPU and put runs side by side:

```bash
python -m wdm.rescore runs/baseline-Qwen3-4B-Instruct-2507 runs/wdm-4b-quick/eval runs/wdm-4b-medium/eval \
    --labels "untuned,quick,medium" --compare runs/comparison.md
```

### Head-to-head against Jev, Clef or any System One endpoint

```bash
python -m wdm.evaluate --endpoint "https://api.cloudflare.com/client/v4/accounts/$CF_ACCOUNT/ai/run/@cf/cloudflare/clef-flash" \
  --remote-model clef-flash --header "Authorization: Bearer $CF_TOKEN" --out runs/clef-flash
python -m wdm.evaluate --endpoint http://127.0.0.1:8017/v1/systemone --remote-model watr-decision-mx --out runs/wdm-http
```
Remote failures are counted and reported (`failed_decisions`), never silently scored.

## Repository map

```
wdm/schema.py        record format, Jev request ⇄ records ⇄ answers
wdm/prompt.py        prompt + letter readout (shared by train/serve)
wdm/mlx_backend.py   last-token logits, batching, DecisionModel
wdm/train_mlx.py     LoRA training on option logits (soft targets, option shuffling, checkpoints)
wdm/calibrate.py     per-type temperature scaling
wdm/evaluate.py      benchmark runner (local MLX or HTTP endpoint)
wdm/rescore.py       recompute metrics from saved predictions, compare runs (no model, no GPU)
wdm/report.py        results.json / results.md / comparison tables
wdm/server.py        FastAPI /v1/systemone server (single MLX worker thread)
wdm/data/sources.py  DecisionBank, SN92, MASSIVE, PAWS-X, MINDS-14, Typed Decisions → records (licence-filtered)
wdm/data/sat_mx.py   es-MX compliance generator (16 families, rule-derived labels)
wdm/data/bench_curated.py  curated es-MX benchmark (eval only)
wdm/data/build.py    profiles, splits, leakage guard, stats
assets/sat_catalogs/ SAT catalogs (CFDI 4.0 / Nómina 1.2) extracted from satcfdi (MIT)
```

## Known limits and what has been validated

- **Validated on Metal (M5 Max, 128 GB).** Quick profile, 2–3 Dec 2026 (GPU shared with another job): 126.7 min,
  median 281 tok/s, peak 52.9 GB. Medium profile, 3 Dec 2026 (GPU free): 110.6 min, median 1,038 tok/s, peak 51.5 GB;
  whole run 2 h 10 min. Decisión-MX, 4,571 decisions:

  | Subset | n | Accuracy untuned | quick | medium | ECE-soft untuned | quick | medium |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | mx_cumplimiento | 800 | 0.858 | 0.966 | 0.974 | 0.128 | 0.017 | 0.013 |
  | mx_curado | 85 | 0.953 | 0.965 | 0.965 | 0.046 | 0.090 | 0.071 |
  | minds14_banca_es | 486 | 0.928 | 0.953 | 0.959 | 0.067 | 0.023 | 0.025 |
  | massive_es | 600 | 0.843 | 0.912 | 0.940 | 0.148 | 0.023 | 0.020 |
  | pawsx_es | 600 | 0.720 | 0.833 | 0.882 | 0.277 | 0.032 | 0.037 |
  | typed_decisions_es | 2000 | 0.612 | 0.711 | 0.787 | 0.433 | 0.029 | 0.018 |
  | **Decisión-MX score** | 4571 | **0.819** | **0.890** | **0.918** | | | |

  `typed_decisions_es` KL to the targets: 5.04 untuned, 0.147 quick, 0.088 medium. Its plain ECE moved the other
  way (0.336, 0.113, 0.156) for the reason given under "Calibration on soft-labelled subsets"; it is not evidence
  of worse calibration. Dev accuracy on the medium run plateaued from step 1,200 of 3,100.

  Read with care: four of the six subsets have sibling training data from the same source (different rows, held-out
  phrasings or groups). Only `minds14_banca_es` and `mx_curado` come from sources never seen in training, and the
  gain there is small (+3.1 points; +1 item). `mx_curado` is too easy to separate models and has no human sign-off.
- The v0.1.1 baseline step (26–27 Nov) reached 102 GB of Metal memory with Qwen3.5-4B; it finished, slowly. v0.1.2
  caps MLX's buffer cache, scores the longest batches first, prints progress, and aborts over budget.
- **Qwen3.5 cannot be trained with MLX.** mlx-lm runs its linear-attention layers as a per-token Python loop in
  training mode and keeps a 32×128×128 float32 state (2.1 MB) per token and layer for backprop: at least 50 MB per
  token across the 24 linear layers of the 4B model. The trainer refuses these models; use PyTorch on a GPU for them.
- Validated on Linux/CPU with tiny random models of both architectures: data build, probe, LoRA training (loss falls
  on an overfit set), adapter save/reload, calibration, benchmark, memory guard, server, HTTP evaluation.
- **Not validated:** the standard profile on Metal, resume-from-checkpoint on Metal (tested on Linux/CPU only), any
  comparison with Clef or Jev, and the compliance rules in `sat_mx.py` against a fiscal specialist's review.

## Roadmap

1. Head-to-head with Clef-flash and Jev through `wdm.evaluate --endpoint` (0.918 has no external reference yet).
2. Human review of `mx_curado` (2 reviewers) and expansion to 300+ cases from real, anonymized WATR workflows.
3. PyTorch/vLLM serving backend for AWS GPU deployment; prefix caching for many questions over one state.
4. Qwen3.5-4B/9B variants trained with PyTorch on a GPU (the base most open decision models use; adds vision states).
