"""Decision metrics: accuracy, macro-F1, NLL, KL, Brier, ECE and target-aware ECE.

Two calibration numbers are reported because some subsets carry a label DISTRIBUTION, not one label:

``ece``       confidence vs. agreement with the top label (the usual definition).
``ece_soft``  confidence vs. the probability that the predicted option is right under the target
              distribution. Where the target is one-hot, or the item lists accepted answers, it
              equals ``ece``.

On soft-labelled data ``ece`` is not a calibration measure: a model that reproduces the labelers'
distribution exactly (say 0.6 on the top option) agrees with the top label every time, so ``ece``
reports 0.4 for a perfectly calibrated model. Use ``ece_soft`` and ``kl`` there.

``kl`` = NLL minus the entropy of the targets: the part of the NLL the model could still remove
(0 for a model that matches the targets; equal to NLL on one-hot data).
"""
from __future__ import annotations

import collections
from typing import Dict, List, Sequence

import numpy as np


def accepted(record: dict) -> List[int]:
    return list(record.get("meta", {}).get("accepted") or [record["label"]])


def record_has_accepted(record: dict) -> bool:
    return bool(record.get("meta", {}).get("accepted"))


def _ece(confs, outcomes, n_bins: int = 15) -> float:
    c, o = np.asarray(confs, dtype=float), np.asarray(outcomes, dtype=float)
    ece = 0.0
    edges = np.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            ece += m.mean() * abs(o[m].mean() - c[m].mean())
    return float(ece)


def compute_by_kind(records: Sequence[dict], probs: Sequence[np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Metrics per question type, for subsets that mix types."""
    out = {}
    for kind in ("noul", "choice", "score"):
        idx = [i for i, r in enumerate(records) if r["kind"] == kind]
        if idx and len(idx) < len(records):
            m = compute([records[i] for i in idx], [probs[i] for i in idx])
            out[kind] = {k: m[k] for k in ("n", "accuracy", "confidence", "ece", "ece_soft", "kl")}
    return out


def compute(records: Sequence[dict], probs: Sequence[np.ndarray], n_bins: int = 15) -> Dict[str, float]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    correct, nll, brier, confs, soft_ok, ent = [], [], [], [], [], []
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r, p in zip(records, probs):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
        p = p / p.sum()
        t = np.asarray(r["target"], dtype=np.float64)
        pred = int(np.argmax(p))
        ok = pred in accepted(r)
        correct.append(ok)
        confs.append(float(p[pred]))
        is_soft = float(t.max()) < 0.999 and not record_has_accepted(r)
        soft_ok.append(float(t[pred]) if is_soft else float(ok))
        ent.append(float(-(t[t > 0] * np.log(t[t > 0])).sum()))
        nll.append(float(-(t * np.log(p)).sum()))
        brier.append(float(((p - t) ** 2).sum()))
        gold_key = f"{r['kind']}:{r['options'][r['label']]['key']}"
        pred_key = f"{r['kind']}:{r['options'][pred]['key']}"
        if ok:
            tp[gold_key] += 1
        else:
            fp[pred_key] += 1
            fn[gold_key] += 1
    classes = set(tp) | set(fn)
    f1s = []
    for c in classes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    ece = _ece(confs, correct, n_bins)
    ece_soft = _ece(confs, soft_ok, n_bins)
    return {
        "n": n,
        "accuracy": float(np.mean(correct)),
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "nll": float(np.mean(nll)),
        "kl": float(np.mean(nll) - np.mean(ent)),
        "brier": float(np.mean(brier)),
        "ece": float(ece),
        "ece_soft": float(ece_soft),
        "confidence": float(np.mean(confs)),
        "soft_share": float(np.mean([float(max(r["target"])) < 0.999 for r in records])),
    }
