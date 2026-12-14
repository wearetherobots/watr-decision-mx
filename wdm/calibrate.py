"""Fit one softmax temperature per question type on the calibration split (minimizes NLL).

    python -m wdm.calibrate --adapter runs/wdm-4b-v0 --data data/calib.jsonl
Writes <adapter>/calibration.json, which the evaluator and the server load automatically.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .metrics import compute
from .mlx_backend import DecisionModel, softmax_np
from .runtime import DEFAULT_MODEL


def fit_temperature(logits, targets, grid=None) -> float:
    grid = grid if grid is not None else np.exp(np.linspace(np.log(0.2), np.log(5.0), 97))
    best_t, best = 1.0, float("inf")
    for t in grid:
        nll = 0.0
        for z, y in zip(logits, targets):
            zz = z / t
            lp = zz - (np.log(np.exp(zz - zz.max()).sum()) + zz.max())
            nll -= float((np.asarray(y) * lp).sum())
        nll /= max(1, len(logits))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="data/calib.jsonl")
    ap.add_argument("--out", default=None, help="default: <adapter>/calibration.json")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    with open(a.data, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if a.limit:
        recs = recs[: a.limit]
    dm = DecisionModel(a.model, adapter_path=a.adapter)
    logits, _ = dm.option_logits(recs, progress="calibration")
    temps, report = {}, {}
    for kind in ("noul", "choice", "score"):
        idx = [i for i, r in enumerate(recs) if r["kind"] == kind]
        if not idx:
            temps[kind] = 1.0
            continue
        z = [logits[i] for i in idx]
        y = [recs[i]["target"] for i in idx]
        t = fit_temperature(z, y) if len(idx) >= 20 else 1.0
        temps[kind] = t
        sub = [recs[i] for i in idx]
        before = compute(sub, [softmax_np(v) for v in z])
        after = compute(sub, [softmax_np(v / t) for v in z])
        report[kind] = {"n": len(idx), "temperature": round(t, 4),
                        "nll": [round(before["nll"], 4), round(after["nll"], 4)],
                        "ece": [round(before["ece"], 4), round(after["ece"], 4)],
                        "ece_soft": [round(before["ece_soft"], 4), round(after["ece_soft"], 4)],
                        "kl": [round(before["kl"], 4), round(after["kl"], 4)],
                        "soft_share": round(after["soft_share"], 3),
                        "accuracy": round(after["accuracy"], 4)}
        print(f"[calib] {kind:6s} n={len(idx):5d} T={t:.3f} | NLL {before['nll']:.4f}->{after['nll']:.4f} | ECE-soft {before['ece_soft']:.4f}->{after['ece_soft']:.4f} | KL {before['kl']:.4f}->{after['kl']:.4f} | ECE {before['ece']:.4f}->{after['ece']:.4f}")
    out = a.out or os.path.join(a.adapter or ".", "calibration.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"temperature": temps, "report": report, "data": a.data}, f, indent=1)
    print(f"[calib] saved {out}")


if __name__ == "__main__":
    main()
