"""Recompute benchmark metrics from saved predictions — no model, no GPU, a few seconds.

    python -m wdm.rescore runs/baseline-Qwen3-4B-Instruct-2507 runs/wdm-4b-quick/eval runs/wdm-4b-medium/eval \\
        --labels "untuned,quick,medium" --compare runs/comparison.md

Each folder must hold the predictions.jsonl written by wdm.evaluate. Its results.json and results.md are
rewritten with the current metric set (label and ms/decision are kept). Use this after a metrics change,
or to put several runs side by side.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np

from . import report
from .metrics import compute, compute_by_kind


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def rescore(folder: str, bench: str) -> dict:
    preds = read_jsonl(os.path.join(folder, "predictions.jsonl"))
    old = {}
    if os.path.exists(os.path.join(folder, "results.json")):
        with open(os.path.join(folder, "results.json"), encoding="utf-8") as f:
            old = json.load(f)
    by_subset: Dict[str, List[dict]] = {}
    for p in preds:
        by_subset.setdefault(p["subset"], []).append(p)
    results = {}
    for name, ps in by_subset.items():
        recs = {r["id"]: r for r in read_jsonl(os.path.join(bench, f"{name}.jsonl"))}
        missing = [p["id"] for p in ps if p["id"] not in recs]
        if missing:
            raise SystemExit(f"[rescore] {folder}: {len(missing)} predictions of {name} are not in {bench} (different benchmark build?)")
        rr = [recs[p["id"]] for p in ps]
        pp = [np.asarray(p["probs"], dtype=float) for p in ps]
        m = compute(rr, pp)
        bk = compute_by_kind(rr, pp)
        if bk:
            m["by_kind"] = bk
        prev = (old.get("subsets") or {}).get(name) or {}
        m["ms_per_decision"] = prev.get("ms_per_decision")
        if prev.get("failed_decisions"):
            m["failed_decisions"] = prev["failed_decisions"]
        if prev and abs(prev.get("accuracy", m["accuracy"]) - m["accuracy"]) > 1e-9:
            print(f"[rescore] WARNING {folder} {name}: accuracy {prev['accuracy']:.4f} in results.json, {m['accuracy']:.4f} recomputed")
        results[name] = m
    label = old.get("label") or os.path.basename(folder.rstrip("/"))
    summary = report.write(folder, label, results)
    print(f"[rescore] {folder}: score {summary['decision_mx_score']:.3f} | " + " ".join(
        f"{k}={v['accuracy']:.3f}/{v['ece_soft']:.3f}" for k, v in results.items()) + "  (accuracy/ECE-soft)")
    return {"label": label, "subsets": results, "summary": summary}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="folders holding predictions.jsonl")
    ap.add_argument("--bench", default="bench-data")
    ap.add_argument("--labels", default="", help="comma-separated column names for --compare (default: folder labels)")
    ap.add_argument("--compare", default=None, help="write a side-by-side markdown table here")
    a = ap.parse_args(argv)
    runs = [rescore(f, a.bench) for f in a.folders]
    labels = [x.strip() for x in a.labels.split(",") if x.strip()]
    if labels and len(labels) != len(runs):
        raise SystemExit("--labels needs one name per folder")
    for r, name in zip(runs, labels):
        r["label"] = name
    if a.compare:
        os.makedirs(os.path.dirname(a.compare) or ".", exist_ok=True)
        with open(a.compare, "w", encoding="utf-8") as f:
            f.write(report.comparison(runs))
        print(f"[rescore] comparison written to {a.compare}")


if __name__ == "__main__":
    main()
