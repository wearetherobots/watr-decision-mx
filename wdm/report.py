"""Result files shared by the evaluator and the rescorer (no MLX import)."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

NOTE = ("ECE compares confidence with agreement on the top label. On subsets whose targets are label "
        "distributions (Soft = share of such items) it is not a calibration measure; read ECE-soft and KL there.")


def summarize(results: Dict[str, dict]) -> dict:
    if not results:
        return {}
    es = [k for k in results if k != "typed_decisions_es"]
    return {"decision_mx_score": float(np.mean([v["accuracy"] for v in results.values()])),
            "es_mx_core": float(np.mean([results[k]["accuracy"] for k in es])) if es else None,
            "n": int(sum(v["n"] for v in results.values()))}


def markdown(label: str, results: Dict[str, dict], summary: dict) -> str:
    lines = [f"# Decisión-MX results — {label}", "",
             "| Subset | n | Accuracy | Macro-F1 | ECE | ECE-soft | KL | Soft | ms/decision |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in results.items():
        ms = f"{v['ms_per_decision']:.1f}" if v.get("ms_per_decision") is not None else "—"
        lines.append(f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | {v['ece']:.3f} | "
                     f"{v['ece_soft']:.3f} | {v['kl']:.3f} | {100 * v['soft_share']:.0f}% | {ms} |")
    if summary:
        core = f" · es-MX core (excl. Typed Decisions): {summary['es_mx_core']:.3f}" if summary.get("es_mx_core") is not None else ""
        lines += ["", f"**Decisión-MX score (macro accuracy): {summary['decision_mx_score']:.3f}**{core}"]
    kinds = [(k, v["by_kind"]) for k, v in results.items() if v.get("by_kind")]
    if kinds:
        lines += ["", "By question type (subsets that mix types):", "",
                  "| Subset | Type | n | Accuracy | Confidence | ECE | ECE-soft | KL |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for k, bk in kinds:
            for kind, m in bk.items():
                lines.append(f"| {k} | {kind} | {m['n']} | {m['accuracy']:.3f} | {m['confidence']:.3f} | {m['ece']:.3f} | "
                             f"{m['ece_soft']:.3f} | {m['kl']:.3f} |")
    lines += ["", NOTE]
    return "\n".join(lines) + "\n"


def write(out: str, label: str, results: Dict[str, dict], preds: Optional[List[dict]] = None) -> dict:
    summary = summarize(results)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"label": label, "summary": summary, "subsets": results}, f, ensure_ascii=False, indent=1)
    if preds is not None:
        with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write(markdown(label, results, summary))
    return summary


def comparison(runs: List[dict]) -> str:
    """runs: [{"label", "subsets", "summary"}] -> one table per metric, runs as columns."""
    names = []
    for r in runs:
        names += [k for k in r["subsets"] if k not in names]
    head = "| Subset | n | " + " | ".join(r["label"] for r in runs) + " |"
    sep = "|---|---:|" + "---:|" * len(runs)
    out = ["# Decisión-MX comparison", ""]
    for metric, title in (("accuracy", "Accuracy"), ("ece_soft", "ECE-soft (calibration against the target distribution; lower is better)"),
                          ("kl", "KL to the targets (lower is better)"), ("ece", "ECE against the top label (see note)")):
        out += [f"## {title}", "", head, sep]
        for k in names:
            n = next((r["subsets"][k]["n"] for r in runs if k in r["subsets"]), 0)
            cells = [f"{r['subsets'][k][metric]:.3f}" if k in r["subsets"] else "—" for r in runs]
            out.append(f"| {k} | {n} | " + " | ".join(cells) + " |")
        if metric == "accuracy":
            cells = [f"**{r['summary']['decision_mx_score']:.3f}**" for r in runs]
            out.append(f"| **Decisión-MX score** | {sum(next((r['subsets'][k]['n'] for r in runs if k in r['subsets']), 0) for k in names)} | " + " | ".join(cells) + " |")
        out.append("")
    out.append(NOTE)
    return "\n".join(out) + "\n"
