"""Evaluate on the Decisión-MX benchmark — a local MLX model or any System One HTTP endpoint.

Local (base model zero-shot, or with adapter + calibration):
    python -m wdm.evaluate --bench bench --adapter runs/wdm-4b-v0 --out runs/wdm-4b-v0/eval

Remote (Jev, Cloudflare Clef, a KnowLine/GLiDE server, or this repo's own server):
    python -m wdm.evaluate --bench bench --endpoint http://127.0.0.1:8017/v1/systemone --remote-model watr-decision-mx
    python -m wdm.evaluate --bench bench \
        --endpoint https://api.cloudflare.com/client/v4/accounts/$CF_ACCOUNT/ai/run/@cf/cloudflare/clef-flash \
        --remote-model clef-flash --header "Authorization: Bearer $CF_TOKEN"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import urllib.request
from typing import Dict, List

import numpy as np

from . import report
from .metrics import compute, compute_by_kind
from .runtime import DEFAULT_MODEL


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def question_of(r: dict) -> dict:
    if r["kind"] == "noul":
        return {"type": "noul", "instructions": r["instructions"],
                "criteria": {"true": r["options"][0]["description"], "false": r["options"][1]["description"]}}
    if r["kind"] == "score":
        return {"type": "score", "instructions": r["instructions"], "criteria": [o["description"] for o in r["options"]]}
    return {"type": "choice", "instructions": r["instructions"], "criteria": {o["key"]: o["description"] for o in r["options"]}}


def probs_from_answer(r: dict, ans: dict) -> np.ndarray:
    n = len(r["options"])
    keys = [o["key"] for o in r["options"]]
    if not isinstance(ans, dict):
        return np.full(n, 1.0 / n)
    if r["kind"] == "noul" and "noul" in ans:
        p = float(ans["noul"])
        return np.array([p, 1 - p])
    probs = ans.get("probabilities")
    if isinstance(probs, dict) and probs:
        v = np.array([float(probs.get(k, 0.0)) for k in keys])
        if v.sum() > 0:
            return v / v.sum()
    if isinstance(probs, list) and len(probs) == n:
        v = np.array(probs, dtype=float)
        return v / v.sum()
    v = np.full(n, 1e-6)
    if r["kind"] == "choice" and ans.get("choice") in keys:
        v[keys.index(ans["choice"])] = 1.0
    elif r["kind"] == "score" and "score" in ans:
        v[int(round(min(n - 1, max(0, float(ans["score"])))))] = 1.0
    return v / v.sum()


def remote_predict(recs: List[dict], endpoint: str, model: str, headers: Dict[str, str], timeout: int = 120):
    groups: Dict[str, List[int]] = {}
    for i, r in enumerate(recs):
        sid = (r.get("meta") or {}).get("state_id") or r["state"]
        groups.setdefault(sid, []).append(i)
    probs: List[np.ndarray] = [None] * len(recs)  # type: ignore[list-item]
    failed: List[int] = []
    t0 = time.perf_counter()
    for idxs in groups.values():
        qs = {f"q{j}": question_of(recs[i]) for j, i in enumerate(idxs)}
        payload = {"model": model, "state": recs[idxs[0]]["state"], "questions": qs}
        req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **headers}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            if not failed:
                print(f"[remote] request failed: {e}")
            body = {}
        if isinstance(body.get("result"), dict):  # Cloudflare Workers AI wraps the payload
            body = body["result"]
        answers = body.get("answers") or {}
        for j, i in enumerate(idxs):
            ans = answers.get(f"q{j}")
            if not isinstance(ans, dict):
                failed.append(i)
            probs[i] = probs_from_answer(recs[i], ans)
    return probs, time.perf_counter() - t0, failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="bench-data")
    ap.add_argument("--subsets", default="", help="comma-separated subset names (default: all files in --bench)")
    ap.add_argument("--limit", type=int, default=0, help="max items per subset (quick checks)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--calibration", default=None, help="default: <adapter>/calibration.json if present")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--remote-model", default="watr-decision-mx")
    ap.add_argument("--header", action="append", default=[], help="'Name: value' (repeatable)")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--label", default=None, help="name shown in the results table")
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.bench, "*.jsonl")))
    if a.subsets:
        wanted = set(a.subsets.split(","))
        files = [f for f in files if os.path.basename(f)[:-6] in wanted]
    dm = None
    if not a.endpoint:
        from .mlx_backend import DecisionModel
        calib = a.calibration or (os.path.join(a.adapter, "calibration.json") if a.adapter else None)
        a.model = a.model or DEFAULT_MODEL
        dm = DecisionModel(a.model, adapter_path=a.adapter, calibration_path=calib)
    headers = dict(h.split(":", 1) for h in a.header)
    headers = {k.strip(): v.strip() for k, v in headers.items()}

    results, preds_dump = {}, []
    for path in files:
        name = os.path.basename(path)[:-6]
        recs = read_jsonl(path)
        if a.limit:
            recs = recs[: a.limit]
        t0 = time.perf_counter()
        failed: List[int] = []
        if dm is not None:
            probs, _ = dm.predict_proba(recs, progress=name)
            secs = time.perf_counter() - t0
        else:
            probs, secs, failed = remote_predict(recs, a.endpoint, a.remote_model, headers)
            if len(failed) == len(recs):
                raise SystemExit(f"[remote] every request for {name} failed — check the endpoint, model name and headers")
        m = compute(recs, probs)
        bk = compute_by_kind(recs, probs)
        if bk:
            m["by_kind"] = bk
        m["ms_per_decision"] = 1000 * secs / max(1, len(recs))
        if failed:
            m["failed_decisions"] = len(failed)
            print(f"[remote] WARNING: {len(failed)}/{len(recs)} decisions in {name} had no answer and were scored as uniform")
        results[name] = m
        print(f"[eval] {name:22s} n={m['n']:5d} acc={m['accuracy']:.3f} f1={m['macro_f1']:.3f} ece={m['ece']:.3f} ece_soft={m['ece_soft']:.3f} kl={m['kl']:.3f} | {m['ms_per_decision']:.1f} ms/decision", flush=True)
        for r, p in zip(recs, probs):
            preds_dump.append({"subset": name, "id": r["id"], "label": r["label"], "pred": int(np.argmax(p)),
                               "probs": [round(float(x), 5) for x in p]})
    label = a.label or (a.remote_model if a.endpoint else (f"{a.model}+{os.path.basename(a.adapter.rstrip('/'))}" if a.adapter else f"{a.model} (zero-shot)"))
    summary = report.write(a.out, label, results, preds_dump)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
