"""Unified decision record + conversion to/from the Jev-compatible (System One) request schema.

Record (one question about one state):
{
  "id": str, "source": str, "license": str, "lang": str, "domain": str,
  "kind": "noul" | "choice" | "score",
  "state": str,                      # JSON objects are serialized with ensure_ascii=False
  "instructions": str,               # the question
  "options": [{"key": str, "description": str}, ...],
  "target": [float, ...],            # probability per option (soft or one-hot), sums to 1
  "label": int,                      # argmax of target
  "split": "train" | "dev" | "calib" | "test",
  "group": str,                      # leakage-control group (same source item => same group)
  "meta": {...}
}
For ``noul`` the options are always [true, false] in that order.
For ``score`` the options are the levels in order, keys "0".."L-1".
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

KINDS = ("noul", "choice", "score")
LETTERS = [chr(ord("A") + i) for i in range(26)]
MAX_OPTIONS = len(LETTERS)


def state_to_text(state: Any) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=1)


def stable_hash(*parts: str, n: int = 12) -> str:
    h = hashlib.sha256("␟".join(parts).encode("utf-8")).hexdigest()
    return h[:n]


def normalize(p: Sequence[float]) -> List[float]:
    s = float(sum(max(0.0, float(x)) for x in p))
    if s <= 0:
        return [1.0 / len(p)] * len(p)
    return [max(0.0, float(x)) / s for x in p]


def make_record(
    *,
    source: str,
    license: str,
    kind: str,
    state: Any,
    instructions: str,
    options: List[Dict[str, str]],
    target: Optional[Sequence[float]] = None,
    label: Optional[int] = None,
    lang: str = "es",
    domain: str = "general",
    split: Optional[str] = None,
    group: Optional[str] = None,
    id: Optional[str] = None,
    meta: Optional[dict] = None,
) -> Optional[dict]:
    """Build and validate a record. Returns None when the item cannot be represented."""
    if kind not in KINDS:
        return None
    n = len(options)
    if n < 2 or n > MAX_OPTIONS:
        return None
    if kind == "noul" and [o["key"] for o in options] != ["true", "false"]:
        raise ValueError("noul options must be [true, false]")
    if target is None:
        if label is None or not (0 <= int(label) < n):
            return None
        target = [0.0] * n
        target[int(label)] = 1.0
    if len(target) != n:
        return None
    target = normalize(target)
    if label is None:
        label = max(range(n), key=lambda i: target[i])
    text_state = state_to_text(state)
    instructions = (instructions or "").strip()
    if not instructions:
        return None
    rid = id or f"{source}-{stable_hash(text_state, instructions, json.dumps(options, ensure_ascii=False))}"
    return {
        "id": rid,
        "source": source,
        "license": license,
        "lang": lang or "und",
        "domain": domain or "general",
        "kind": kind,
        "state": text_state,
        "instructions": instructions,
        "options": [{"key": str(o["key"]), "description": str(o.get("description") or "")} for o in options],
        "target": [round(float(x), 6) for x in target],
        "label": int(label),
        "split": split,
        "group": group or rid,
        "meta": meta or {},
    }


# ----------------------------------------------------------------------------------------------
# Jev-compatible request <-> records
# ----------------------------------------------------------------------------------------------

def options_from_question(q: dict) -> List[Dict[str, str]]:
    """Map a System One question to the canonical option list."""
    kind = q.get("type")
    crit = q.get("criteria")
    if kind == "noul":
        crit = crit or {}
        return [
            {"key": "true", "description": str(crit.get("true", "Sí / yes"))},
            {"key": "false", "description": str(crit.get("false", "No"))},
        ]
    if kind == "choice":
        if isinstance(crit, dict):
            return [{"key": str(k), "description": str(v or "")} for k, v in crit.items()]
        if isinstance(crit, list):
            return [{"key": str(k), "description": ""} for k in crit]
        raise ValueError("choice questions need criteria {option: description}")
    if kind == "score":
        if isinstance(crit, list) and len(crit) >= 2:
            return [{"key": str(i), "description": str(d)} for i, d in enumerate(crit)]
        if isinstance(crit, dict) and len(crit) >= 2:  # {"0": "...", "1": "..."}
            items = sorted(crit.items(), key=lambda kv: float(kv[0]))
            return [{"key": str(i), "description": str(v)} for i, (_, v) in enumerate(items)]
        raise ValueError("score questions need 2-26 ordered level descriptions (lowest first)")
    raise ValueError(f"unknown question type: {kind!r}")


def records_from_request(state: Any, questions: Dict[str, dict]) -> List[dict]:
    out = []
    for name, q in questions.items():
        opts = options_from_question(q)
        if len(opts) > MAX_OPTIONS:
            raise ValueError(f"question {name!r} has {len(opts)} options; the maximum is {MAX_OPTIONS}")
        rec = make_record(
            source="request", license="n/a", kind=q["type"], state=state,
            instructions=q.get("instructions") or name, options=opts, label=0,
            id=name,
        )
        if rec is None:
            raise ValueError(f"invalid question {name!r}")
        out.append(rec)
    return out


def answer_from_probs(record: dict, probs: Sequence[float]) -> dict:
    kind = record["kind"]
    keys = [o["key"] for o in record["options"]]
    probs = [float(p) for p in probs]
    best = max(range(len(probs)), key=lambda i: probs[i])
    if kind == "noul":
        return {"type": "noul", "noul": round(probs[0], 6)}
    if kind == "choice":
        return {
            "type": "choice",
            "choice": keys[best],
            "confidence": round(probs[best], 6),
            "probabilities": {k: round(p, 6) for k, p in zip(keys, probs)},
        }
    expected = sum(i * p for i, p in enumerate(probs))
    return {
        "type": "score",
        "score": round(expected, 4),
        "level": best,
        "confidence": round(probs[best], 6),
        "probabilities": {k: round(p, 6) for k, p in zip(keys, probs)},
        "legend": [o["description"] for o in record["options"]],
    }
