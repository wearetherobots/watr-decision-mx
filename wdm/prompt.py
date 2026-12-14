"""Prompt rendering shared by training, calibration, evaluation and serving.

The model sees one state + one question with lettered options, and the decision is read from
the next-token logits of the option letters (A, B, C, ...) at the assistant position. Training
and inference build the *same* prefix, so there is no template mismatch.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .schema import LETTERS

SYSTEM_PROMPT = (
    "You are a decision model. Read the STATE and answer the QUESTION by choosing exactly one "
    "of the OPTIONS. Reply with the option letter only."
)
KIND_HINT = {
    "noul": "yes/no",
    "choice": "choose one option",
    "score": "ordered scale, lowest level first",
}
CHARS_PER_TOKEN = 3.6  # conservative for Spanish/English mixed text


def approx_tokens(r: dict) -> int:
    """Cheap prompt-length estimate (no tokenizer): used to size batches and data profiles."""
    chars = len(r["state"]) + len(r["instructions"]) + sum(len(o["key"]) + len(o.get("description") or "") + 6 for o in r["options"])
    return int(chars / CHARS_PER_TOKEN) + 90


def truncate_state(state: str, max_state_tokens: int) -> str:
    budget = int(max_state_tokens * CHARS_PER_TOKEN)
    if len(state) <= budget:
        return state
    head = int(budget * 0.7)
    tail = budget - head
    return state[:head] + "\n[...]\n" + state[-tail:]


def render_user(record: dict, order: Sequence[int], max_state_tokens: int = 1536) -> str:
    kind = record["kind"]
    lines = [
        "STATE:",
        truncate_state(record["state"], max_state_tokens) or "(empty)",
        "",
        f"QUESTION ({KIND_HINT[kind]}):",
        record["instructions"],
        "",
        "OPTIONS:",
    ]
    for letter, idx in zip(LETTERS, order):
        opt = record["options"][idx]
        desc = opt.get("description") or ""
        if kind == "noul":
            name = "Yes" if opt["key"] == "true" else "No"
            lines.append(f"{letter}) {name}" + (f": {desc}" if desc else ""))
        elif kind == "score":
            lines.append(f"{letter}) Level {idx}" + (f": {desc}" if desc else ""))
        else:
            lines.append(f"{letter}) {opt['key']}" + (f": {desc}" if desc else ""))
    lines += ["", "Answer with one letter."]
    return "\n".join(lines)


def build_prefix_text(tokenizer, record: dict, order: Sequence[int], max_state_tokens: int = 1536) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_user(record, order, max_state_tokens)},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def encode_prefix(tokenizer, record: dict, order: Sequence[int], max_state_tokens: int = 1536,
                  max_len: Optional[int] = None) -> List[int]:
    text = build_prefix_text(tokenizer, record, order, max_state_tokens)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if max_len is not None and len(ids) > max_len:
        # keep the end (question + options + generation prompt) and the very beginning
        keep_head = 16
        ids = ids[:keep_head] + ids[-(max_len - keep_head):]
    return ids


def letter_token_ids(tokenizer) -> List[int]:
    ids = []
    for letter in LETTERS:
        toks = tokenizer.encode(letter, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"letter {letter!r} is not a single token for this tokenizer: {toks}")
        ids.append(toks[0])
    if len(set(ids)) != len(ids):
        raise ValueError("letter tokens are not unique")
    return ids


def canonical_order(record: dict) -> List[int]:
    return list(range(len(record["options"])))
