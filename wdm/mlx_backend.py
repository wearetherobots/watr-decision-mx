"""MLX backend: single-forward-pass option readout at the answer position.

Only the hidden state of the last prompt token is projected to vocabulary logits (B x V instead of
B x T x V), and only the option-letter logits are kept. This is what makes training and inference
cheap: no tokens are generated.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from .prompt import canonical_order, encode_prefix, letter_token_ids
from .runtime import check_memory, peak_gb, setup_memory


def _lm(model):
    return getattr(model, "language_model", None) or model


def last_token_logits(model, inputs: mx.array, last_idx: mx.array) -> mx.array:
    """Vocabulary logits at the last real token of each right-padded row. Returns [B, V]."""
    lm = _lm(model)
    h = lm.model(inputs)  # [B, T, H], final norm applied
    b, _, d = h.shape
    idx = mx.broadcast_to(last_idx.reshape(b, 1, 1), (b, 1, d))
    h_last = mx.take_along_axis(h, idx, axis=1).squeeze(1)
    args = getattr(lm, "args", None)
    if getattr(args, "tie_word_embeddings", False) or not hasattr(lm, "lm_head"):
        return lm.model.embed_tokens.as_linear(h_last)
    return lm.lm_head(h_last)


def pad_batch(seqs: Sequence[Sequence[int]], pad_id: int) -> Tuple[mx.array, mx.array]:
    width = max(len(s) for s in seqs)
    arr = np.full((len(seqs), width), pad_id, dtype=np.int32)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = s
    return mx.array(arr), mx.array([len(s) - 1 for s in seqs], dtype=mx.int32)


def softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def make_batches(lengths: Sequence[int], batch_tokens: int, max_batch: int, longest_first: bool = False) -> List[List[int]]:
    """Group indices (sorted by length) into batches whose padded size stays within budget.

    ``longest_first`` puts the most expensive batches first, so a memory problem shows up in the
    first seconds instead of at the end of a long run.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=longest_first)
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = lengths[i]
        new_max = max(cur_max, L)
        if cur and (len(cur) + 1 > max_batch or new_max * (len(cur) + 1) > batch_tokens):
            batches.append(cur)
            cur, new_max = [], L
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


class DecisionModel:
    """Load a base model (+ optional LoRA adapter + calibration) and score decision records."""

    def __init__(self, model_path: str, adapter_path: Optional[str] = None, calibration_path: Optional[str] = None,
                 max_state_tokens: int = 1536, max_len: int = 2048):
        from mlx_lm import load

        setup_memory()
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.model, self.tokenizer = load(model_path, adapter_path=adapter_path)
        self.model.eval()
        self.letter_ids = letter_token_ids(self.tokenizer)
        self.letter_arr = mx.array(self.letter_ids, dtype=mx.int32)
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None:
            pad = getattr(self.tokenizer, "eos_token_id", None)
        self.pad_id = int(pad if pad is not None else 0)
        self.max_state_tokens = max_state_tokens
        self.max_len = max_len
        self.temps: Dict[str, float] = {"noul": 1.0, "choice": 1.0, "score": 1.0}
        if calibration_path and os.path.exists(calibration_path):
            with open(calibration_path, encoding="utf-8") as f:
                self.temps.update(json.load(f).get("temperature", {}))

    def encode(self, record: dict, order: Optional[Sequence[int]] = None) -> List[int]:
        return encode_prefix(self.tokenizer, record, order or canonical_order(record), self.max_state_tokens, self.max_len)

    def option_logits(self, records: List[dict], batch_tokens: int = 8192, max_batch: int = 16,
                      progress: Optional[str] = None) -> Tuple[List[np.ndarray], List[int]]:
        """Option logits per record. Batches run longest first; memory is checked after every batch.

        ``progress``: label for a progress line every ~10 s (None = silent, e.g. in the server).
        """
        encs = [self.encode(r) for r in records]
        out: List[Optional[np.ndarray]] = [None] * len(records)
        done, t0, t_last = 0, time.perf_counter(), time.perf_counter()
        for n_batch, idxs in enumerate(make_batches([len(e) for e in encs], batch_tokens, max_batch, longest_first=True)):
            inputs, last = pad_batch([encs[k] for k in idxs], self.pad_id)
            sel = mx.take(last_token_logits(self.model, inputs, last), self.letter_arr, axis=1).astype(mx.float32)
            mx.eval(sel)
            sel_np = np.array(sel)
            for b, k in enumerate(idxs):
                out[k] = sel_np[b, : len(records[k]["options"])]
            done += len(idxs)
            check_memory(f"scoring batch {n_batch + 1} ({len(idxs)} x {inputs.shape[1]} tokens)")
            if n_batch % 16 == 15:
                mx.clear_cache()
            now = time.perf_counter()
            if progress and (n_batch == 0 or now - t_last > 10 or done == len(records)):
                print(f"[score] {progress}: {done}/{len(records)} decisions | {done / max(now - t0, 1e-9):.1f}/s | peak {peak_gb():.1f} GB", flush=True)
                t_last = now
        return out, [len(e) for e in encs]  # type: ignore[return-value]

    def predict_proba(self, records: List[dict], **kw) -> Tuple[List[np.ndarray], List[int]]:
        logits, ntok = self.option_logits(records, **kw)
        probs = [softmax_np(l / float(self.temps.get(r["kind"], 1.0))) for l, r in zip(logits, records)]
        return probs, ntok


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    res = fn(*a, **kw)
    return res, time.perf_counter() - t0
