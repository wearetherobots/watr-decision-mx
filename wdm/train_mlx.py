"""LoRA training of a decision model with MLX (Apple silicon; also runs on the Linux CPU build of MLX).

The loss is cross-entropy over the option-letter logits at the answer position only (soft targets
supported), so every step trains the exact readout used at inference. Option order is shuffled for
choice and yes/no questions to remove position bias; score levels keep their natural order.

    python -m wdm.train_mlx --data data --out runs/wdm-4b-v0
    python -m wdm.train_mlx --data data --probe 3      # worst-case memory/speed check, saves nothing
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from typing import Dict, List

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

from .mlx_backend import last_token_logits, make_batches, pad_batch
from .prompt import approx_tokens, canonical_order, encode_prefix, letter_token_ids
from .runtime import DEFAULT_MODEL, budget_gb, check_memory, peak_gb, ram_gb, recurrent_attention, setup_memory
from .schema import MAX_OPTIONS


def read_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def option_order(r: dict, rng: random.Random, shuffle: bool) -> List[int]:
    order = canonical_order(r)
    if shuffle and r["kind"] != "score":
        rng.shuffle(order)
    return order


def save_adapter(model, out_dir: str, args, step: int, tag: str = "") -> str:
    path = os.path.join(out_dir, tag) if tag else out_dir
    os.makedirs(path, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(os.path.join(path, "adapters.safetensors"), weights)
    cfg = {
        "fine_tune_type": "lora",
        "num_layers": args.num_layers,
        "lora_parameters": {"rank": args.rank, "scale": args.scale, "dropout": args.dropout},
        "model": args.model,
        "wdm": {"step": step, "max_len": args.max_len, "max_state_tokens": args.max_state_tokens,
                "readout": "option-letter logits at the generation position", "version": "0.1.0"},
    }
    with open(os.path.join(path, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--data", default="data", help="folder with train.jsonl and dev.jsonl")
    ap.add_argument("--out", default="runs/wdm-v0")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=0, help="override epochs with a fixed number of steps")
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--batch-tokens", type=int, default=4096, help="padded tokens per step")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=20.0, help="mlx-lm LoRA scale (not alpha)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--num-layers", type=int, default=-1, help="-1 = all transformer blocks")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--max-state-tokens", type=int, default=1200)
    ap.add_argument("--source-weights", default="watr_mx=1.0,typed_decisions_es=1.0",
                    help="oversampling factors per source, e.g. 'watr_mx=1.5,massive_es=0.5'")
    ap.add_argument("--no-shuffle-options", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--dev-rows", type=int, default=400)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--probe", type=int, default=0,
                    help="run N steps on the LONGEST batches, report peak memory and speed, save nothing")
    ap.add_argument("--cache-gb", type=float, default=8.0, help="MLX buffer-cache cap")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the newest checkpoint in <out>/checkpoints (weights and step; optimizer moments restart)")
    ap.add_argument("--allow-recurrent", action="store_true", help="train Qwen3.5-style models anyway (not recommended)")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    if not args.probe:
        os.makedirs(args.out, exist_ok=True)
    setup_memory(args.cache_gb)

    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    print(f"[load] {args.model}")
    model, tokenizer = load(args.model)
    if recurrent_attention(model) and not args.allow_recurrent:
        raise SystemExit(
            f"[train] {args.model} uses linear-attention layers. In training mode mlx-lm runs them as a per-token loop "
            "that keeps one state tensor per token and layer for backprop, which does not fit in memory on real data. "
            f"Train {DEFAULT_MODEL} instead (the default), or train this model with PyTorch on a GPU.")
    print(f"[memory] RAM {ram_gb():.0f} GB | budget {budget_gb():.1f} GB | cache cap {args.cache_gb:.0f} GB", flush=True)
    letters = mx.array(letter_token_ids(tokenizer), dtype=mx.int32)
    pad = getattr(tokenizer, "pad_token_id", None)
    pad_id = int(pad if pad is not None else (getattr(tokenizer, "eos_token_id", 0) or 0))

    model.freeze()
    linear_to_lora_layers(model, args.num_layers, {"rank": args.rank, "scale": args.scale, "dropout": args.dropout})
    if args.grad_checkpoint:
        from mlx_lm.tuner.trainer import grad_checkpoint
        grad_checkpoint(model.layers[0])
    n_train_p = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    n_all_p = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"[lora] trainable {n_train_p / 1e6:.1f}M of {n_all_p / 1e6:.0f}M parameters ({100 * n_train_p / n_all_p:.2f}%)")

    train = read_jsonl(os.path.join(args.data, "train.jsonl"))
    dev_path = os.path.join(args.data, "dev.jsonl")
    dev = read_jsonl(dev_path)[: args.dev_rows] if os.path.exists(dev_path) else []
    weights: Dict[str, float] = {}
    for part in filter(None, args.source_weights.split(",")):
        k, v = part.split("=")
        weights[k.strip()] = float(v)
    mixed = []
    for r in train:
        w = weights.get(r["source"], 1.0)
        reps = int(w) + (1 if rng.random() < (w - int(w)) else 0)
        mixed.extend([r] * reps)
    train = [r for r in mixed if 2 <= len(r["options"]) <= MAX_OPTIONS]
    rng.shuffle(train)
    if args.max_train_rows:
        train = train[: args.max_train_rows]
    lengths = [min(args.max_len, approx_tokens(r)) for r in train]

    # batches per epoch (length-bucketed within shuffled chunks, then batch order shuffled)
    def epoch_batches() -> List[List[int]]:
        idx = list(range(len(train)))
        rng.shuffle(idx)
        out = []
        for c in range(0, len(idx), 512):
            chunk = idx[c: c + 512]
            for b in make_batches([lengths[i] for i in chunk], args.batch_tokens, args.max_batch):
                out.append([chunk[i] for i in b])
        rng.shuffle(out)
        return out

    first = epoch_batches()
    steps_per_epoch = len(first)
    total = args.steps or max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    if args.probe:
        allb = make_batches(lengths, args.batch_tokens, args.max_batch, longest_first=True)
        widest = sorted(allb, key=lambda b: (-len(b), -max(lengths[i] for i in b)))[: args.probe]
        first = allb[: args.probe] + [b for b in widest if b not in allb[: args.probe]]
        total = len(first)
        args.eval_every = args.save_every = 0
        dev = []
    print(f"[data] train rows {len(train)} | ~{sum(lengths) / 1e6:.1f}M tokens/epoch | {steps_per_epoch} steps/epoch | total steps {total}")

    start_step = 0
    if args.resume and not args.probe:
        final_cfg = os.path.join(args.out, "adapter_config.json")
        if os.path.exists(final_cfg) and os.path.exists(os.path.join(args.out, "adapters.safetensors")):
            done = json.load(open(final_cfg, encoding="utf-8")).get("wdm", {}).get("step", 0)
            if done >= total:
                print(f"[resume] {args.out} already holds a finished adapter (step {done}); nothing to train", flush=True)
                return
        cks = sorted(glob.glob(os.path.join(args.out, "checkpoints", "step_*", "adapters.safetensors")))
        if cks:
            start_step = int(os.path.basename(os.path.dirname(cks[-1])).split("_")[1])
            if start_step < total:
                model.load_weights(cks[-1], strict=False)
                print(f"[resume] loaded {cks[-1]} | continuing at step {start_step}/{total}", flush=True)
            else:
                start_step = 0
    warm = optim.linear_schedule(1e-8, args.lr, max(1, args.warmup))
    decay = optim.cosine_decay(args.lr, max(1, total - args.warmup), end=args.lr * args.min_lr_ratio)
    sched = optim.join_schedules([warm, decay], [max(1, args.warmup)])
    opt_sched = (lambda s: sched(s + start_step)) if start_step else sched  # optimizer counts from 0
    opt = optim.AdamW(learning_rate=opt_sched, weight_decay=args.weight_decay)

    def loss_fn(mdl, inputs, last, targets, mask):
        sel = mx.take(last_token_logits(mdl, inputs, last), letters, axis=1).astype(mx.float32)
        sel = mx.where(mask, sel, mx.array(-1e9, dtype=mx.float32))
        logp = sel - mx.logsumexp(sel, axis=-1, keepdims=True)
        return -(targets * logp).sum(axis=-1).mean()

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def build(batch_idx: List[int], shuffle: bool):
        seqs, tg, mk = [], np.zeros((len(batch_idx), MAX_OPTIONS), np.float32), np.zeros((len(batch_idx), MAX_OPTIONS), bool)
        for b, i in enumerate(batch_idx):
            r = train[i]
            order = option_order(r, rng, shuffle)
            seqs.append(encode_prefix(tokenizer, r, order, args.max_state_tokens, args.max_len))
            for j, oi in enumerate(order):
                tg[b, j] = r["target"][oi]
                mk[b, j] = True
        inputs, last = pad_batch(seqs, pad_id)
        return inputs, last, mx.array(tg), mx.array(mk), sum(len(s) for s in seqs)

    def evaluate_dev() -> Dict[str, float]:
        if not dev:
            return {}
        tot_loss, correct, n = 0.0, 0, 0
        for c in range(0, len(dev), 8):
            recs = dev[c: c + 8]
            seqs = [encode_prefix(tokenizer, r, canonical_order(r), args.max_state_tokens, args.max_len) for r in recs]
            inputs, last = pad_batch(seqs, pad_id)
            sel = np.array(mx.take(last_token_logits(model, inputs, last), letters, axis=1).astype(mx.float32))
            for b, r in enumerate(recs):
                z = sel[b, : len(r["options"])]
                lp = z - (np.log(np.exp(z - z.max()).sum()) + z.max())
                tot_loss += float(-(np.array(r["target"]) * lp).sum())
                correct += int(int(np.argmax(z)) == r["label"])
                n += 1
        return {"dev_loss": tot_loss / n, "dev_acc": correct / n}

    log_path = os.devnull if args.probe else os.path.join(args.out, "train_log.jsonl")
    logf = open(log_path, "a", encoding="utf-8")
    d0 = evaluate_dev()
    if d0:
        print(f"[eval] step {start_step} | dev_loss {d0['dev_loss']:.4f} | dev_acc {d0['dev_acc']:.3f}")
        logf.write(json.dumps({"step": start_step, **d0}) + "\n")

    step, ep, batches = start_step, 0, first
    if start_step:
        batches = first[start_step % max(1, steps_per_epoch):]  # approximate position within the epoch
    t_start, t_win, tok_win, loss_win = time.perf_counter(), time.perf_counter(), 0, []
    shuffle = not args.no_shuffle_options
    model.train()
    while step < total:
        for bidx in batches:
            if step >= total:
                break
            inputs, last, tg, mk, ntok = build(bidx, shuffle)
            loss, grads = loss_and_grad(model, inputs, last, tg, mk)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            step += 1
            tok_win += ntok
            loss_win.append(float(loss))
            if step - start_step <= 3 or step % args.log_every == 0:
                try:
                    check_memory(f"training step {step} ({inputs.shape[0]} x {inputs.shape[1]} tokens)")
                except SystemExit:
                    if not args.probe and step - start_step > 3:
                        save_adapter(model, args.out, args, step, tag=f"checkpoints/step_{step:06d}")
                        print(f"[memory] checkpoint saved at step {step}; rerun with --resume and a smaller --batch-tokens", flush=True)
                    raise
            if args.probe:
                print(f"[probe] step {step}/{total} | batch {inputs.shape[0]} x {inputs.shape[1]} tokens | loss {float(loss):.4f} | "
                      f"peak {peak_gb():.1f} GB | {time.perf_counter() - t_start:.0f}s elapsed", flush=True)
                continue
            if step % args.log_every == 0 or step == total:
                dt = time.perf_counter() - t_win
                tps = tok_win / max(dt, 1e-9)
                elapsed = time.perf_counter() - t_start
                eta = elapsed / max(1, step - start_step) * (total - step)
                lr = float(sched(step))
                msg = {"step": step, "loss": float(np.mean(loss_win)), "lr": lr, "tok_s": round(tps), "eta_min": round(eta / 60, 1), "peak_gb": round(peak_gb(), 1)}
                print(f"[train] step {step}/{total} | loss {msg['loss']:.4f} | lr {lr:.2e} | {tps:,.0f} tok/s | peak {peak_gb():.1f} GB | ETA {eta / 60:.1f} min", flush=True)
                logf.write(json.dumps(msg) + "\n")
                logf.flush()
                t_win, tok_win, loss_win = time.perf_counter(), 0, []
            if args.eval_every and step % args.eval_every == 0 and step < total:
                model.eval()
                d = evaluate_dev()
                model.train()
                if d:
                    print(f"[eval] step {step} | dev_loss {d['dev_loss']:.4f} | dev_acc {d['dev_acc']:.3f}", flush=True)
                    logf.write(json.dumps({"step": step, **d}) + "\n")
                    logf.flush()
            if args.save_every and step % args.save_every == 0 and step < total:
                save_adapter(model, args.out, args, step, tag=f"checkpoints/step_{step:06d}")
        ep += 1
        batches = epoch_batches()

    if args.probe:
        secs = time.perf_counter() - t_start
        tps = tok_win / max(secs, 1e-9)
        epoch_tok = sum(lengths)
        print(f"[probe] OK: worst-case peak {peak_gb():.1f} GB of {budget_gb():.1f} GB budget | {tps:,.0f} tok/s on the worst batches | "
              f"{epoch_tok / 1e6:.1f}M tokens/epoch -> at most ~{epoch_tok / max(tps, 1e-9) / 60:.0f} min/epoch (includes first-step warm-up)", flush=True)
        return

    model.eval()
    d = evaluate_dev()
    path = save_adapter(model, args.out, args, step)
    if d:
        print(f"[eval] final | dev_loss {d['dev_loss']:.4f} | dev_acc {d['dev_acc']:.3f}")
        logf.write(json.dumps({"step": step, "final": True, **d}) + "\n")
    logf.close()
    print(f"[done] adapter saved to {path} | {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
