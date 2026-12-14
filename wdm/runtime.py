"""Runtime guards shared by training, scoring and serving: default model, MLX memory limits, checks."""
from __future__ import annotations

import os

import mlx.core as mx

# Standard-attention base (Apache-2.0). Qwen3.5 is NOT trainable with MLX: its linear-attention
# layers fall back to a per-token Python loop in training mode and keep one [Hv, Dv, Dk] state per
# token and layer for backprop (>= 50 MB per token on the 4B model).
DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
GB = float(2 ** 30)


def ram_gb() -> float:
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        return float(info["memory_size"]) / GB
    except Exception:  # noqa: BLE001  (Linux CPU build)
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB
        except (ValueError, OSError):
            return 16.0


def budget_gb() -> float:
    """Peak-memory budget. Override with WDM_MAX_GB; default is 60% of physical RAM."""
    env = os.environ.get("WDM_MAX_GB")
    return float(env) if env else round(0.6 * ram_gb(), 1)


def setup_memory(cache_gb: float = 4.0) -> None:
    """Cap MLX's buffer cache. Without a cap, batches of many different shapes make the cache grow
    until the machine swaps (observed: 102 GB of Metal buffers on a 128 GB Mac)."""
    mx.set_cache_limit(int(cache_gb * GB))
    mx.reset_peak_memory()


def peak_gb() -> float:
    return mx.get_peak_memory() / GB


def check_memory(where: str) -> float:
    peak, budget = peak_gb(), budget_gb()
    if peak > budget:
        raise SystemExit(
            f"[memory] {where}: peak {peak:.1f} GB is over the {budget:.1f} GB budget. "
            "Lower --batch-tokens / --max-batch (or raise WDM_MAX_GB if the machine has room)."
        )
    return peak


def recurrent_attention(model) -> bool:
    """True for architectures whose training path is a per-token loop in mlx-lm (Qwen3.5, Qwen3-Next)."""
    lm = getattr(model, "language_model", None) or model
    args = getattr(lm, "args", None)
    mtype = str(getattr(args, "model_type", "") or "")
    return hasattr(args, "linear_num_value_heads") or mtype.startswith(("qwen3_5", "qwen3_next"))
