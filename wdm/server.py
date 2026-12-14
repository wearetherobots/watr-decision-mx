"""Jev-compatible (System One) HTTP server for WATR Decision MX.

    python -m wdm.server --adapter runs/wdm-4b-v0 --port 8017

POST /v1/systemone   (alias: /v1/decisions)
{
  "model": "watr-decision-mx",
  "state": "texto o JSON",
  "questions": {
    "urgente": {"type": "noul", "instructions": "¿Es urgente?"},
    "area": {"type": "choice", "instructions": "¿Qué área atiende?", "criteria": {"facturacion": "...", "soporte": "..."}},
    "prioridad": {"type": "score", "instructions": "¿Qué prioridad?", "criteria": ["Baja", "Media", "Alta"]}
  }
}
-> {"model": ..., "answers": {name: answer}, "usage": {"input_tokens": n, "output_tokens": 0}, "calibrated": bool}
"""
from __future__ import annotations

import argparse
import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from .runtime import DEFAULT_MODEL
from .schema import MAX_OPTIONS, answer_from_probs, records_from_request


class Question(BaseModel):
    type: str
    instructions: Optional[str] = None
    criteria: Optional[Union[Dict[str, Any], List[Any]]] = None


class DecisionRequest(BaseModel):
    model: Optional[str] = None
    state: Any = None
    questions: Dict[str, Question]
    images: Optional[List[Any]] = None


def create_app(dm, executor: ThreadPoolExecutor, name: str, api_key: Optional[str] = None) -> FastAPI:
    """MLX streams are thread-local, so the model is loaded and always run on ONE dedicated thread
    (``executor``); endpoints are async and await that thread, keeping the event loop responsive."""
    app = FastAPI(title="WATR Decision MX", version="0.1.0")

    def check(auth: Optional[str]):
        if api_key and auth != f"Bearer {api_key}":
            raise HTTPException(status_code=401, detail="invalid API key")

    @app.get("/health")
    async def health():
        return {"ok": True, "model": name, "base": dm.model_path, "adapter": dm.adapter_path, "temperature": dm.temps}

    async def decide(req: DecisionRequest, authorization: Optional[str]):
        check(authorization)
        if req.images:
            raise HTTPException(status_code=400, detail="images are not supported in v0 (text/JSON states only)")
        if not req.questions:
            raise HTTPException(status_code=400, detail="at least one question is required")
        try:
            recs = records_from_request(req.state, {k: q.model_dump() for k, q in req.questions.items()})
        except (ValueError, KeyError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        t0 = time.perf_counter()
        probs, ntok = await asyncio.get_running_loop().run_in_executor(executor, dm.predict_proba, recs)
        answers = {r["id"]: answer_from_probs(r, p) for r, p in zip(recs, probs)}
        return {"model": name, "answers": answers,
                "usage": {"input_tokens": int(sum(ntok)), "output_tokens": 0},
                "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
                "calibrated": any(abs(t - 1.0) > 1e-6 for t in dm.temps.values())}

    @app.post("/v1/systemone")
    async def systemone(req: DecisionRequest, authorization: Optional[str] = Header(default=None)):
        return await decide(req, authorization)

    @app.post("/v1/decisions")
    async def decisions(req: DecisionRequest, authorization: Optional[str] = Header(default=None)):
        return await decide(req, authorization)

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--calibration", default=None, help="default: <adapter>/calibration.json if present")
    ap.add_argument("--name", default="watr-decision-mx")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--api-key", default=os.environ.get("WDM_API_KEY"))
    a = ap.parse_args(argv)
    import uvicorn

    from .mlx_backend import DecisionModel
    calib = a.calibration or (os.path.join(a.adapter, "calibration.json") if a.adapter else None)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
    dm = executor.submit(DecisionModel, a.model, a.adapter, calib).result()
    uvicorn.run(create_app(dm, executor, a.name, a.api_key), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
