"""
FastAPI server: /health, /predict (LLM pipeline), /demo/{id} (cached Kahoot rows).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

app = FastAPI(title="COMP1945 Fake News Detector", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_CACHE_PATH = ROOT / "inference" / "demo_cache.json"
_DEMO_CACHE: list[dict] | None = None


def _load_demo_cache() -> list[dict]:
    global _DEMO_CACHE
    if _DEMO_CACHE is None:
        if not _CACHE_PATH.exists():
            raise RuntimeError(f"Missing {_CACHE_PATH}; run: python build_demo_cache.py")
        with open(_CACHE_PATH, encoding="utf-8") as f:
            _DEMO_CACHE = json.load(f)
    return _DEMO_CACHE


class PredictBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=50_000)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": os.environ.get("HF_INFERENCE_MODEL", "bart-large-mnli-fallback")}


@app.get("/demo/{question_id}")
def demo(question_id: int) -> dict:
    for row in _load_demo_cache():
        if int(row.get("id", -1)) == question_id:
            return row
    raise HTTPException(status_code=404, detail="Unknown question id")


@app.post("/predict")
def predict(body: PredictBody) -> dict:
    try:
        from inference.llm_pipeline import fake_news_verdict
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail="LLM stack not installed. Run: pip install -r requirements-llm.txt",
        ) from e
    return fake_news_verdict(body.text)


@app.get("/demo")
def demo_all() -> dict:
    return {"items": _load_demo_cache()}
