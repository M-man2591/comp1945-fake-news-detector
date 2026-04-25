"""
LLM-style fake news verdict: try instruction model, then zero-shot BART-MNLI fallback.
Set HF_TOKEN for Inference API (optional). Otherwise local/small pipeline.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

# Lazy imports inside functions to avoid import cost for baseline-only workflows

_VERDICT_RE = re.compile(r'"verdict"\s*:\s*"(REAL|FAKE)"', re.I)
_CONF_RE = re.compile(r'"confidence"\s*:\s*(\d{1,3})')


def _parse_json_block(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        # extract first {...}
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        pass
    vm = _VERDICT_RE.search(text)
    cm = _CONF_RE.search(text)
    if vm:
        verdict = vm.group(1).upper()
        conf = int(cm.group(1)) if cm else 70
        return {
            "verdict": verdict,
            "confidence": min(100, max(0, conf)),
            "reasoning": text[:400],
        }
    return None


def _zero_shot_classify(text: str) -> Dict[str, Any]:
    from transformers import pipeline

    clf = _get_zero_shot_pipe()
    candidate_labels: List[str] = [
        "credible factual news or widely verified report",
        "misinformation, conspiracy, or fabricated health claim",
    ]
    out = clf(text[:2000], candidate_labels, multi_label=False)
    # type: ignore for transformers
    top_lab = out["labels"][0]
    scores = out["scores"][0]
    is_fake = "misinformation" in top_lab
    max_other = out["scores"][1] if len(out["scores"]) > 1 else 0.0
    conf = int(round(abs(scores - max_other) * 100)) if not is_fake else int(
        round(scores * 100)
    )
    return {
        "verdict": "FAKE" if is_fake else "REAL",
        "confidence": min(100, max(50, conf)),
        "reasoning": f"Zero-shot: highest label '{top_lab[:60]}...' (transformers).",
    }


@lru_cache(maxsize=1)
def _get_zero_shot_pipe() -> Any:
    from transformers import pipeline

    return pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1,  # CPU; set cuda if available in your env
    )


def _hf_inference_gemma(text: str) -> Optional[Dict[str, Any]]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    try:
        from huggingface_hub import InferenceClient

        # Model id may need updating per Hub availability; user can set HF_INFERENCE_MODEL
        model_id = os.environ.get("HF_INFERENCE_MODEL", "google/gemma-2-2b-it")
        client = InferenceClient(model=model_id, token=token)
        prompt = (
            "You are a fact-checking assistant. Respond ONLY with a JSON object, no other text.\n"
            f"Statement: {text[:1500]}\n\n"
            "JSON format:\n"
            '{"verdict": "REAL" or "FAKE", "confidence": <0-100 integer>, "reasoning": "<short>"}'
        )
        out = client.text_generation(
            prompt, max_new_tokens=200, temperature=0.1, return_full_text=False
        )
        if isinstance(out, str):
            parsed = _parse_json_block(out)
            if parsed:
                return parsed
    except Exception:
        return None
    return None


def fake_news_verdict(article: str) -> Dict[str, Any]:
    """
    Return dict: verdict (REAL/FAKE), confidence 0-100, reasoning (str).
    """
    article = (article or "").strip()
    if not article:
        return {
            "verdict": "FAKE",
            "confidence": 0,
            "reasoning": "Empty input.",
        }
    g = _hf_inference_gemma(article)
    if g:
        g["verdict"] = g.get("verdict", "FAKE").upper()
        if g["verdict"] not in ("REAL", "FAKE"):
            g["verdict"] = "FAKE"
        g.setdefault("reasoning", "")
        g.setdefault("confidence", 70)
        g["source"] = "huggingface_inference"
        return g
    z = _zero_shot_classify(article)
    z["source"] = "bart_mnli_zero_shot"
    return z
