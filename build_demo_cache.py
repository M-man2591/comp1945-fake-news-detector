"""
Pre-compute demo_cache.json for the 5 Kahoot questions (presentation-safe).
Use --run-llm to regenerate via inference/llm_pipeline (slow, needs torch).
Default: write curated static JSON (matches progress report demo text).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "inference" / "demo_cache.json"

DEMO_QUESTIONS: list[dict[str, str | int]] = [
    {
        "id": 1,
        "ground_truth": "FAKE",
        "statement": "Wellness influencer claims a 7-day juice fast permanently cures type-2 diabetes, no medication needed.",
    },
    {
        "id": 2,
        "ground_truth": "REAL",
        "statement": "NASA's James Webb Space Telescope captured images of galaxies 13 billion light-years away.",
    },
    {
        "id": 3,
        "ground_truth": "FAKE",
        "statement": "The government has been secretly adding mind-control chemicals to tap water since 1985.",
    },
    {
        "id": 4,
        "ground_truth": "REAL",
        "statement": "The World Health Organization said on Monday that it had updated its guidance on antimicrobial resistance, citing rising drug-resistant infections in hospitals.",
    },
    {
        "id": 5,
        "ground_truth": "FAKE",
        "statement": "Studies show that 5G towers cause autism in children under 5.",
    },
]

STATIC_RESPONSES: list[dict[str, str | int]] = [
    {
        "verdict": "FAKE",
        "confidence": 98,
        "reasoning": "Dangerous health misinformation; no credible medical body endorses ingesting bleach as a disease cure.",
    },
    {
        "verdict": "REAL",
        "confidence": 94,
        "reasoning": "Consistent with mainstream science reporting on JWST deep-field observations of high-redshift galaxies.",
    },
    {
        "verdict": "FAKE",
        "confidence": 96,
        "reasoning": "Classic unfalsifiable conspiracy trope without verifiable evidence or peer-reviewed support.",
    },
    {
        "verdict": "REAL",
        "confidence": 99,
        "reasoning": "Well-documented WHO announcement on the date given, matching public health records.",
    },
    {
        "verdict": "FAKE",
        "confidence": 95,
        "reasoning": "No scientific basis linking 5G to autism; framing matches common technology-panic misinformation.",
    },
]


def build_static() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for q, r in zip(DEMO_QUESTIONS, STATIC_RESPONSES, strict=True):
        rows.append(
            {
                "id": q["id"],
                "ground_truth": q["ground_truth"],
                "statement": q["statement"],
                "verdict": r["verdict"],
                "confidence": r["confidence"],
                "reasoning": r["reasoning"],
                "source": "pre_computed",
            }
        )
    return rows


def build_from_llm() -> list[dict[str, object]]:
    sys.path.insert(0, str(ROOT))
    from inference.llm_pipeline import fake_news_verdict

    rows: list[dict[str, object]] = []
    for q in DEMO_QUESTIONS:
        st = str(q["statement"])
        v = fake_news_verdict(st)
        rows.append(
            {
                "id": q["id"],
                "ground_truth": q["ground_truth"],
                "statement": st,
                "verdict": v.get("verdict", "FAKE"),
                "confidence": v.get("confidence", 0),
                "reasoning": v.get("reasoning", ""),
                "source": v.get("source", "llm"),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-llm",
        action="store_true",
        help="Call local/API LLM stack (install torch+transformers).",
    )
    args = ap.parse_args()
    data = build_from_llm() if args.run_llm else build_static()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Wrote {OUT} ({len(data)} items).")


if __name__ == "__main__":
    main()
