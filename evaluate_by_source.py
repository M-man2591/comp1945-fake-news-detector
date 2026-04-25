"""Source-stratified evaluation for the COMP1945 fake-news baseline.

Why this script exists:
    The Kaggle ISOT subset and LIAR subset behave very differently. In particular,
    the REAL articles in Kaggle ISOT contain a literal "(Reuters)" source tag in
    almost every row, while FAKE articles never do. This single token leaks the
    label and makes the combined accuracy look better than the model actually is
    on out-of-distribution short statements.

    This script reports:
        1. Held-out accuracy / precision / recall / F1 split by source.
        2. The accuracy of a trivial "(Reuters) -> REAL" rule on Kaggle alone,
           as a sanity-check baseline that any honest model should beat by
           a meaningful margin.

Inputs:
    data/combined_dataset.csv   (produced by data_pipeline.py)
    models/baseline_pipeline.pkl (produced by train_baseline.py)

Output:
    models/evaluation_by_source.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent
DATA_PATH = REPO_ROOT / "data" / "combined_dataset.csv"
MODEL_PATH = REPO_ROOT / "models" / "baseline_pipeline.pkl"
OUT_PATH = REPO_ROOT / "models" / "evaluation_by_source.json"

REUTERS_PATTERNS = ("(Reuters)", "(reuters)", "Reuters)")


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main() -> None:
    if not DATA_PATH.exists():
        raise SystemExit(f"missing dataset: {DATA_PATH}. Run data_pipeline.py first.")
    if not MODEL_PATH.exists():
        raise SystemExit(f"missing model: {MODEL_PATH}. Run train_baseline.py first.")

    print(f"Loading dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if "source" not in df.columns:
        raise SystemExit("Dataset is missing the 'source' column. Re-run data_pipeline.py.")

    label_col = "label"
    text_col = "text"
    source_col = "source"

    df = df.dropna(subset=[label_col, text_col, source_col]).reset_index(drop=True)

    strat = df[label_col].astype(str) + "|" + df[source_col].astype(str)
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=strat,
    )

    print(f"Loading model: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    test_X = test_df[text_col].astype(str)
    test_y = test_df[label_col].astype(str)
    pred = model.predict(test_X)

    results: Dict[str, Dict[str, float]] = {"overall": _metrics(test_y, pred)}

    for src in sorted(test_df[source_col].astype(str).unique()):
        mask = (test_df[source_col].astype(str) == src).to_numpy()
        if mask.sum() == 0:
            continue
        results[src] = _metrics(test_y.iloc[mask], pred[mask])

    kaggle_mask = test_df[source_col].astype(str).str.lower().str.contains("kaggle")
    if kaggle_mask.any():
        kaggle_test = test_df.loc[kaggle_mask].copy()
        text_lower = kaggle_test[text_col].astype(str)
        rule_pred = np.where(
            text_lower.apply(lambda t: any(pat in t for pat in REUTERS_PATTERNS)),
            "REAL",
            "FAKE",
        )
        rule_metrics = _metrics(kaggle_test[label_col].astype(str), rule_pred)
        rule_metrics["description"] = (
            "Trivial rule: predict REAL iff article contains '(Reuters)' source tag, "
            "else FAKE. Evaluated on the Kaggle subset of the held-out test split."
        )
        results["trivial_reuters_rule_kaggle_only"] = rule_metrics

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as fh:
        json.dump(results, fh, indent=2)

    print(f"Wrote {OUT_PATH}")
    for k, v in results.items():
        rows = v.get("rows", "?")
        acc = v.get("accuracy", float("nan"))
        f1 = v.get("f1_macro", float("nan"))
        print(f"  {k:>40s}: rows={rows!s:>6}  acc={acc:.4f}  macro-F1={f1:.4f}")


if __name__ == "__main__":
    main()
