"""
COMP1945 — Baseline agent: TF-IDF + Logistic Regression on combined_dataset.csv.
Outputs: models/baseline_model.pkl, models/tfidf_vectorizer.pkl, models/baseline_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "combined_dataset.csv"
MODEL_DIR = ROOT / "models"


def train(csv_path: Path) -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("combined_dataset.csv must have columns: text, label")
    df = df.dropna(subset=["text", "label"])
    X = df["text"].astype(str)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_tr = vectorizer.fit_transform(X_train)
    X_te = vectorizer.transform(X_test)

    clf = LogisticRegression(
        C=1.0, max_iter=1000, solver="lbfgs", n_jobs=-1, random_state=42
    )
    clf.fit(X_tr, y_train)
    pred = clf.predict(X_te)

    acc = float(accuracy_score(y_test, pred))
    prec_macro = float(precision_score(y_test, pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, pred, average="macro", zero_division=0))
    p_per = precision_score(y_test, pred, average=None, labels=[0, 1], zero_division=0)
    r_per = recall_score(y_test, pred, average=None, labels=[0, 1], zero_division=0)
    f1_per = f1_score(y_test, pred, average=None, labels=[0, 1], zero_division=0)

    report = classification_report(
        y_test, pred, labels=[0, 1], target_names=["fake", "real"], zero_division=0
    )
    print(report)

    metrics: Dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "per_class": {
            "fake": {
                "precision": float(p_per[0]),
                "recall": float(r_per[0]),
                "f1": float(f1_per[0]),
            },
            "real": {
                "precision": float(p_per[1]),
                "recall": float(r_per[1]),
                "f1": float(f1_per[1]),
            },
        },
        "note": "Labels: 0=fake, 1=real. Stratified 80/20 split, random_state=42.",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_DIR / "baseline_model.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")
    with open(MODEL_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved model + vectorizer to {MODEL_DIR}")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help="Path to combined_dataset.csv",
    )
    args = p.parse_args()
    if not args.data.exists():
        print(f"Missing {args.data}. Run: python data_pipeline.py", file=sys.stderr)
        sys.exit(1)
    train(args.data)


if __name__ == "__main__":
    main()
