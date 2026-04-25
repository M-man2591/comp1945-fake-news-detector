"""Train the TF-IDF + Logistic Regression baseline for fake-news detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "combined_dataset.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42


def load_dataset(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}. Run data_pipeline.py first after placing raw files in data/raw."
        )

    dataset = pd.read_csv(input_path)
    required = {"text", "label"}
    missing = required.difference(dataset.columns)
    if missing:
        raise ValueError(f"Dataset must contain columns {sorted(required)}. Missing: {sorted(missing)}")

    cleaned = dataset.assign(
        text=dataset["text"].astype("string").str.strip(),
        label=dataset["label"].astype("string").str.upper().str.strip(),
    )
    cleaned = cleaned.loc[cleaned["text"].notna() & cleaned["text"].ne("") & cleaned["label"].isin(["REAL", "FAKE"])]
    cleaned = cleaned.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    if cleaned["label"].nunique() < 2:
        raise ValueError("Training requires both REAL and FAKE examples.")

    min_class_size = int(cleaned["label"].value_counts().min())
    if min_class_size < 2:
        raise ValueError("Each class needs at least two rows for a stratified train/test split.")

    return cleaned


def make_pipeline(max_features: int) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    max_features=max_features,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    solver="lbfgs",
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train_and_evaluate(
    dataset: pd.DataFrame,
    output_dir: Path = DEFAULT_MODEL_DIR,
    test_size: float = 0.2,
    max_features: int = 50_000,
) -> dict[str, Any]:
    x_train, x_test, y_train, y_test = train_test_split(
        dataset["text"],
        dataset["label"],
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=dataset["label"],
    )

    pipeline = make_pipeline(max_features=max_features)
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    metrics: dict[str, Any] = {
        "model": "TF-IDF + Logistic Regression",
        "dataset_rows": int(len(dataset)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "class_balance": {str(key): int(value) for key, value in dataset["label"].value_counts().sort_index().items()},
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(f1), 4),
        "classification_report": report,
        "random_state": RANDOM_STATE,
        "test_size": test_size,
        "vectorizer": {
            "max_features": max_features,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "stop_words": "english",
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / "baseline_pipeline.pkl")
    joblib.dump(pipeline.named_steps["classifier"], output_dir / "baseline_model.pkl")
    joblib.dump(pipeline.named_steps["tfidf"], output_dir / "tfidf_vectorizer.pkl")
    (output_dir / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--input", type=Path, default=DEFAULT_DATASET, help="Path to combined_dataset.csv.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory for model artifacts.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out test split proportion.")
    parser.add_argument("--max-features", type=int, default=50_000, help="Maximum TF-IDF features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.input)
    metrics = train_and_evaluate(
        dataset=dataset,
        output_dir=args.output_dir,
        test_size=args.test_size,
        max_features=args.max_features,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
