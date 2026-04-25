"""Prepare LIAR and Kaggle fake-news datasets for COMP1945.

The pipeline keeps the modeling table intentionally simple:
`text`, `label`, `source`, and optional metadata columns. LIAR's six
truthfulness labels are mapped into the binary labels used in the
progress report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data"

LIAR_COLUMNS = [
    "id",
    "label_raw",
    "text",
    "subject",
    "speaker",
    "speaker_job",
    "state",
    "party",
    "barely_true_count",
    "false_count",
    "half_true_count",
    "mostly_true_count",
    "pants_on_fire_count",
    "context",
]

LIAR_LABEL_MAP = {
    "pants-fire": "FAKE",
    "false": "FAKE",
    "barely-true": "FAKE",
    "half-true": "REAL",
    "mostly-true": "REAL",
    "true": "REAL",
}


def normalize_text(series: pd.Series) -> pd.Series:
    """Normalize whitespace without changing the words themselves."""
    return (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _read_csv_or_tsv(path: Path) -> pd.DataFrame:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    return pd.read_csv(path, sep=delimiter, header=None if delimiter == "\t" else "infer")


def find_liar_files(raw_dir: Path) -> list[Path]:
    candidates = [
        *raw_dir.glob("*liar*.tsv"),
        *raw_dir.glob("*LIAR*.tsv"),
        *raw_dir.glob("train.tsv"),
        *raw_dir.glob("valid.tsv"),
        *raw_dir.glob("test.tsv"),
    ]
    return sorted(set(candidates))


def load_liar(raw_dir: Path) -> pd.DataFrame:
    files = find_liar_files(raw_dir)
    if not files:
        return pd.DataFrame(columns=["text", "label", "label_raw", "source", "dataset_split"])

    frames = []
    for file_path in files:
        frame = _read_csv_or_tsv(file_path)
        frame = frame.iloc[:, : len(LIAR_COLUMNS)]
        frame.columns = LIAR_COLUMNS[: frame.shape[1]]
        frame["dataset_split"] = file_path.stem.lower().replace("liar_", "")
        frames.append(frame)

    liar = pd.concat(frames, ignore_index=True)
    liar["label_raw"] = liar["label_raw"].astype("string").str.lower().str.strip()
    liar["label"] = liar["label_raw"].map(LIAR_LABEL_MAP)
    liar["text"] = normalize_text(liar["text"])
    liar["source"] = "LIAR"

    return (
        liar.loc[liar["label"].notna() & liar["text"].notna() & liar["text"].ne("")]
        .drop_duplicates(subset=["text", "label"])
        .reset_index(drop=True)
    )


def load_kaggle(raw_dir: Path) -> pd.DataFrame:
    true_files = sorted([*raw_dir.glob("True.csv"), *raw_dir.glob("*True*.csv"), *raw_dir.glob("*true*.csv")])
    fake_files = sorted([*raw_dir.glob("Fake.csv"), *raw_dir.glob("*Fake*.csv"), *raw_dir.glob("*fake*.csv")])

    frames = []
    if true_files:
        real = pd.concat((pd.read_csv(path) for path in set(true_files)), ignore_index=True)
        real["label"] = "REAL"
        frames.append(real)

    if fake_files:
        fake = pd.concat((pd.read_csv(path) for path in set(fake_files)), ignore_index=True)
        fake["label"] = "FAKE"
        frames.append(fake)

    if not frames:
        return pd.DataFrame(columns=["text", "label", "title", "subject", "date", "source"])

    kaggle = pd.concat(frames, ignore_index=True)
    kaggle.columns = kaggle.columns.astype(str).str.strip().str.lower()

    title = kaggle["title"] if "title" in kaggle else pd.Series("", index=kaggle.index, dtype="string")
    article_text = kaggle["text"] if "text" in kaggle else pd.Series("", index=kaggle.index, dtype="string")
    kaggle["text"] = normalize_text(title.fillna("") + ". " + article_text.fillna(""))
    kaggle["source"] = "Kaggle Fake News"

    keep_columns = [column for column in ["text", "label", "title", "subject", "date", "source"] if column in kaggle]
    return (
        kaggle.loc[kaggle["text"].notna() & kaggle["text"].ne(""), keep_columns]
        .drop_duplicates(subset=["text", "label"])
        .reset_index(drop=True)
    )


def build_summary(combined: pd.DataFrame) -> dict[str, Any]:
    class_balance = combined["label"].value_counts(dropna=False).sort_index().to_dict()
    source_balance = (
        combined.groupby(["source", "label"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .to_dict(orient="records")
    )
    text_lengths = combined["text"].str.split().str.len()

    return {
        "total_rows": int(len(combined)),
        "class_balance": {str(key): int(value) for key, value in class_balance.items()},
        "source_balance": source_balance,
        "text_length_words": {
            "mean": round(float(text_lengths.mean()), 2) if not text_lengths.empty else 0.0,
            "median": round(float(text_lengths.median()), 2) if not text_lengths.empty else 0.0,
            "min": int(text_lengths.min()) if not text_lengths.empty else 0,
            "max": int(text_lengths.max()) if not text_lengths.empty else 0,
        },
    }


def prepare_datasets(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    liar_dir: Path | None = None,
    kaggle_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    liar_source_dir = liar_dir or raw_dir
    kaggle_source_dir = kaggle_dir or raw_dir

    liar = load_liar(liar_source_dir)
    kaggle = load_kaggle(kaggle_source_dir)
    frames = [frame for frame in [liar, kaggle] if not frame.empty]

    if not frames:
        raise FileNotFoundError(
            "No raw dataset files found. Put LIAR TSV files and/or Kaggle True.csv/Fake.csv in "
            f"{raw_dir}, or pass --liar-dir and --kaggle-dir."
        )

    if not liar.empty:
        liar.to_csv(output_dir / "cleaned_liar.csv", index=False)
    if not kaggle.empty:
        kaggle.to_csv(output_dir / "cleaned_kaggle.csv", index=False)

    combined = (
        pd.concat(frames, ignore_index=True, sort=False)
        .loc[:, lambda df: [column for column in ["text", "label", "source", "label_raw", "dataset_split", "title", "subject", "date"] if column in df]]
        .drop_duplicates(subset=["text", "label"])
        .reset_index(drop=True)
    )
    combined.to_csv(output_dir / "combined_dataset.csv", index=False)

    summary = build_summary(combined)
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and merge LIAR + Kaggle fake-news datasets.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Directory containing raw dataset files.")
    parser.add_argument("--liar-dir", type=Path, default=None, help="Directory containing LIAR train/valid/test TSV files.")
    parser.add_argument("--kaggle-dir", type=Path, default=None, help="Directory containing Kaggle True.csv and Fake.csv.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for cleaned outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_datasets(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        liar_dir=args.liar_dir,
        kaggle_dir=args.kaggle_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
