"""
COMP1945 — Data agent: clean LIAR + Kaggle-style fake news, merge to binary labels.

Sources (in order):
  LIAR: Hugging Face `ucsbnlp/liar` OR local TSV/CSV in `data/raw/`
  News: Hugging Face `AlexanderHolmes0/true-fake-news` (Kaggle-style) OR `data/raw/True.csv` + `Fake.csv`

Output: `data/cleaned_liar.csv`, `data/cleaned_kaggle.csv`, `data/combined_dataset.csv`
Columns: text (str), label (int: 0=fake, 1=real)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Set

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

FAKE_MULTICLASS: Set[str] = {"pants-fire", "false", "barely-true"}
REAL_MULTICLASS: Set[str] = {"half-true", "mostly-true", "true"}


def _normalize_liar_label(raw: str) -> int | None:
    s = str(raw).strip().lower()
    if s in FAKE_MULTICLASS:
        return 0
    if s in REAL_MULTICLASS:
        return 1
    return None


def _load_liar_from_hf() -> pd.DataFrame:
    from datasets import concatenate_datasets, load_dataset

    ds = load_dataset("ucsbnlp/liar")
    parts = []
    for split in ds:
        parts.append(ds[split].to_pandas())
    df = pd.concat(parts, ignore_index=True)

    col_map = {c.lower(): c for c in df.columns}
    stmt_key = col_map.get("statement") or col_map.get("text")
    lab_key = col_map.get("label")
    if stmt_key is None or lab_key is None:
        raise ValueError(f"Unexpected LIAR columns: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "text": df[stmt_key].astype(str),
            "multiclass": df[lab_key].astype(str).str.strip().str.lower(),
        }
    )
    out["label"] = out["multiclass"].map(_normalize_liar_label)
    out = out.dropna(subset=["label", "text"])
    out["label"] = out["label"].astype(int)
    out = out.drop(columns=["multiclass"])
    return out[["text", "label"]]


def _load_liar_from_local() -> pd.DataFrame:
    candidates = [
        RAW_DIR / "train.tsv",
        RAW_DIR / "valid.tsv",
        RAW_DIR / "test.tsv",
        RAW_DIR / "liar_dataset.csv",
    ]
    frames: list[pd.DataFrame] = []
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".tsv":
            df = pd.read_csv(p, sep="\t", header=None, dtype=str)
            if df.shape[1] < 2:
                continue
            df = df.rename(columns={0: "id", 1: "label", 2: "statement"})
            text_col, lab_col = "statement", "label"
        else:
            df = pd.read_csv(p, dtype=str)
            cols = {c.lower(): c for c in df.columns}
            text_col = cols.get("statement") or cols.get("text")
            lab_col = cols.get("label")
            if text_col is None or lab_col is None:
                continue
        tmp = pd.DataFrame(
            {
                "text": df[text_col].astype(str),
                "multiclass": df[lab_col].astype(str).str.strip().str.lower(),
            }
        )
        tmp["label"] = tmp["multiclass"].map(_normalize_liar_label)
        tmp = tmp.dropna(subset=["label", "text"])
        tmp["label"] = tmp["label"].astype(int)
        frames.append(tmp[["text", "label"]])
    if not frames:
        raise FileNotFoundError(
            "No local LIAR files. Place Kaggle `train.tsv` (or full LIAR TSV) under data/raw/ "
            "or use --hf (default) with internet."
        )
    return pd.concat(frames, ignore_index=True)


def _load_news_from_hf() -> pd.DataFrame:
    from datasets import load_dataset

    # Kaggle "True/Fake" style mirror; if Hub moves, use `--news local` + True.csv/Fake.csv
    ds = load_dataset("AlexanderHolmes0/true-fake-news", split="train")
    df = ds.to_pandas()
    # Typical columns: text + binary label; adapt if schema differs
    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("text") or cols.get("article")
    lcol = cols.get("label") or cols.get("class")
    if tcol is None or lcol is None:
        raise ValueError(f"Unexpected news columns: {list(df.columns)}")

    texts = df[tcol].fillna("").astype(str)
    if "title" in cols:
        texts = df[cols["title"]].fillna("").astype(str) + " " + texts
    raw_lab = df[lcol]

    def to_bin(v: object) -> int | None:
        # HuggingFace true-fake-news: 0 = true, 1 = fake (not our 0/1 real/fake)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if v in (0, 0.0):
                return 1  # real
            if v in (1, 1.0):
                return 0  # fake
        s = str(v).strip().lower()
        if s in ("true", "real"):
            return 1
        if s in ("fake", "false"):
            return 0
        try:
            x = int(float(s))
        except (TypeError, ValueError):
            return None
        if x in (0, 1):
            return 1 if x == 0 else 0
        return None

    out = pd.DataFrame({"text": texts.str.replace(r"\s+", " ", regex=True).str.strip()})
    out["label"] = raw_lab.map(to_bin)
    out = out.dropna(subset=["label", "text"])
    out["label"] = out["label"].astype(int)
    return out


def _load_news_from_local() -> pd.DataFrame:
    true_p, fake_p = RAW_DIR / "True.csv", RAW_DIR / "Fake.csv"
    if not true_p.exists() or not fake_p.exists():
        raise FileNotFoundError(
            "Place Kaggle `True.csv` and `Fake.csv` in data/raw/ (from emineyetm or clementbisaillon dataset)."
        )
    # Common schema: title, text, subject, date
    tdf = pd.read_csv(true_p, dtype=str)
    fdf = pd.read_csv(fake_p, dtype=str)
    for name, d in ("True", tdf), ("Fake", fdf):
        if "text" not in d.columns:
            raise ValueError(f"{name}.csv must include a 'text' column (Kaggle format).")
    real = pd.DataFrame(
        {
            "text": (
                tdf.get("title", pd.Series([""] * len(tdf))).fillna("").astype(str)
                + " "
                + tdf["text"].fillna("").astype(str)
            )
            .str.replace(r"\s+", " ", regex=True)
            .str.strip(),
            "label": 1,
        }
    )
    fake = pd.DataFrame(
        {
            "text": (
                fdf.get("title", pd.Series([""] * len(fdf))).fillna("").astype(str)
                + " "
                + fdf["text"].fillna("").astype(str)
            )
            .str.replace(r"\s+", " ", regex=True)
            .str.strip(),
            "label": 0,
        }
    )
    return pd.concat([real, fake], ignore_index=True)


def _dedupe_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.len() > 10]
    df = df.drop_duplicates(subset=["text"], keep="first")
    return df.reset_index(drop=True)


def _print_stats(name: str, df: pd.DataFrame) -> None:
    n = len(df)
    n_real = int((df["label"] == 1).sum()) if n else 0
    n_fake = int((df["label"] == 0).sum()) if n else 0
    print(f"\n=== {name} ===")
    print(f"rows: {n} | real(1): {n_real} | fake(0): {n_fake}")
    if n:
        print("sample:\n", df.head(2).to_string(index=False))


def run(*, liar_source: str, news_source: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if liar_source == "hf":
        liar = _load_liar_from_hf()
    else:
        liar = _load_liar_from_local()

    liar = _dedupe_and_clean(liar)
    liar.to_csv(DATA_DIR / "cleaned_liar.csv", index=False)
    _print_stats("LIAR (cleaned)", liar)

    if news_source == "hf":
        news = _load_news_from_hf()
    else:
        news = _load_news_from_local()

    news = _dedupe_and_clean(news)
    news.to_csv(DATA_DIR / "cleaned_kaggle.csv", index=False)
    _print_stats("Kaggle-style news (cleaned)", news)

    combined = pd.concat([liar, news], ignore_index=True)
    combined = _dedupe_and_clean(combined)
    out_path = DATA_DIR / "combined_dataset.csv"
    combined.to_csv(out_path, index=False)
    _print_stats("COMBINED", combined)
    print(f"\nWrote: {out_path} ({len(combined)} rows).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--liar",
        choices=["hf", "local"],
        default="hf",
        help="Load LIAR from HuggingFace Hub or data/raw/ TSV",
    )
    p.add_argument(
        "--news",
        choices=["hf", "local"],
        default="hf",
        help="Load article dataset from Hub or data/raw/ True.csv+Fake.csv",
    )
    args = p.parse_args()
    try:
        run(liar_source=args.liar, news_source=args.news)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
