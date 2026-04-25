# COMP1945 Fake News Detector Prototype

This folder contains the technical prototype for Group 26's COMP1945 fake-news detection project.
It is designed to support the presentation and final report with concrete artifacts: a cached
interactive demo, a dataset preprocessing pipeline, and a TF-IDF + Logistic Regression baseline.

## What Is Included

- `frontend/fake-news-detector.html`: standalone Kahoot-style classroom demo.
- `inference/demo_cache.json`: five pre-computed demo statements and AI-style verdicts.
- `data_pipeline.py`: pandas pipeline for LIAR + Kaggle preprocessing.
- `train_baseline.py`: scikit-learn TF-IDF + Logistic Regression baseline.
- `DATASET_README.txt`: dataset documentation for the final report submission.
- `requirements.txt`: minimal Python dependencies.

## Quick Demo

Open this file directly in a browser:

```bash
open frontend/fake-news-detector.html
```

The HTML file is intentionally standalone and does not require Wi-Fi, an API key, or a running
server. For presentation stability, the five classroom demo responses are cached.

## Data Pipeline

The local project data currently lives outside the repo:

- LIAR: `../LIAR-DATASET`
- Kaggle: `../Fake News Detection Datasets`

Run:

```bash
python data_pipeline.py \
  --liar-dir "../LIAR-DATASET" \
  --kaggle-dir "../Fake News Detection Datasets"
```

Alternative repo-local layout:

```text
data/raw/train.tsv
data/raw/valid.tsv
data/raw/test.tsv
data/raw/True.csv
data/raw/Fake.csv
```

Then run:

```bash
python data_pipeline.py
```

Expected outputs:

- `data/cleaned_liar.csv`
- `data/cleaned_kaggle.csv`
- `data/combined_dataset.csv`
- `data/dataset_summary.json`

## Baseline Model

After `data/combined_dataset.csv` exists, run:

```bash
python train_baseline.py
```

Expected outputs:

- `models/baseline_pipeline.pkl`
- `models/baseline_model.pkl`
- `models/tfidf_vectorizer.pkl`
- `models/baseline_metrics.json`

Use `baseline_metrics.json` for presentation slides and the final report.

Latest local run:

- Dataset rows: 51,869
- Class balance: 23,549 FAKE / 28,320 REAL
- Accuracy: 0.8971
- Macro Precision: 0.8959
- Macro Recall: 0.8969
- Macro F1: 0.8963

These metrics are saved in `models/baseline_metrics.json`.

## Presentation Wording

Suggested explanation if asked whether the demo is live:

> The preprocessing and baseline training code are implemented in Python. For the classroom demo,
> these five responses are pre-computed so the presentation does not depend on Wi-Fi or API
> availability. This is a stability choice, not a claim that the demo is doing live API inference.

## Limitations

This prototype is a preliminary model/demo, which matches the course guideline that a working
model is not required but can be a bonus. Text-only fake-news classification is limited because
real fact-checking often needs source verification, evidence retrieval, and up-to-date external
knowledge.
