# COMP1945 Fake News Detector Prototype

This folder contains Melvin Man's technical prototype for the COMP1945 fake-news detection project.
It is designed to support the presentation and final report with concrete artifacts: a cached
interactive demo, a dataset preprocessing pipeline, and a TF-IDF + Logistic Regression baseline.

## What Is Included

- `frontend/fake-news-detector.html`: standalone LLM-style classroom demo with animated analysis.
- `inference/demo_cache.json`: 12 short demo statements with verdicts, confidence, topics, and risk signals.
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
server. It is designed for live classroom presentation alongside an external Kahoot game.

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

## Instructor Feedback Response

The instructor noted that the two datasets are comprehensive, but the project should connect older
online training data to real-world contexts. The updated demo addresses this by adding recent-style
test cases across public health, AI, climate, finance scams, technology rumors, politics, and public
safety.

The demo now labels each example by:

- Text type: headline or article-style snippet.
- Topic: public health, AI, climate, finance, technology, politics, or safety.
- Time period: recent-style, historical, or dataset-style.
- Risk signal: miracle cure framing, anonymous authority, urgency, conspiracy framing, or exaggerated risk.

## Presentation Wording

Suggested explanation:

> The preprocessing and baseline model are implemented in Python. The demo shows how an end user
> would interact with a fake-news scanner: input text, AI analysis, risk signals, confidence, and a
> REAL/FAKE verdict. I also added recent-style examples to address the instructor's feedback about
> connecting older datasets to current misinformation patterns.

## Limitations

This prototype is a preliminary model/demo, which matches the course guideline that a working
model is not required but can be a bonus. Text-only fake-news classification is limited because
real fact-checking often needs source verification, evidence retrieval, and up-to-date external
knowledge.
