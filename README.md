# News Sentinel — Fake News Detection (NLP + Interactive Demo)

> First-stage AI fake-news detector built end-to-end — data pipeline, classical ML baseline, source-stratified evaluation, and a standalone browser demo.
> Solo technical prototype for COMP1945 (HKUST AI for Everyone, 2026).

**Stack:** Python 3 · pandas · scikit-learn · HTML/CSS/JS (no framework, no backend)

---

## Project Highlights

- **End-to-end ML pipeline** — preprocessing, training, evaluation, and packaging in ~600 lines of Python.
- **TF-IDF + Logistic Regression baseline** — **89.7%** combined held-out accuracy, **0.896** macro F1.
- **Source-stratified evaluation** — separate Kaggle (~**99.4%**) and LIAR (~**72.2%**) numbers so a single misleading headline metric is not the only story.
- **Data-leakage audit** — flagged that ~99% of REAL articles in the Kaggle ISOT subset contain a literal `(Reuters)` source tag, so a one-line rule already reaches ~99.5% on that subset alone. The Kaggle / LIAR gap is not just hyperparameter tuning — it is the dataset.
- **Standalone interactive demo** — 12 short test cases (recent-style headlines + a historical anchor + dataset-style snippets), animated multi-step "AI reasoning" reveal, 15-second audience window. Open one HTML file, no backend, no API key, no Wi-Fi required.

---

## Results (held-out test set, 80/20 stratified split, seed 42)

| Slice                                            | Accuracy | Macro F1 |
|--------------------------------------------------|---------:|---------:|
| **Combined** (Kaggle + LIAR)                     | **0.897**| 0.896    |
| Kaggle ISOT subset                               | ~0.994   | ~0.994   |
| LIAR subset                                      | ~0.722   | ~0.721   |
| Trivial `(Reuters) → REAL` rule (Kaggle subset)  | ~0.995   | —        |

The honest fake-news number is the LIAR-only score, not the headline 89.7%. That is the entire reason this repo ships `evaluate_by_source.py`.

---

## Demo (no install required)

```bash
open frontend/fake-news-detector.html
```

Each of the 12 demo cases shows the model verdict, confidence, and a short reasoning paragraph. Verdicts and confidences are cached into `inference/demo_cache.json` so the demo is offline-deterministic and reproducible.

---

## Reproducing the Numbers

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Place raw data
#    ../LIAR-DATASET/{train,valid,test}.tsv
#    ../Fake News Detection Datasets/{True,Fake}.csv
#    or repo-local: data/raw/{train,valid,test}.tsv + data/raw/{True,Fake}.csv

python data_pipeline.py        # -> data/combined_dataset.csv + dataset_summary.json
python train_baseline.py       # -> models/baseline_pipeline.pkl + baseline_metrics.json
python evaluate_by_source.py   # -> models/evaluation_by_source.json (per-source metrics)
```

---

## Repository Layout

```
fake-news-detector/
  data_pipeline.py            Cleans LIAR + Kaggle ISOT into one binary dataset
  train_baseline.py           TF-IDF + Logistic Regression (stratified by label x source)
  evaluate_by_source.py       Per-source accuracy + the (Reuters) tag baseline
  frontend/
    fake-news-detector.html   Standalone demo UI (no backend)
  inference/
    demo_cache.json           12 demo cases (recent + historical + dataset-style)
  data/
    dataset_summary.json      Row counts and class balance (CSVs are gitignored)
  models/
    baseline_metrics.json     Held-out metrics (PKL artifacts gitignored)
  DATASET_README.txt          Dataset documentation (sources, fields, limitations)
  requirements.txt            Pinned dependencies
```

---

## Honest Limitations

- **Text-only.** No external evidence retrieval or source credibility scoring.
- **Dataset artifact.** The Kaggle `(Reuters)` tag inflates combined accuracy. The LIAR-only number is the more honest measure of the model.
- **Older training distribution.** LIAR + Kaggle ISOT pre-date current AI / crypto / deepfake misinformation patterns. Recent demo cases test out-of-distribution behaviour but do not retrain the model.
- **Binary collapse.** LIAR's six-class truthfulness scale is collapsed to REAL / FAKE, which removes nuance (e.g. "barely-true" → FAKE).

---

## Author

Built and maintained by [Melvin Man](https://github.com/M-man2591). Sole author of the data pipeline, the baseline model, the source-stratified evaluation utility, and the interactive demo.
