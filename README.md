# COMP1945 Group 26 — Fake News Detection Prototype

## Quick start

```bash
cd fake-news-detector
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. **Data** (needs internet the first time): `python data_pipeline.py`  
   - Uses Hugging Face: `ucsbnlp/liar` + `AlexanderHolmes0/true-fake-news`.  
   - Offline option: place LIAR TSV and Kaggle `True.csv` / `Fake.csv` under `data/raw/`, then:  
     `python data_pipeline.py --liar local --news local`

2. **Baseline model**: `python train_baseline.py` → `models/baseline_model.pkl`, `models/baseline_metrics.json`

3. **Demo cache (pre-computed)**: `python build_demo_cache.py` → `inference/demo_cache.json`

4. **Presentation UI**: open `frontend/fake-news-detector.html` in a browser (works offline; quiz uses embedded cache).

5. **Optional API** (for “Try your own”): `pip install -r requirements-llm.txt` then `uvicorn main:app --host 0.0.0.0 --port 8000`

## Layout

- `data_pipeline.py` — merge & clean datasets  
- `train_baseline.py` — TF–IDF + logistic regression  
- `inference/llm_pipeline.py` — optional HF inference + BART-MNLI fallback  
- `build_demo_cache.py` — 5-question cache for live demo  
- `main.py` — FastAPI  

## Report numbers

After training, use `models/baseline_metrics.json` for accuracy, macro precision / recall / F1 in the final report. LLM path is demonstration-only; full quantitative LLM vs baseline is optional per course scope.
