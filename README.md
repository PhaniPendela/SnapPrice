# SnapPrice (US)

Explainable home-price estimator for US residential listings. Enter a property,
get a price range **and** the dollar reasons behind it (XGBoost + SHAP).

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and the decisions behind it.

## Setup

```bash
# Python deps (note: xgboost-cpu, not xgboost — avoids the 300MB GPU wheel)
pip install pandas pyarrow scikit-learn xgboost-cpu shap joblib fastapi uvicorn kaggle
```

## Run (from repo root)

```bash
# 1. Get data  (needs ~/.kaggle/kaggle.json) -> data/raw/realtor_data.csv
kaggle datasets download ahmedshahriarsakib/usa-real-estate-dataset -p data/raw/ --unzip

# 2. ETL: clean + feature-engineer  -> data/processed/clean.parquet
python etl/pipeline.py

# 3. Train  -> model/artifacts/snapprice_pipeline.pkl
python model/train.py

# 4. Evaluate on holdout  (MAE / MAPE / R2 + worst predictions)
python model/evaluate.py

# 5. SHAP demo  (per-prediction $ breakdown)
python model/explain.py

# 6. API  -> http://127.0.0.1:8000/estimate
uvicorn api.main:app --reload

# 7. Frontend  -> http://localhost:3000
cd frontend && npm install && npm run dev
```

## Notes

- `data/` and `node_modules/` are large/regenerable; the trained artifacts
  (`model/artifacts/*.pkl`, `cache/comps_cache.json`) are committed so the API
  runs without retraining.

## Quick start (skip training)

The model and cache are already committed, so a reviewer can skip the data
download, ETL, and training (steps 1–5 above) and go straight to the app:

```bash
git clone https://github.com/YOUR_USERNAME/snapprice.git
cd snapprice
pip install -r requirements.txt

# API (loads pipeline + SHAP + cache at startup)
uvicorn api.main:app --reload --port 8000

# In a new terminal — frontend (proxies /estimate to the API)
cd frontend && npm install && npm start
# Opens at http://localhost:3000
```
