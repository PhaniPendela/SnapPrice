# SnapPrice (US)

Explainable home-price estimator for US residential listings. Enter a property,
get a price range **and** the dollar reasons behind it (XGBoost + SHAP).

## Architecture

```mermaid
flowchart LR
  A[realtor.com CSV<br/>~2.2M rows] --> B[etl/pipeline.py<br/>clean + engineer]
  B --> C[(clean.parquet<br/>~1.59M rows)]
  C --> D[model/train.py<br/>StandardScaler + XGBoost]
  D --> E[(pipeline.pkl<br/>+ metadata)]
  D -.SHAP.-> G[model/explain.py<br/>TreeExplainer]
  E --> F[api/main.py<br/>FastAPI POST /estimate]
  G --> F
  F --> H[frontend<br/>React PriceCard]
```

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

# 7. Frontend  -> http://127.0.0.1:5173
cd frontend && npm install && npm run dev
```

## Notes

- `data/`, model artifacts, and `node_modules/` are gitignored — steps 1–3 regenerate them.
- `PLAN.md` describes the original India design; this build is the US port
  (`zip_code` instead of locality, `bed`/`bath` instead of BHK/furnishing, USD).
