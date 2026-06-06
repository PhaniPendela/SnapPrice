"""SnapPrice API — Phase 6 (US edition).

FastAPI app exposing POST /estimate. The trained Pipeline, SHAP explainer, the
feature metadata (encoders + train-fold zip target-encoding) and the per-zip
comps cache are all loaded once at startup, so request time is inference + SHAP
only (<100ms). See PLAN.md Phase 6.

US deltas vs PLAN.md: input is zip_code (not locality) + bed/bath (not BHK /
furnishing); all money is USD. Comps are filtered by zip_code. The response
shape comes straight from model/explain.py -> explain_prediction().

Request:
  POST /estimate
  { "zip_code": "78701", "city": "Austin", "state": "Texas",
    "bed": 3, "bath": 2, "house_size": 1800, "acre_lot": 0.2,
    "status": "for_sale" }

Run: uvicorn api.main:app --reload
"""

import json
import os
import sys
from contextlib import asynccontextmanager
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Make the project root importable so we can reuse the Phase 5 SHAP helpers.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.explain import build_explainer, explain_prediction  # noqa: E402

PIPELINE_PKL = "model/artifacts/snapprice_pipeline.pkl"
META_PKL = "model/artifacts/feature_metadata.pkl"
CACHE_JSON = "cache/comps_cache.json"


# --- Request / response schemas ---------------------------------------------

class EstimateRequest(BaseModel):
    zip_code: str = Field(..., description="US ZIP code, e.g. '78701'")
    house_size: float = Field(..., gt=0, description="Interior size in sqft")
    city: Optional[str] = None
    state: Optional[str] = None
    bed: Optional[float] = Field(None, ge=0)
    bath: Optional[float] = Field(None, ge=0)
    acre_lot: Optional[float] = Field(None, ge=0)
    status: str = "for_sale"


class ShapFactor(BaseModel):
    feature: str
    label: str
    impact_usd: int
    direction: str


class EstimateResponse(BaseModel):
    price_low: int
    price_mid: int
    price_high: int
    shap_factors: List[ShapFactor]
    low_confidence: bool
    comp_count: int


# --- Startup: load artifacts once -------------------------------------------

def _normalize_zip(raw: str) -> str:
    """5-char zero-padded ZIP, matching etl/pipeline.py (e.g. '601' -> '00601',
    '78701-1234' -> '78701')."""
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    return digits[:5].zfill(5) if digits else ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = joblib.load(PIPELINE_PKL)
    app.state.explainer = build_explainer(app.state.pipeline)
    meta = joblib.load(META_PKL)
    app.state.meta = meta
    app.state.features = meta["features"]

    # Case-insensitive encoder lookups (the form sends free-text city/state).
    app.state.state_code = {k.lower(): v for k, v in meta["state_code"].items()}
    app.state.city_code = {k.lower(): v for k, v in meta["city_code"].items()}

    with open(CACHE_JSON) as f:
        cache = json.load(f)
    app.state.comps = cache["zips"]
    app.state.medians = cache["medians"]

    print(f"Loaded pipeline, {len(app.state.comps):,} cached zips, "
          f"{len(app.state.features)} model features. Ready.")
    yield


app = FastAPI(title="SnapPrice API", version="1.0.0", lifespan=lifespan)

# Permissive CORS for the hackathon demo (the Vite dev server proxies /estimate,
# but this also covers calling the API directly from the browser).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Feature assembly --------------------------------------------------------

def _build_feature_row(app, req: EstimateRequest) -> pd.DataFrame:
    """Turn a request into the 1-row, FEATURES-ordered frame the model expects."""
    meta = app.state.meta
    zip5 = _normalize_zip(req.zip_code)
    state_key = (req.state or "").strip().lower()
    city_key = (req.city or "").strip().lower()

    # Local price level: train-fold zip median ppsf, falling back state -> global
    # (mirrors model/train.py add_zip_ppsf).
    zip_ppsf = meta["zip_median_ppsf"].get(zip5)
    if zip_ppsf is None:
        zip_ppsf = meta["state_median_ppsf"].get(
            (req.state or "").strip(), meta["global_median_ppsf"])

    # Comp density for this zip (unseen zip -> no comps -> low confidence).
    comp = app.state.comps.get(zip5)
    if comp is not None:
        comp_count = comp["comp_count"]
        low_conf = comp["low_confidence"]
    else:
        comp_count, low_conf = 0, 1

    # Impute bed/bath/acre_lot when omitted, flagging the imputation.
    def fill(value, key):
        if value is None:
            return app.state.medians[key], 1
        return float(value), 0

    bed, bed_imp = fill(req.bed, "bed")
    bath, bath_imp = fill(req.bath, "bath")
    acre_lot, lot_imp = fill(req.acre_lot, "acre_lot")

    row = {
        "bed": bed,
        "bath": bath,
        "house_size": float(req.house_size),
        "acre_lot": acre_lot,
        "state_encoded": app.state.state_code.get(state_key, -1),
        "city_encoded": app.state.city_code.get(city_key, -1),
        "status_encoded": meta["status_map"].get(req.status, 0),
        "zip_median_ppsf": float(zip_ppsf),
        "bed_imputed": bed_imp,
        "bath_imputed": bath_imp,
        "acre_lot_imputed": lot_imp,
        "zip_comp_count": comp_count,
        "low_confidence": low_conf,
    }
    return pd.DataFrame([row], columns=app.state.features).astype("float64")


# --- Routes ------------------------------------------------------------------

@app.get("/")
def root():
    return {"service": "SnapPrice API", "estimate": "POST /estimate"}


@app.get("/health")
def health():
    return {"status": "ok", "cached_zips": len(app.state.comps)}


@app.post("/estimate", response_model=EstimateResponse)
def estimate(req: EstimateRequest):
    try:
        row = _build_feature_row(app, req)
        return explain_prediction(app.state.pipeline, app.state.explainer, row)
    except Exception as exc:  # surface a clean error instead of a 500 stack
        raise HTTPException(status_code=400, detail=f"Estimation failed: {exc}")
