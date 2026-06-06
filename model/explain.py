"""SnapPrice SHAP explainability — Phase 5 (US edition).

Per-prediction price attribution in USD using SHAP's TreeExplainer. Because the
model is trained on raw price (not log), each SHAP value is already a dollar
contribution, which is exactly what powers the plain-English breakdown.

explain_prediction(pipeline, explainer, row) -> the API response shape from
PLAN.md Phase 5 (impact_usd instead of impact_inr):

    {
      "price_low": int, "price_mid": int, "price_high": int,
      "shap_factors": [{"feature","label","impact_usd","direction"}, ...],
      "low_confidence": bool, "comp_count": int
    }

Price band = mid +/- 10%  (tighten to 7% if comp_count > 10, widen to 15% if
low_confidence). Run as a script for a demo on a few test rows.
"""

import joblib
import numpy as np
import pandas as pd
import shap

PIPELINE_PKL = "model/artifacts/snapprice_pipeline.pkl"
META_PKL = "model/artifacts/feature_metadata.pkl"
TEST = "data/processed/test_engineered.parquet"

# Human-readable labels for the plain-English output.
FRIENDLY = {
    "bed": "Bedrooms",
    "bath": "Bathrooms",
    "house_size": "Home size (sqft)",
    "acre_lot": "Lot size (acres)",
    "state_encoded": "State",
    "city_encoded": "City",
    "status_encoded": "Listing status",
    "zip_median_ppsf": "Local price level (zip)",
    "bed_imputed": "Bedrooms (estimated)",
    "bath_imputed": "Bathrooms (estimated)",
    "acre_lot_imputed": "Lot size (estimated)",
    "zip_comp_count": "Local comp count",
    "low_confidence": "Low-confidence area",
}


def build_explainer(pipeline):
    """TreeExplainer over exactly the trees predict() uses.

    After early stopping the booster keeps extra trees past best_iteration that
    predict() ignores; slicing to best_iteration+1 keeps SHAP additive with the
    reported prediction.
    """
    model = pipeline.named_steps["model"]
    booster = model.get_booster()
    best = getattr(model, "best_iteration", None)
    if best is not None:
        booster = booster[: int(best) + 1]
    return shap.TreeExplainer(booster)


def explain_prediction(pipeline, explainer, row: pd.DataFrame, top_k: int = 6) -> dict:
    """Explain one prediction. `row` is a 1-row DataFrame of the model FEATURES
    (raw/unscaled, in training order)."""
    scaler = pipeline.named_steps["scaler"]
    Xs = scaler.transform(row)                      # scaled, FEATURES order
    price_mid = float(pipeline.predict(row)[0])

    sv = np.asarray(explainer.shap_values(Xs))[0]   # per-feature USD contributions
    factors = [
        {
            "feature": f,
            "label": FRIENDLY.get(f, f),
            "impact_usd": int(round(v / 1000.0) * 1000),   # round to nearest $1k
            "direction": "positive" if v >= 0 else "negative",
        }
        for f, v in zip(row.columns, sv)
    ]
    factors.sort(key=lambda d: abs(d["impact_usd"]), reverse=True)
    factors = [f for f in factors[:top_k] if f["impact_usd"] != 0]

    comp_count = int(row["zip_comp_count"].iloc[0])
    low_conf = bool(int(row["low_confidence"].iloc[0]))
    pct = 0.15 if low_conf else (0.07 if comp_count > 10 else 0.10)

    return {
        "price_low": int(round(price_mid * (1 - pct))),
        "price_mid": int(round(price_mid)),
        "price_high": int(round(price_mid * (1 + pct))),
        "shap_factors": factors,
        "low_confidence": low_conf,
        "comp_count": comp_count,
    }


def _demo():
    pipeline = joblib.load(PIPELINE_PKL)
    meta = joblib.load(META_PKL)
    feats = meta["features"]
    df = pd.read_parquet(TEST)
    explainer = build_explainer(pipeline)

    sample = df.sample(4, random_state=7)
    for idx in sample.index:
        row = df.loc[[idx], feats]              # preserves numeric dtypes
        out = explain_prediction(pipeline, explainer, row)
        r = df.loc[idx]
        print("=" * 64)
        print(f"{int(r['bed'])} bd / {int(r['bath'])} ba, {int(r['house_size'])} sqft  "
              f"| {r['city']}, {r['state']} {r['zip_code']}  ({r['status']})")
        print(f"  Estimate : ${out['price_mid']:,}   "
              f"range ${out['price_low']:,} – ${out['price_high']:,}")
        print(f"  Actual   : ${int(r['price']):,}")
        print(f"  Comps={out['comp_count']}  low_confidence={out['low_confidence']}")
        print("  Top factors:")
        for f in out["shap_factors"]:
            sign = "+" if f["direction"] == "positive" else "-"
            print(f"    {sign} {f['label']:<26} {sign}${abs(f['impact_usd']):,}")


if __name__ == "__main__":
    _demo()
