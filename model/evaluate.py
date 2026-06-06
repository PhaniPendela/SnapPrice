"""SnapPrice evaluation — Phase 4 (US edition).

Loads the trained Pipeline and scores the untouched test fold saved by
model/train.py (data/processed/test_engineered.parquet). Prints MAE, MAPE and
R2, plus the 10 worst predictions which reveal systematic model errors.

Target (PLAN.md): MAPE < 15% is solid; > 20% means revisit feature engineering.

Run: python model/evaluate.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

PIPELINE_PKL = "model/artifacts/snapprice_pipeline.pkl"
META_PKL = "model/artifacts/feature_metadata.pkl"
TEST = "data/processed/test_engineered.parquet"


def main():
    pipeline = joblib.load(PIPELINE_PKL)
    meta = joblib.load(META_PKL)
    feats = meta["features"]

    df = pd.read_parquet(TEST)
    X, y = df[feats], df["price"].values
    pred = pipeline.predict(X)

    err = pred - y
    ape = np.abs(err) / y * 100
    mae = mean_absolute_error(y, pred)
    mape = ape.mean()
    medape = np.median(ape)
    r2 = r2_score(y, pred)

    print(f"Holdout test set: {len(df):,} rows\n")
    print(f"MAE:        ${mae:>12,.0f}")
    print(f"MAPE:       {mape:>12.1f}%   (mean abs % error)")
    print(f"MedAPE:     {medape:>12.1f}%   (median abs % error — robust)")
    print(f"R2:         {r2:>12.3f}")
    target = "OK (<15%)" if mape < 15 else ("revisit FE (>20%)" if mape > 20 else "borderline")
    print(f"\nMAPE vs PLAN.md target: {target}")

    # --- 10 worst predictions (by absolute $ error) -------------------------
    d = df.copy()
    d["predicted"] = pred.round(0).astype("int64")
    d["abs_error"] = np.abs(err).round(0).astype("int64")
    d["ape_%"] = ape.round(1)
    cols = ["city", "state", "zip_code", "status", "bed", "bath", "house_size",
            "price", "predicted", "abs_error", "ape_%", "low_confidence"]
    worst = d.sort_values("abs_error", ascending=False).head(10)[cols]
    pd.set_option("display.width", 200, "display.max_columns", None)
    print("\n10 worst predictions (largest $ error):")
    print(worst.to_string(index=False))

    # --- quick segment breakdown (where does error concentrate?) ------------
    print("\nMAPE by status:")
    for s, g in d.groupby("status"):
        print(f"  {s:9s} n={len(g):>7,}  MAPE={ (np.abs(g['predicted']-g['price'])/g['price']*100).mean():5.1f}%")
    lc = d["low_confidence"] == 1
    print(f"\nMAPE low_confidence zips : {ape[lc].mean():5.1f}%  (n={int(lc.sum()):,})")
    print(f"MAPE normal zips         : {ape[~lc].mean():5.1f}%  (n={int((~lc).sum()):,})")


if __name__ == "__main__":
    main()
