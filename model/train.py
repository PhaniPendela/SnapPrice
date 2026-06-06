"""SnapPrice model training — Phase 3 (US edition).

Trains an XGBoost regressor (inside a scikit-learn Pipeline with StandardScaler)
to predict US home price in USD. Mirrors PLAN.md Phase 3 with the US deltas:

  * 60/20/20 train / val / test split, stratified by state, random_state=42
  * val fold drives XGBoost early stopping; test fold is the untouched holdout
  * zip_median_ppsf = target-encoded median price_per_sqft per zip_code,
    computed on the TRAIN fold only (fallback: state median -> global median)
  * price_per_sqft is NOT a feature (it equals price/house_size -> target leak)

XGBoost is deliberately lightly configured (depth, tree count, early stopping,
eval metric, lr=0.05) — no subsample / colsample / other regularization.

Artifacts written to model/artifacts/:
  snapprice_pipeline.pkl   the fitted Pipeline (scaler + model)
  feature_metadata.pkl     encoders / target-encoding maps for serving
And data/processed/test_engineered.parquet for Phase 4 evaluation & SHAP.

Run: python model/train.py
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

CLEAN = "data/processed/clean.parquet"
ART_DIR = "model/artifacts"
PIPELINE_PKL = os.path.join(ART_DIR, "snapprice_pipeline.pkl")
META_PKL = os.path.join(ART_DIR, "feature_metadata.pkl")
TEST_OUT = "data/processed/test_engineered.parquet"

RANDOM_STATE = 42
STATUS_MAP = {"for_sale": 0, "sold": 1}

# Model feature columns (order matters — persisted for serving).
FEATURES = [
    "bed", "bath", "house_size", "acre_lot",
    "state_encoded", "city_encoded", "status_encoded",
    "zip_median_ppsf",
    "bed_imputed", "bath_imputed", "acre_lot_imputed",
    "zip_comp_count", "low_confidence",
]
TARGET = "price"


def metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    return mae, mape, r2


def main():
    print(f"Loading {CLEAN} ...")
    df = pd.read_parquet(CLEAN)
    df["status_encoded"] = df["status"].map(STATUS_MAP).astype("int8")
    print(f"  {len(df):,} rows")

    # --- 60/20/20 split, stratified by state --------------------------------
    df_tmp, df_test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE, stratify=df["state"])
    df_train, df_val = train_test_split(
        df_tmp, test_size=0.25, random_state=RANDOM_STATE, stratify=df_tmp["state"])
    print(f"  split -> train {len(df_train):,} | val {len(df_val):,} | test {len(df_test):,}")

    # --- Target encoding on TRAIN only (zip -> median price_per_sqft) --------
    zip_med = df_train.groupby("zip_code")["price_per_sqft"].median()
    state_med = df_train.groupby("state")["price_per_sqft"].median()
    global_med = float(df_train["price_per_sqft"].median())

    def add_zip_ppsf(frame):
        v = frame["zip_code"].map(zip_med)
        v = v.fillna(frame["state"].map(state_med))
        v = v.fillna(global_med)
        return frame.assign(zip_median_ppsf=v.astype("float64"))

    df_train = add_zip_ppsf(df_train)
    df_val = add_zip_ppsf(df_val)
    df_test = add_zip_ppsf(df_test)

    X_train, y_train = df_train[FEATURES], df_train[TARGET]
    X_val, y_val = df_val[FEATURES], df_val[TARGET]
    X_test, y_test = df_test[FEATURES], df_test[TARGET]

    # --- Scale (fit on train), then fit XGB with early stopping on val ------
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)

    model = XGBRegressor(
        n_estimators=2000,          # high — early stopping selects the real count
        learning_rate=0.05,
        max_depth=6,
        early_stopping_rounds=50,
        eval_metric="mae",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    print("\nTraining XGBoost (early stopping on val MAE)...")
    model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=100)
    best_iter = int(model.best_iteration)
    print(f"\nEarly stopping selected {best_iter + 1} trees "
          f"(of 2000 max).")

    # Assemble the serving Pipeline from the fitted components.
    pipeline = Pipeline([("scaler", scaler), ("model", model)])

    # --- Quick sanity metrics (formal report is Phase 4 evaluate.py) --------
    print("\n             MAE            MAPE      R2")
    for name, Xf, yf in [("val ", X_val, y_val), ("test", X_test, y_test)]:
        mae, mape, r2 = metrics(yf.values, pipeline.predict(Xf))
        print(f"  {name}  ${mae:>12,.0f}   {mape:6.1f}%   {r2:.3f}")

    # --- Persist artifacts --------------------------------------------------
    os.makedirs(ART_DIR, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PKL)

    meta = {
        "features": FEATURES,
        "target": TARGET,
        "status_map": STATUS_MAP,
        "zip_median_ppsf": zip_med.to_dict(),
        "state_median_ppsf": state_med.to_dict(),
        "global_median_ppsf": global_med,
        "state_code": df.drop_duplicates("state").set_index("state")["state_encoded"].to_dict(),
        "city_code": df.drop_duplicates("city").set_index("city")["city_encoded"].to_dict(),
        "best_iteration": best_iter,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(meta, META_PKL)

    # Save engineered test fold (features + raw geo) for evaluate.py & SHAP.
    keep = FEATURES + [TARGET, "city", "state", "zip_code", "status",
                       "price_per_sqft", "zip_comp_count", "low_confidence"]
    df_test[list(dict.fromkeys(keep))].reset_index(drop=True).to_parquet(TEST_OUT, index=False)

    print(f"\nSaved -> {PIPELINE_PKL}")
    print(f"Saved -> {META_PKL}")
    print(f"Saved -> {TEST_OUT}  ({len(df_test):,} rows)")


if __name__ == "__main__":
    main()
