"""SnapPrice tuning experiment — does more depth/trees or subsample/colsample
help the (underfit) model? Trains a few configs on the same split and prints a
comparison. Reference row d6_t2000_plain is the already-trained baseline.

Run: python model/experiment.py
"""

import time

from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from train import prepare_splits, metrics

COMMON = dict(learning_rate=0.05, early_stopping_rounds=50,
              eval_metric="mae", random_state=42, n_jobs=-1)

CONFIGS = {
    "d6_t1200_plain":  dict(max_depth=6, n_estimators=1200),
    "d6_t1200_sample": dict(max_depth=6, n_estimators=1200, subsample=0.8, colsample_bytree=0.8),
    "d6_t2000_sample": dict(max_depth=6, n_estimators=2000, subsample=0.8, colsample_bytree=0.8),
}


def main():
    s = prepare_splits(verbose=False)
    scaler = StandardScaler().fit(s.X_train)
    Xtr, Xv, Xte = scaler.transform(s.X_train), scaler.transform(s.X_val), scaler.transform(s.X_test)
    ytr, yv, yte = s.y_train.values, s.y_val.values, s.y_test.values

    print("REF d6_t2000_plain (already trained): test_MAE=95,714 test_MAPE=25.7% test_R2=0.856", flush=True)
    for name, cfg in CONFIGS.items():
        t = time.time()
        m = XGBRegressor(**cfg, **COMMON).fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
        trees = int(m.best_iteration) + 1
        tmae, tmape, tr2 = metrics(yte, m.predict(Xte))
        print(f"RESULT {name:18s} trees={trees:<5} "
              f"test_MAE={tmae:>10,.0f} test_MAPE={tmape:5.1f}% test_R2={tr2:.3f} "
              f"({time.time()-t:.0f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
