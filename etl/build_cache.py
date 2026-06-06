"""SnapPrice serving cache builder.

The trained model needs two things at request time that are NOT in
model/artifacts/feature_metadata.pkl:

  * per-zip comp density   -> zip_comp_count + low_confidence  (model features)
  * impute fallbacks       -> global bed/bath/acre_lot medians (when a request
                              omits one of those fields)

Both are derived from the cleaned dataset, so we precompute them once into a
small JSON the API loads at startup (PLAN.md's cache/comps_cache.json). The
per-zip values are read straight from clean.parquet so they match exactly what
the model saw in training (zip_comp_count = rows per zip, low_confidence =
count < 5; see etl/pipeline.py).

Run: python etl/build_cache.py
"""

import json
import os

import pandas as pd

CLEAN = "data/processed/clean.parquet"
OUT = "cache/comps_cache.json"


def build():
    print(f"Loading {CLEAN} ...")
    df = pd.read_parquet(CLEAN, columns=[
        "zip_code", "zip_comp_count", "low_confidence", "bed", "bath", "acre_lot",
    ])
    print(f"  {len(df):,} rows")

    # One row per zip; zip_comp_count / low_confidence are constant within a zip.
    per_zip = df.groupby("zip_code").agg(
        comp_count=("zip_comp_count", "first"),
        low_confidence=("low_confidence", "first"),
    )
    zips = {
        z: {"comp_count": int(r.comp_count), "low_confidence": int(r.low_confidence)}
        for z, r in per_zip.iterrows()
    }

    medians = {
        "bed": float(df["bed"].median()),
        "bath": float(df["bath"].median()),
        "acre_lot": float(df["acre_lot"].median()),
    }

    cache = {"medians": medians, "zips": zips}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(cache, f)

    print(f"  unique zips : {len(zips):,}")
    print(f"  medians     : {medians}")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    build()
