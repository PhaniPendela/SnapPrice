"""SnapPrice ETL — Phase 2 (US edition).

clean_and_engineer(df) takes the raw realtor.com US dataset and returns a
feature-ready DataFrame. Mirrors PLAN.md Phase 2, adapted for US data:

  * locality            -> zip_code   (comp key, target encoding done in train)
  * BHK / furnishing     -> dropped; US listings give bed/bath directly
  * property_age / amenity_score / floor_num -> dropped (no source column)
  * ₹ thresholds         -> USD thresholds (see constants below)
  * statistical 2.5σ group -> grouped by (state, bed) instead of (city, BHK)

PLAN.md is intentionally left describing the India version; the deltas live
here. The target-encoded zip median price is NOT baked in (it is leakage-prone
and must be computed on the train fold only — that happens in model/train.py).

Run: python etl/pipeline.py
"""

import os

import numpy as np
import pandas as pd

RAW_CSV = "data/raw/realtor_data.csv"
OUT_PARQUET = "data/processed/clean.parquet"

# --- Hard-filter thresholds (USD / sqft), chosen from the data profile -------
KEEP_STATUS = {"for_sale", "sold"}   # drop ready_to_build (placeholder prices)
PRICE_MIN = 10_000          # below this: data errors / family transfers (~1%ile)
PRICE_MAX = 10_000_000      # above this: ultra-luxury + the 2^31-1 garbage sentinel
SIZE_MIN = 200              # sqft; below this is implausible
SIZE_MAX = 20_000           # sqft; above this is garbage (max in raw = 1.04e9)
BED_MAX = 12                # raw has bed=473, bath=830 — clear errors
BATH_MAX = 12
PPSF_MIN = 5                # global $/sqft sanity band before group-wise filter
PPSF_MAX = 10_000
STD_SIGMA = 2.5             # group outlier cutoff (PLAN.md)
STD_MIN_GROUP = 10          # only apply σ-filter to groups this large
LOW_CONF_COMPS = 5          # zip with fewer comps than this -> low_confidence

FINAL_COLS = [
    "price", "bed", "bath", "house_size", "acre_lot", "price_per_sqft",
    "city", "state", "zip_code", "status",
    "state_encoded", "city_encoded",
    "bed_imputed", "bath_imputed", "acre_lot_imputed",
    "zip_comp_count", "low_confidence",
]


def load_raw(path: str = RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def _impute_with_fallback(df, col, group_cols):
    """Fill NaN in `col` with median by each group in order, then global median.
    Returns (filled_series, imputed_flag)."""
    flag = df[col].isna().astype("int8")
    out = df[col]
    for g in group_cols:
        out = out.fillna(df.groupby(g)[col].transform("median"))
    out = out.fillna(out.median())
    return out, flag


def clean_and_engineer(df: pd.DataFrame, verbose: bool = True):
    """Clean + feature-engineer the raw US dataset. Returns (clean_df, funnel)."""
    funnel = []

    def step(name, frame):
        funnel.append((name, len(frame)))
        if verbose:
            print(f"  {name:<42} {len(frame):>10,}")

    if verbose:
        print("Cleaning funnel (rows surviving each step):")
    step("raw", df)

    df = df.drop_duplicates()
    step("drop_duplicates", df)

    # --- Status filter: keep only listings with real prices ------------------
    df = df[df["status"].isin(KEEP_STATUS)]
    step("status in {for_sale, sold}", df)

    # --- Hard filters: nulls / zeros on essential columns --------------------
    df = df[df["price"].notna() & (df["price"] > 0)]
    df = df[df["house_size"].notna() & (df["house_size"] > 0)]
    df = df[df["zip_code"].notna()]            # zip is the comp key — required
    step("price/house_size/zip present", df)

    # --- Hard bounds (replaces ₹ floor/ceiling) ------------------------------
    df = df[(df["price"] >= PRICE_MIN) & (df["price"] <= PRICE_MAX)]
    step(f"price in [{PRICE_MIN:,}, {PRICE_MAX:,}]", df)

    df = df[(df["house_size"] >= SIZE_MIN) & (df["house_size"] <= SIZE_MAX)]
    step(f"house_size in [{SIZE_MIN}, {SIZE_MAX:,}]", df)

    # bed/bath sanity (NaN comparisons are False -> nulls kept for imputation)
    df = df[~((df["bed"] > BED_MAX) | (df["bath"] > BATH_MAX))]
    step(f"bed/bath <= {BED_MAX}", df)

    # --- price_per_sqft + global sanity band ---------------------------------
    df = df.copy()
    df["price_per_sqft"] = df["price"] / df["house_size"]
    df = df[(df["price_per_sqft"] >= PPSF_MIN) & (df["price_per_sqft"] <= PPSF_MAX)]
    step(f"price_per_sqft in [{PPSF_MIN}, {PPSF_MAX:,}]", df)

    # --- Statistical outlier removal: 2.5σ within (state, bed) groups --------
    # bed may still be NaN here; those rows form no group -> kept (can't judge).
    grp = df.groupby(["state", "bed"])["price_per_sqft"]
    gmean, gstd, gcnt = grp.transform("mean"), grp.transform("std"), grp.transform("count")
    z = (df["price_per_sqft"] - gmean) / gstd
    keep = z.isna() | (gcnt < STD_MIN_GROUP) | (z.abs() <= STD_SIGMA)
    df = df[keep]
    step(f"within {STD_SIGMA}σ of (state,bed) ppsf", df)

    # --- ">3 features missing" analog: drop rows with no bed/bath/lot at all --
    core_missing = df[["bed", "bath", "acre_lot"]].isna().sum(axis=1)
    df = df[core_missing < 3]
    step("not all of bed/bath/acre_lot missing", df)

    # --- Missing value imputation (city -> state -> global median) -----------
    df = df.copy()
    df["bed"], df["bed_imputed"] = _impute_with_fallback(df, "bed", ["city", "state"])
    df["bath"], df["bath_imputed"] = _impute_with_fallback(df, "bath", ["city", "state"])
    df["acre_lot"], df["acre_lot_imputed"] = _impute_with_fallback(df, "acre_lot", ["city", "state"])

    # A handful of rows have no city; keep them (zip/state are valid) but label.
    df["city"] = df["city"].fillna("Unknown")
    # Winsorize the absurd lot-size tail (raw max ~100k acres; median 0.2).
    df["acre_lot"] = df["acre_lot"].clip(upper=df["acre_lot"].quantile(0.999))

    # --- Feature engineering -------------------------------------------------
    # zip as zero-padded 5-char string (preserves leading zeros, e.g. 601->00601)
    df["zip_code"] = df["zip_code"].astype(int).astype(str).str.zfill(5)
    # label encodings (identity maps, no target leakage)
    df["state_encoded"] = pd.factorize(df["state"])[0]
    df["city_encoded"] = pd.factorize(df["city"])[0]
    # comp density per zip + low-confidence flag
    df["zip_comp_count"] = df.groupby("zip_code")["price"].transform("size").astype("int32")
    df["low_confidence"] = (df["zip_comp_count"] < LOW_CONF_COMPS).astype("int8")

    df = df[FINAL_COLS].reset_index(drop=True)
    return df, funnel


def _comp_summary(df):
    zc = df.groupby("zip_code").size()
    print("\nComp tracking (by zip_code):")
    print(f"  unique zips           : {zc.size:,}")
    print(f"  median comps / zip    : {zc.median():.0f}")
    print(f"  zips with <{LOW_CONF_COMPS} comps     : {(zc < LOW_CONF_COMPS).sum():,} "
          f"({(zc < LOW_CONF_COMPS).mean()*100:.1f}% of zips)")
    print(f"  rows flagged low_conf : {int(df['low_confidence'].sum()):,} "
          f"({df['low_confidence'].mean()*100:.1f}% of rows)")


if __name__ == "__main__":
    print(f"Loading {RAW_CSV} ...")
    raw = load_raw()
    print(f"  {len(raw):,} rows x {raw.shape[1]} cols\n")

    clean, funnel = clean_and_engineer(raw)

    kept = len(clean) / funnel[0][1] * 100
    print(f"\nFinal clean dataset: {len(clean):,} rows x {clean.shape[1]} cols "
          f"({kept:.1f}% of raw retained)")

    _comp_summary(clean)

    os.makedirs(os.path.dirname(OUT_PARQUET), exist_ok=True)
    clean.to_parquet(OUT_PARQUET, index=False)
    print(f"\nSaved -> {OUT_PARQUET}")
    print("\nSchema:")
    print(clean.dtypes.to_string())
