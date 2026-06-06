# SnapPrice — Architecture

## What it is

SnapPrice estimates what a US home is worth. You give it the basics — zip code,
beds, baths, square footage — and it returns a dollar estimate plus a short,
plain-English reason for that number ("the local price level adds $698k", "an
extra bathroom takes off $40k"). The explanation is the whole point: most price
tools give you a number and hide the reasoning. We show it.

## The flow, end to end

```
raw CSV  ──►  ETL  ──►  clean.parquet  ──►  train  ──►  model + metadata
                                                  │
                                            build cache
                                                  │
                                                  ▼
   browser  ──►  React card  ──►  POST /estimate  ──►  FastAPI  ──►  price + reasons
```

1. **Data** — a ~2M-row Realtor.com listings dump from Kaggle. Each row has a
   price, beds, baths, lot size, interior size, and a location (zip / city /
   state).
2. **ETL** ([etl/pipeline.py](etl/pipeline.py)) — cleans the mess and writes a
   tidy `clean.parquet`.
3. **Training** ([model/train.py](model/train.py)) — fits an XGBoost model and
   saves it as a single `.pkl`, plus a small metadata file of lookups it needs
   to serve.
4. **Cache** ([etl/build_cache.py](etl/build_cache.py)) — precomputes the
   per-zip numbers the live model needs into one small JSON.
5. **API** ([api/main.py](api/main.py)) — loads everything once at startup and
   answers `POST /estimate`.
6. **Frontend** ([frontend/src/PriceCard.jsx](frontend/src/PriceCard.jsx)) — a
   form and a result card that calls the API and draws the answer.

## The pieces

**Data cleaning.** We throw out obvious junk first: missing or zero prices,
prices under $10k (family transfers, typos) and over $10M (mansions that warp
the model), homes under 200 sqft, and exact duplicates. Then, within each zip,
we drop listings whose price-per-sqft is wildly off from their neighbors (more
than 2.5 standard deviations out) — that catches typos without us hand-picking a
threshold for every city. Missing beds/baths/lot sizes get filled with the local
median, and we keep a flag noting which values we had to guess.

**The model.** XGBoost wrapped in a scikit-learn Pipeline with a scaler. It
predicts the raw dollar price. We don't cap the number of trees — training keeps
going until the validation error stops improving, then stops on its own. The
scaler and model are saved together as one file so the exact same preparation
runs at prediction time.

**Location signal.** There are tens of thousands of US zips — far too many to
one-hot encode. Instead, each zip carries one number: the typical price-per-sqft
for that area. That single column captures "where" without blowing up the
feature count. It's computed only from the training data so the model never
peeks at test answers.

**Explanations.** SHAP looks at one prediction and splits the price into
per-feature dollar amounts that add up to the estimate. Because the model
predicts dollars directly, those contributions are already in dollars — no
conversion needed. The card shows the top few: green when a feature pushes the
price up, red when it pulls it down.

**Confidence.** Every estimate comes with a price range, not just a point. We
widen the range when a zip has few comparable listings (and label it "low
confidence") and tighten it when there are plenty. Hiding uncertainty from a
seller is worse than showing it.

**The cache.** The live model needs two things that aren't worth recomputing per
request: how many comparable listings each zip has, and the median bed/bath/lot
values to fall back on when a request leaves a field blank. We bake those into
one small JSON at build time so the API stays fast and doesn't touch the 30MB
dataset on every call.

**Serving.** The API loads the model, the explainer, the metadata, and the cache
once when it boots. After that, each request is just: build the feature row,
predict, explain — well under 100ms. No database, no live data fetch.

## Why these choices

- **XGBoost, not linear regression** — home prices bend and interact (lot size
  matters differently in Texas than Manhattan; beds matter differently by zip).
  A straight line can't capture that without a lot of manual fudging.
- **One saved Pipeline** — bundling the scaler with the model means the
  prediction-time prep can't drift from the training-time prep. One file, no
  skew.
- **Stop training automatically** — letting the validation error decide the tree
  count is more honest than guessing a number and risks less overfitting.
- **SHAP, not feature importance** — feature importance tells you what matters on
  average; SHAP tells you what mattered for *this* house, in dollars. That's what
  makes the plain-English card possible.
- **Zip as the unit of "location"** — it's the natural US market boundary,
  tighter than a city and meaningful to a seller.
- **Load once at startup** — the model file is read a single time; every request
  after that is pure inference.
- **Commit the trained model** — anyone can clone the repo and run the API
  immediately without retraining; the training script is still there if they want
  to reproduce it.

## What's not done (and why)

- **Live data feed (MLS / ATTOM)** — we use a fixed Kaggle snapshot. Production
  would refresh listings on a schedule; fine to skip for a demo.
- **Automatic retraining** — no cron/Celery job to retrain on fresh data. The
  model is trained once, by hand.
- **Caching repeated lookups (Redis)** — not needed at this scale; the in-memory
  cache is enough.
- **Photos / condition scoring** — judging a home from its pictures needs a
  separate computer-vision model and labeled data. A clear v2 item.
- **User accounts / auth** — the demo is open; no login flow.
- **Deployment** — runs locally (one terminal for the API, one for the
  frontend). No cloud setup.
