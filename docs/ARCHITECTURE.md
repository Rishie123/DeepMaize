# DeepMaize price-forecasting architecture

This document describes the active monthly price path in src/prices/. The older src/rnn/ soil/weather/yield architecture remains as legacy code and is not part of this workflow.

## End-to-end flow

    Hugging Face annual AGMARKNET Parquet files (2001–2026)
                         |
                         v
         Resolve Hub revision to immutable commit
                         |
                         v
       Download selected annual files to local cache
                         |
                         v
      Arrow batch scan -> filter states and maize only
                         |
                         v
          Canonical daily market price Parquet
                         |
                         v
     Monthly median modal/min/max by market/variety/grade
                         |
                         v
      12 consecutive monthly history windows (target t)
                         |
                         v
       train-only feature scaling and chronological split
                         |
                         v
        pooled two-layer PriceLSTM + series embedding
                         |
                         v
         price-unit forecasts and persistence baselines

## Source-ingestion details

data/market_data/download_hf_maize_prices.py reads dataset repository metadata, discovers annual file names, resolves the selected revision to a commit SHA, downloads the chosen year files and scans each Parquet in Arrow batches.

It filters rows by exact state-name membership after case/whitespace normalisation and a case-insensitive maize commodity substring. Selected daily records are written to data/market_data/hf_mandi/maize_prices.parquet. Upstream files are cached by commit SHA so a newer dataset revision does not silently reuse an old same-named Parquet file.

The source fields include state, district, market, commodity, variety, grade, date, minimum price, maximum price, modal price and commodity code. There is no arrival-quantity or market-ID field in the published feature list.

## Monthly price panel

src/prices/prepare_price_panel.py accepts the canonical filtered Parquet or CSV. It validates positive modal prices and, when all bounds are present, enforces minimum ≤ modal ≤ maximum. It creates a monthly record for each market × commodity × variety × grade × price unit.

Monthly target: median daily modal price.
Historical covariates: median daily minimum and maximum price.
Reporting coverage: count of distinct daily price-observation dates.
Arrival quantity: null for the Hugging Face source; not synthesised.

Market identity falls back to a normalised market name because the source schema has no market ID. State and district are incorporated into the composite series identifier. Name changes or aliases require an explicit crosswalk if historical continuity is to be asserted.

## Forecast-window builder

For target month t and lookback L=12:

    X(t) = [features(t-12), ..., features(t-1)]
    y(t) = log(1 + monthly_modal_price(t))

For the current price-only dataset, every month contains seven features: log modal/min/max price and four calendar encodings. Arrival features are added only if actual arrival quantities are supplied in the monthly panel. The builder does not fill a missing monthly price or jump over a missing calendar month.

Training, validation and test datasets are split by target month year. The feature scaler and learned series vocabulary are built using training samples only. Unseen held-out series use embedding index 0 and are cold-start cases.

## PriceLSTM

src/prices/model.py contains a two-layer LSTM encoder and market-series embedding:

- Sequence input: batch × 12 months × feature count (7 when arrivals are unavailable).
- Recurrent encoder: two LSTM layers, default hidden dimension 64.
- Market context: learned embedding for market × commodity × variety × grade series (default 12 dimensions).
- Regression head: concatenate the final temporal state and series embedding, then map to a scalar.
- Output: predicted log1p next-month modal price.

## Training and evaluation

Training uses AdamW and MSE in log-price space. Early stopping and checkpoint selection use validation RMSE after transforming predictions back to the source price unit. The test split is scored only after selecting the checkpoint.

Benchmarks are persistence (last available monthly modal price) and seasonal naive (price from the same calendar month one year earlier).

Metrics are MAE, RMSE, R² and sMAPE. Inspect market/grade-specific errors rather than relying only on pooled metrics.

## Known limitations

- The Hugging Face dataset is a third-party repackaging of AGMARKNET/data.gov.in records.
- No arrival quantity is provided.
- No durable market identifier is listed; market names may change.
- The Parquet schema does not include explicit price units.
- The 2026 data file may be incomplete.
- No real-data accuracy claim is made until download, audit and held-out evaluation are run.
