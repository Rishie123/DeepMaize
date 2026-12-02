# DeepMaize price pipeline data dictionary

## 1. Source dataset

Primary source: DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026 on Hugging Face. The dataset card identifies annual Parquet files from 2001 to 2026 and attributes the original records to AGMARKNET/data.gov.in.

| Upstream field | Type shown on dataset page | Description |
|---|---|---|
| State | string | State |
| District | string | District |
| Market | string | Wholesale market / mandi |
| Commodity | string | Commodity name |
| Variety | string | Commodity variety |
| Grade | string | Reported grade |
| Arrival_Date | date32 | Price observation date |
| Min_Price | float64 | Daily minimum market price |
| Max_Price | float64 | Daily maximum market price |
| Modal_Price | float64 | Daily modal market price |
| Commodity_Code | int64 | Commodity code |

The source does not expose an arrival-quantity field, a durable Market_ID or a price-unit column in the listed schema. Do not mistake Arrival_Date for arrival quantity.

## 2. Filtered canonical daily Parquet

Created by data/market_data/download_hf_maize_prices.py:

| Field | Meaning |
|---|---|
| state, district, market | Geographic labels |
| commodity, variety, grade | Product dimensions |
| date | Daily source observation date |
| min_price, max_price, modal_price | Numeric daily price observations |
| commodity_code | Original source commodity code, retained as a string |
| price_uom | Agmarknet INR/quintal convention recorded as an assumption; verify with original source metadata |
| source | Original/provider attribution |
| source_year_file | Annual upstream file from which the row was read |

The downloader stores selected state/crop records only. It resolves a Hugging Face branch/tag to a commit SHA and records selected annual file hashes in download_metadata.json.

## 3. Monthly panel

One row per series_id × period, with period the first day of the calendar month.

The series identity comprises state, district, market key/name, commodity, variety, grade and price unit. Market ID is absent from the upstream dataset, so MARKET_KEY falls back to a normalised market name; state and district are also included in the composite series_id.

| Field | Meaning |
|---|---|
| state | State name |
| district | District name |
| MARKET_KEY | Normalised market name key when no market ID exists |
| market | Market label |
| commodity | Commodity label |
| variety | Variety label |
| grade | Grade label |
| period | Month start date |
| series_id | Composite market × commodity × variety × grade × unit key |
| modal_price | Median of daily modal prices; monthly target |
| min_price | Median of daily minimum prices |
| max_price | Median of daily maximum prices |
| reporting_days | Distinct source dates contributing to the price aggregation |
| daily_price_rows | Number of price records contributing to the monthly aggregation |
| arrival_qty | Missing for the primary Hugging Face source; not fabricated |
| price_uom | Unit assumption carried forward from the filtered source |

## 4. Forecast features

When arrivals are not supplied (the default Hugging Face dataset), each of the 12 historical months contains seven numeric features:

| Feature | Definition |
|---|---|
| log_modal_price | log(1 + monthly median modal price) |
| log_min_price | log(1 + monthly median minimum price) |
| log_max_price | log(1 + monthly median maximum price) |
| history_month_sin | Sine encoding of historical calendar month |
| history_month_cos | Cosine encoding of historical calendar month |
| forecast_month_sin | Sine encoding of known target month |
| forecast_month_cos | Cosine encoding of known target month |

If a separately sourced arrival quantity series is joined and has valid observations, two additional historical features are enabled: log_arrival_qty and arrival_missing. The current source does not support either.

The target is log(1 + modal_price) for optimisation and is inverse-transformed before evaluation. Input features are standardised with a scaler fitted on training windows only.

## 5. Prepared model splits

The builder writes train.npz, val.npz and test.npz.

| Array | Meaning |
|---|---|
| X | Standardised sequence, samples × lookback × feature count (7 without arrivals) |
| y_log | log(1 + target modal price) |
| y_price | Target modal price in source units |
| last_price | Last historical monthly modal price |
| seasonal_naive_price | Price 12 months earlier (with 12-month lookback) |
| series_index | Training-only learned market-series embedding index |
| period | Forecast target month |
| series_id | Composite time-series key |
| state, district, market | Location labels |
| variety, grade | Product labels |

Unseen market series in validation/test map to embedding index 0 (unknown/cold start). The training vocabulary is not fitted using held-out series.

## 6. Licence and units

Hugging Face repository metadata labels the licence "other"; the dataset card says the original government data is under GODL-India. Verify the current dataset card and original data.gov.in/GODL terms. Price unit is not represented in the Parquet feature list; DeepMaize records the usual Agmarknet INR/quintal convention as a provisional assumption. Validate before reporting predictions with a currency/unit label.
