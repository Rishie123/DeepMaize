# Changelog

## Hugging Face Agmarknet price-data integration

- Added data/market_data/download_hf_maize_prices.py for the annual Parquet dataset DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026.
- The downloader resolves the Hugging Face revision to an immutable commit, discovers available year files, downloads only requested years, caches raw data by commit, scans in Arrow batches and filters maize in Maharashtra, Madhya Pradesh and Chhattisgarh.
- Canonical daily price output retains market, variety, grade, date, minimum/maximum/modal prices and commodity code; source fields and source-year information are retained.
- Updated the monthly panel builder to read Parquet and CSV, accept the source schema, and preserve grade/unit series dimensions.
- Updated the forecasting dataset builder to omit arrival-derived features when no actual arrival quantity exists. The Hugging Face dataset has no arrival column.
- Added Parquet ingestion, source-schema, geography/commodity filtering, no-arrivals and price-panel tests.
- Added PyArrow to environment and CI dependencies.
- Rewrote the main data documentation around the Hugging Face dataset, its schema, missing fields, source attribution, licence ambiguity and reproducibility.

## Previous price pipeline and yield adaptation

- Added the pooled monthly PriceLSTM, chronological time-window builder and persistence/seasonal-naive baselines.
- Retained the original DeepWheat-derived maize yield workflow as legacy research code; it is no longer the active DeepMaize objective.
