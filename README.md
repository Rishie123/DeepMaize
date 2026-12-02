# DeepMaize

**Market-level maize price forecasting** for Maharashtra, Madhya Pradesh and Chhattisgarh, India.

DeepMaize predicts the next month's wholesale modal maize price for an individual mandi, variety and grade using the preceding 12 complete monthly observations. The primary historical source is the public Hugging Face dataset DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026, which republishes daily Agmarknet records as annual Parquet files.

The active task is price forecasting, not crop-yield prediction. Legacy yield, weather and soil modules are retained for research history but are not used by this workflow.

## Prediction definition

| Item | Current design |
|---|---|
| Crop | Maize (commodity-name substring filter) |
| Region | Maharashtra, Madhya Pradesh, Chhattisgarh |
| Observation unit | State × district × market × variety × grade × month |
| Raw source | Daily AGMARKNET minimum, maximum and modal market prices |
| Monthly target | Median of daily modal prices within a market-variety-grade month |
| Forecast horizon | One calendar month ahead |
| Lookback | Previous 12 complete consecutive months |
| Model | Pooled two-layer LSTM with a learned market-series embedding |
| Baselines | Last observed month (persistence), same month last year |
| Evaluation | MAE, RMSE, R² and sMAPE in the source price unit |
| Split | Chronological by target month: train ≤ 2019, validation 2020–2021, test ≥ 2022 by default |

This is a wholesale mandi quotation forecast, not a farm-gate, retail, MSP or guaranteed transaction-price forecast.

## 1. Environment

Python 3.10+ is recommended.

~~~bash
git clone https://github.com/Rishie123/DeepMaize.git
cd DeepMaize
git checkout deepmaize-kharif
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

The Hugging Face ingestion uses requests, pyarrow and pandas. Forecasting uses scikit-learn and PyTorch.

## 2. Download and filter the Hugging Face dataset

Dataset page:

https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026

The dataset card describes approximately 75.96 million daily records across 26 annual Parquet files covering 2001–2026. Its listed columns are State, District, Market, Commodity, Variety, Grade, Arrival_Date, Min_Price, Max_Price, Modal_Price and Commodity_Code.

The dataset has no arrival-quantity column and no explicit market-ID field. It contains market names, which are combined with state and district to construct a time-series identity. The pipeline does not invent arrival quantities or market IDs.

First test one year:

~~~bash
python data/market_data/download_hf_maize_prices.py \
  --start-year 2020 \
  --end-year 2020 \
  --states Maharashtra "Madhya Pradesh" Chhattisgarh
~~~

Full historical extraction for completed years:

~~~bash
python data/market_data/download_hf_maize_prices.py \
  --start-year 2001 \
  --end-year 2025 \
  --states Maharashtra "Madhya Pradesh" Chhattisgarh
~~~

The 2026 file is available upstream but may represent an incomplete/current year. Include it explicitly only when needed:

~~~bash
python data/market_data/download_hf_maize_prices.py \
  --start-year 2001 --end-year 2026 \
  --states Maharashtra "Madhya Pradesh" Chhattisgarh
~~~

The downloader resolves the requested Hugging Face revision to an immutable commit, downloads only the annual files requested, caches them beneath data/market_data/hf_mandi/raw/<commit>/, scans each file in Arrow batches, filters the three states and maize rows, and writes:

- data/market_data/hf_mandi/maize_prices.parquet — filtered canonical daily prices.
- data/market_data/hf_mandi/download_metadata.json — resolved commit, filters, counts, per-file SHA-256 hashes and source/licence notes.
- data/market_data/hf_mandi/raw/<commit>/ — cached upstream annual Parquet files.

These data files are git-ignored. Do not commit the 853 MB upstream corpus or filtered raw price observations to GitHub. Run the downloader again to reproduce them.

### Source and licence caveat

The Hugging Face dataset card attributes the original records to AGMARKNET / data.gov.in and states that the original data carries the Government Open Data Licence – India (GODL-India). However, the Hugging Face repository's own metadata labels its licence as "other". The dataset is also a third-party cleaned/repacked version, not an official government-hosted distribution. Review the dataset card, the original data.gov.in resource and the GODL-India terms before redistribution or commercial use. Keep attribution to the dataset compiler and original government provider.

### Price units

The listed Parquet schema has no explicit price-unit column. Agmarknet market-price reporting convention is commonly expressed in rupees per quintal, and the downloader records that as an assumption in price_uom; verify it against the original data.gov.in metadata before interpreting predictions as ₹/quintal. Do not silently convert values.

## 3. Build the monthly market-price panel

~~~bash
python src/prices/prepare_price_panel.py \
  --prices data/market_data/hf_mandi/maize_prices.parquet \
  --output data/processed/maize_market_monthly.csv \
  --commodity maize
~~~

The panel builder reads the downloaded Parquet directly and also accepts CSV input. It maps upstream field names to the internal schema, preserves variety and grade, and produces one row per market × commodity × variety × grade × month.

Aggregation:

- modal_price: median of daily modal prices within the month (forecast target).
- min_price and max_price: median of reported daily minimum and maximum prices.
- reporting_days: number of distinct dates contributing to the monthly aggregation.
- arrival_qty: remains missing for this dataset because the upstream Parquet has no arrivals field.

The data source does not carry a market ID. The panel therefore uses a normalised market name together with state and district as the location key. Review spelling changes and duplicated/renamed markets before treating historical series as continuous.

## 4. Build the forecasting windows

~~~bash
python src/prices/build_price_dataset.py \
  --panel data/processed/maize_market_monthly.csv \
  --output data/datasets/maize_price \
  --window 12 \
  --train-end 2019 \
  --val-end 2021
~~~

For a target month t, the model sees only the 12 months t-12 through t-1. The default Hugging Face workflow has seven features per historical month: log-transformed modal price, minimum price and maximum price, plus sine/cosine encodings for the historical month and forecast month.

If another source supplies actual arrival quantities, the builder adds log-arrivals and an arrival-missing indicator. When the Hugging Face dataset is used alone, those two columns are omitted entirely. No arrivals are fabricated.

A sample is retained only when all 12 preceding calendar months exist for that market-variety-grade series. Missing months are not forward-filled or skipped. The feature scaler is fitted on training windows only. The target is log(1 + modal_price) during model fitting, with predictions transformed back to the source price unit.

Output files: train.npz, val.npz, test.npz, feature_scaler.joblib and metadata.json.

## 5. Train and evaluate

~~~bash
python src/prices/train_price_model.py \
  --dataset data/datasets/maize_price \
  --output experiments/maize_price_lstm \
  --epochs 100 \
  --patience 12 \
  --batch-size 128
~~~

The pooled two-layer LSTM encodes the prior monthly series and concatenates its final temporal representation with a learned embedding for the market × variety × grade series. The validation split selects the best checkpoint using RMSE in the original price unit. The test split is not used for epoch or model selection.

The report compares the LSTM with persistence (last monthly modal price) and seasonal naive (same calendar month one year earlier). Outputs include metrics.json, test_predictions.csv, training_history.csv and price_lstm.pt.

## 6. Tests

~~~bash
python -m compileall -q src data tests
python -m pytest -q
~~~

Tests use small synthetic Parquet fixtures and mocked metadata/download calls. They validate schema mapping, state/maize filtering, Parquet batching, no-arrival handling, monthly aggregation and chronological windows. They do not claim the full 76-million-row upstream dataset has been downloaded or that model accuracy has been validated on real data.

## 7. Research safeguards

- Keep the upstream dataset revision and each downloaded file hash in experiment metadata.
- Review market spelling/name changes; a market name is not a durable government market identifier.
- Keep varieties and grades separate unless a documented aggregation is performed.
- The dataset does not include arrivals. Use an independently sourced, consistently licensed arrival series only after verifying matching market/date/commodity grain.
- Verify the price unit from original data.gov.in metadata before labelling model outputs as ₹/quintal.
- Check unusually low/high prices and source reporting gaps before training.
- A monthly median modal price is not a transaction-weighted price or next-auction quote.
- Do not claim empirical accuracy until the data have been downloaded, audited and evaluated on the chronological test split.

## References

- Hugging Face dataset: https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026
- Original data.gov.in resource: https://data.gov.in/resource/variety-wise-daily-market-prices-data-commodity
- Government Open Data Licence – India: https://www.data.gov.in/Godl
- Hugging Face dataset downloading documentation: https://huggingface.co/docs/hub/datasets-downloading
