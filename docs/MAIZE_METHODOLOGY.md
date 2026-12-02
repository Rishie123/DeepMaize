# DeepMaize: maize mandi-price forecasting methodology

## Objective

Forecast the next calendar month's wholesale modal price of maize for an individual mandi, variety and grade in Maharashtra, Madhya Pradesh and Chhattisgarh.

The active task is market-price forecasting, replacing the earlier crop-yield prediction design. Annual crop yield, soil properties and crop-season calendars are not targets or required inputs.

## Source and scope

The primary historical source is the Hugging Face dataset DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026, a third-party annual-Parquet compilation attributed to AGMARKNET/data.gov.in.

The dataset card describes approximately 75.96 million daily records, 26 annual Parquet files and coverage from 2001–2026. It lists State, District, Market, Commodity, Variety, Grade, Arrival_Date, Min_Price, Max_Price, Modal_Price and Commodity_Code.

The source does not list arrivals quantity, a durable market identifier or an explicit price unit. Consequently this primary workflow is price-only. It uses market name plus state/district as the market key and preserves variety and grade. The price unit is provisionally labelled INR/quintal by Agmarknet convention and must be validated against the original resource metadata.

## Prediction unit and target construction

The raw observation is market × commodity × variety × grade × date. For each calendar month, the model target is the median of daily Modal_Price values for the same series. The median is used to reduce sensitivity to isolated daily reporting spikes; it is not a transaction-weighted average.

Minimum and maximum prices are also aggregated as monthly medians and retained as historical price features. The monthly forecast target is a market-reported price statistic, not an executable trade quote or a farmer's realised price.

## Forecast origin and horizon

For a target month t:

    Inputs: t-12, t-11, ..., t-1
    Target: monthly median modal price in t

The forecast is issued after the preceding calendar month is complete. Twelve consecutive monthly observations are required. A missing calendar month breaks the input window; the builder does not skip over the gap or forward-fill a missing target price.

## Features

For the Hugging Face price-only source, each historical monthly time step contains log1p of modal price, log1p of minimum price, log1p of maximum price, sine/cosine encoding of the historical calendar month, and sine/cosine encoding of the forecast target month.

The source has no arrivals quantity. DeepMaize leaves arrival_qty missing and omits arrival-derived features entirely. If a separately licensed arrivals dataset is integrated later, its key, unit and date alignment must be validated before adding those two features.

## Model

A pooled two-layer LSTM encodes the previous 12 monthly observations. Its final hidden state is concatenated with an embedding for the market × commodity × variety × grade × unit series. A regression head predicts log1p of the next month's modal price. Outputs are inverse-transformed to the price scale.

The series embedding vocabulary is fitted on training observations only. Series that first appear in validation/test map to index 0 and are explicit cold-start cases.

## Baselines and evaluation

Compare the neural model against persistence (next month equals the most recent observed modal price) and seasonal naive (next month equals the modal price in the same calendar month one year earlier).

Report MAE, RMSE, R² and sMAPE in the source price unit / percent. Inspect errors by state, market, variety and grade, as well as coverage and reporting-day counts.

## Chronological validation

Default target-year splits:
- Training: through 2019.
- Validation: 2020–2021.
- Test: 2022 onward.

These dates must be checked against actual data coverage. Fit continuous input scalers on training windows only. Select epochs/checkpoints using validation RMSE in price units. Keep test results out of model selection.

## Data-quality checks

- Preserve the resolved Hugging Face commit SHA and hashes for downloaded annual files.
- Inspect commodity labels containing maize; filtering is a case-insensitive name-substring match.
- Check state/district/market spelling changes and potential duplicate market names.
- Keep variety and grade separate; do not pool them without an explicit modelling decision.
- Exclude non-positive modal-price rows.
- If min, modal and max all exist, reject rows violating min ≤ modal ≤ max.
- Do not fabricate arrivals or market IDs.
- Verify price units with the original data.gov.in metadata before publishing INR/quintal metrics.
- Do not interpolate missing monthly prices for the active evaluation.

## Licence and intended use

The Hugging Face repository metadata labels the dataset licence "other". Its card says the original government data are licensed under GODL-India. These are not identical statements about the source and the repackaged dataset. Review the dataset card, original data.gov.in resource and GODL terms before redistribution or commercial use, and preserve both compiler and government-source attribution.

## Limitations

- The source is a third-party republication, not an official government distribution endpoint.
- The latest 2026 file may be incomplete; completed years through 2025 are the default.
- The monthly median of daily modal prices is not a transaction-weighted price.
- Market names are not durable market IDs and may change.
- The dataset does not include arrival quantities.
- The unit is not included in the listed Parquet schema and must be checked.
- No accuracy claim is justified until data are downloaded, audited and tested on the chronological held-out split.
