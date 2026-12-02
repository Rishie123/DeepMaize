# Agmarknet price data ingestion

## Primary source: Hugging Face annual Parquet dataset

DeepMaize's primary historical source is:

https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026

The dataset card describes approximately 75.96 million daily records from 2001–2026 in 26 annual Parquet files. It attributes the original source to AGMARKNET, Ministry of Agriculture and Farmers Welfare, Government of India, and to the corresponding data.gov.in variety-wise daily market-price resource.

### Actual schema

| Upstream field | DeepMaize canonical field | Meaning |
|---|---|---|
| State | state | State name |
| District | district | District name |
| Market | market | Mandi/market name |
| Commodity | commodity | Commodity label |
| Variety | variety | Variety label |
| Grade | grade | Reported grade |
| Arrival_Date | date | Observation date |
| Min_Price | min_price | Reported daily minimum price |
| Max_Price | max_price | Reported daily maximum price |
| Modal_Price | modal_price | Reported daily modal price |
| Commodity_Code | commodity_code | Upstream commodity code |

There is no arrival quantity field, no market ID field and no explicit price-unit field in the listed schema. This is a price-only source. The code does not infer arrivals or fabricate market identifiers.

## Download

One-year test run:

~~~bash
python data/market_data/download_hf_maize_prices.py \
  --start-year 2020 --end-year 2020 \
  --states Maharashtra "Madhya Pradesh" Chhattisgarh
~~~

Completed historical years:

~~~bash
python data/market_data/download_hf_maize_prices.py \
  --start-year 2001 --end-year 2025 \
  --states Maharashtra "Madhya Pradesh" Chhattisgarh
~~~

Optional 2026 current-year inclusion:

~~~bash
python data/market_data/download_hf_maize_prices.py \
  --start-year 2001 --end-year 2026 \
  --states Maharashtra "Madhya Pradesh" Chhattisgarh
~~~

Options include repo-id, revision, commodity-pattern, batch-size, timeout, retries and output-dir.

The downloader resolves the selected Hugging Face revision to a commit SHA, discovers annual paths from repository metadata, downloads the requested files, caches them by commit, scans Parquet in Arrow batches, filters states and maize locally, and writes a filtered canonical Parquet plus metadata with hashes and row counts.

Output:
- data/market_data/hf_mandi/maize_prices.parquet
- data/market_data/hf_mandi/download_metadata.json
- data/market_data/hf_mandi/raw/<commit>/mandi_daily_<year>.parquet

These files are excluded from Git. The upstream dataset totals roughly 853 MB according to its repository listing; the selected year range determines the actual download size.

## Monthly panel

~~~bash
python src/prices/prepare_price_panel.py \
  --prices data/market_data/hf_mandi/maize_prices.parquet \
  --output data/processed/maize_market_monthly.csv \
  --commodity maize
~~~

Daily modal prices are aggregated to the median by state × district × market name × commodity × variety × grade × calendar month. Minimum and maximum prices are retained as historical features. The panel series key also includes the price unit.

Because the upstream data does not provide a market ID, the implementation combines the normalised market name with state and district. Review historical market-name spelling changes and aliases before assuming continuity.

Because arrivals are absent, arrival_qty remains null. The forecasting-window builder detects that no arrival values are present and omits the two arrival features entirely. If an arrival source is joined later, verify its market, commodity, date and unit compatibility before enabling it.

## Licence and attribution

The Hugging Face dataset page labels its own licence field "other". Its dataset card states that the original data is available under the Government Open Data Licence – India (GODL-India). These are different layers: the original government-source licence and the terms/metadata of a third-party repackaging. Review the dataset card, original data.gov.in record and GODL-India terms before redistribution or commercial use. Preserve attribution to both the original government source and the dataset compiler.

The latest 2026 file may be incomplete. The script defaults to completed years through 2025; request 2026 explicitly if needed.

## Data-quality checklist

- Confirm row counts and date coverage by year/state.
- Inspect distinct maize commodity labels and variants of the string maize.
- Inspect district and market name spelling changes.
- Count missing/non-positive modal prices.
- Check minimum ≤ modal ≤ maximum where all three are present.
- Check duplicate dates per market × commodity × variety × grade.
- Confirm the original price-unit definition before labelling results INR/quintal.
- Do not infer arrivals from price records.
