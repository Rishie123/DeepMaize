#!/usr/bin/env python3
"""Download and filter the Hugging Face Agmarknet daily-price Parquet files.

Dataset:
  DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026

The dataset is split into one Parquet file per year. This downloader fetches
only the requested years, scans them in Arrow batches, and writes only maize
price records for the requested states to a compact canonical Parquet file.
The upstream annual files stay in data/market_data/hf_mandi/raw/ and are
git-ignored.

The upstream dataset has NO arrival-quantity field. Do not treat it as an
arrivals dataset.

Run from the repository root:
    python data/market_data/download_hf_maize_prices.py \
      --start-year 2001 --end-year 2025 \
      --states Maharashtra "Madhya Pradesh" Chhattisgarh

Then build the monthly panel:
    python src/prices/prepare_price_panel.py \
      --prices data/market_data/hf_mandi/maize_prices.parquet \
      --output data/processed/maize_market_monthly.csv

Dependencies: requests, pandas, pyarrow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

DEFAULT_REPO_ID = "DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026"
DEFAULT_REVISION = "main"
DEFAULT_STATES = ("Maharashtra", "Madhya Pradesh", "Chhattisgarh")
DEFAULT_START_YEAR = 2001
# 2026 is a partial/current year in the source card; default to completed years.
DEFAULT_END_YEAR = 2025
DATA_PREFIX = "data/mandi_daily_by_year/mandi_daily_"
REQUIRED_SOURCE_COLUMNS = {
    "State", "District", "Market", "Commodity", "Variety", "Grade",
    "Arrival_Date", "Min_Price", "Max_Price", "Modal_Price",
}
OUTPUT_SCHEMA = pa.schema([
    pa.field("state", pa.string()),
    pa.field("district", pa.string()),
    pa.field("market", pa.string()),
    pa.field("commodity", pa.string()),
    pa.field("variety", pa.string()),
    pa.field("grade", pa.string()),
    pa.field("date", pa.date32()),
    pa.field("min_price", pa.float64()),
    pa.field("max_price", pa.float64()),
    pa.field("modal_price", pa.float64()),
    pa.field("commodity_code", pa.string()),
    pa.field("price_uom", pa.string()),
    pa.field("source", pa.string()),
    pa.field("source_year_file", pa.int16()),
])


def normalise(value: object) -> str:
    """Case-fold and collapse whitespace for exact state/crop matching."""
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def get_dataset_info(
    session: requests.Session,
    repo_id: str,
    revision: str,
    timeout: int,
) -> dict[str, Any]:
    """Resolve a mutable branch/tag to a fixed Hub commit and list its files."""
    url = f"https://huggingface.co/api/datasets/{repo_id}/revision/{revision}"
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    info = response.json()
    commit = info.get("sha")
    if not commit:
        raise RuntimeError("Hugging Face dataset metadata response did not include a commit SHA")
    return info


def available_year_files(info: dict[str, Any]) -> dict[int, str]:
    """Return year -> repository path for the yearly Parquet files."""
    files: dict[int, str] = {}
    for item in info.get("siblings", []):
        path = item.get("rfilename", "")
        match = re.fullmatch(
            r"data/mandi_daily_by_year/mandi_daily_(\d{4})\.parquet", path
        )
        if match:
            files[int(match.group(1))] = path
    if not files:
        raise RuntimeError(
            "No yearly Parquet files found in dataset repo. "
            "The upstream repository layout may have changed."
        )
    return files


def download_file(
    session: requests.Session,
    repo_id: str,
    revision: str,
    repo_path: str,
    destination: Path,
    *,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    """Download one immutable revision's file, reusing a complete local cache."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {
            "path": str(destination),
            "downloaded": False,
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        }

    url = (
        f"https://huggingface.co/datasets/{repo_id}/resolve/"
        f"{revision}/{repo_path}"
    )
    part_path = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with session.get(url, stream=True, timeout=timeout, allow_redirects=True) as response:
                response.raise_for_status()
                with part_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if not part_path.exists() or part_path.stat().st_size == 0:
                raise RuntimeError(f"Downloaded empty file: {repo_path}")
            part_path.replace(destination)
            return {
                "path": str(destination),
                "downloaded": True,
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "final_url": response.url,
            }
        except (requests.RequestException, OSError, RuntimeError) as exc:
            last_error = exc
            part_path.unlink(missing_ok=True)
            if attempt + 1 < retries:
                delay = min(60, 2 ** (attempt + 1))
                logging.warning("Download failed for %s: %s; retrying in %ss", repo_path, exc, delay)
                time.sleep(delay)
    raise RuntimeError(f"Could not download {repo_path}: {last_error}")


def sha256_file(path: Path) -> str:
    """Compute a content hash for reproducible local cache verification."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonicalise_batch(
    batch: pd.DataFrame,
    *,
    states: set[str],
    commodity_pattern: str,
    year: int,
) -> pd.DataFrame:
    """Filter one Arrow batch and map upstream columns to the model schema."""
    missing = REQUIRED_SOURCE_COLUMNS - set(batch.columns)
    if missing:
        raise ValueError(
            f"Upstream schema is missing {sorted(missing)}; "
            f"available columns: {list(batch.columns)}"
        )

    frame = batch.loc[
        batch["State"].map(normalise).isin(states)
        & batch["Commodity"].map(normalise).str.contains(
            re.escape(normalise(commodity_pattern)), na=False
        )
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=OUTPUT_SCHEMA.names)

    frame["Arrival_Date"] = pd.to_datetime(frame["Arrival_Date"], errors="coerce")
    for column in ("Min_Price", "Max_Price", "Modal_Price"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Arrival_Date", "Modal_Price"])
    frame = frame[frame["Modal_Price"].gt(0)]
    if frame.empty:
        return pd.DataFrame(columns=OUTPUT_SCHEMA.names)

    # The upstream file has no explicit price-unit column. Agmarknet's published
    # modal-price convention is ₹/quintal; preserve this as a documented
    # assumption rather than pretending it came from the Parquet schema.
    output = pd.DataFrame({
        "state": frame["State"].astype("string"),
        "district": frame["District"].astype("string"),
        "market": frame["Market"].astype("string"),
        "commodity": frame["Commodity"].astype("string"),
        "variety": frame["Variety"].astype("string"),
        "grade": frame["Grade"].astype("string"),
        "date": frame["Arrival_Date"].dt.date,
        "min_price": frame["Min_Price"].astype("float64"),
        "max_price": frame["Max_Price"].astype("float64"),
        "modal_price": frame["Modal_Price"].astype("float64"),
        "commodity_code": (
            frame["Commodity_Code"].astype("string")
            if "Commodity_Code" in frame.columns
            else pd.Series(pd.NA, index=frame.index, dtype="string")
        ),
        "price_uom": "INR/quintal (Agmarknet convention; verify upstream)",
        "source": f"Hugging Face dataset: {DEFAULT_REPO_ID}; original source: AGMARKNET/data.gov.in",
        "source_year_file": int(year),
    })
    return output.reset_index(drop=True)


def scan_year_file(
    parquet_path: Path,
    *,
    year: int,
    states: set[str],
    commodity_pattern: str,
    batch_size: int,
) -> tuple[list[pd.DataFrame], dict[str, int]]:
    """Read selected Parquet columns in batches to bound memory usage."""
    parquet_file = pq.ParquetFile(parquet_path)
    available = set(parquet_file.schema_arrow.names)
    missing = REQUIRED_SOURCE_COLUMNS - available
    if missing:
        raise ValueError(
            f"{parquet_path.name} is missing required columns {sorted(missing)}. "
            f"Schema: {sorted(available)}"
        )
    columns = sorted(REQUIRED_SOURCE_COLUMNS | ({"Commodity_Code"} & available))
    chunks: list[pd.DataFrame] = []
    stats = {"input_rows": 0, "selected_rows": 0}
    for batch in parquet_file.iter_batches(
        batch_size=batch_size, columns=columns, use_threads=True
    ):
        source = batch.to_pandas()
        stats["input_rows"] += len(source)
        selected = canonicalise_batch(
            source, states=states, commodity_pattern=commodity_pattern, year=year
        )
        if not selected.empty:
            stats["selected_rows"] += len(selected)
            chunks.append(selected)
    return chunks, stats


def download_and_filter(
    *,
    output_dir: Path,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
    states: list[str] | None = None,
    commodity_pattern: str = "maize",
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    batch_size: int = 250_000,
    timeout: int = 180,
    retries: int = 4,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download selected annual files and produce one filtered Parquet dataset."""
    if start_year > end_year:
        raise ValueError("start-year must be <= end-year")
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    selected_states = states or list(DEFAULT_STATES)
    state_keys = {normalise(state) for state in selected_states}
    if not state_keys:
        raise ValueError("At least one state must be selected")

    client = session or requests.Session()
    client.headers.update({"User-Agent": "DeepMaize/1.0 (research data ingestion)"})
    info = get_dataset_info(client, repo_id, revision, timeout)
    commit = info["sha"]
    files = available_year_files(info)
    missing_years = [year for year in range(start_year, end_year + 1) if year not in files]
    if missing_years:
        raise ValueError(
            f"Dataset does not contain requested years {missing_years}. "
            f"Available years: {min(files)}–{max(files)}"
        )

    # Store cache files under the resolved immutable revision so a later
    # upstream update cannot accidentally reuse stale same-named Parquet files.
    raw_dir = output_dir / "raw" / commit
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "maize_prices.parquet"
    part_output = output_path.with_suffix(".parquet.part")
    part_output.unlink(missing_ok=True)

    yearly_metadata: dict[str, Any] = {}
    total_rows = 0
    total_selected = 0
    writer: pq.ParquetWriter | None = None
    try:
        for year in range(start_year, end_year + 1):
            repo_path = files[year]
            cached_path = raw_dir / Path(repo_path).name
            downloaded = download_file(
                client, repo_id, commit, repo_path, cached_path,
                timeout=timeout, retries=retries,
            )
            chunks, stats = scan_year_file(
                cached_path, year=year, states=state_keys,
                commodity_pattern=commodity_pattern, batch_size=batch_size,
            )
            yearly_metadata[str(year)] = {**downloaded, **stats}
            total_rows += stats["input_rows"]
            total_selected += stats["selected_rows"]
            logging.info(
                "%s: scanned %s rows; retained %s maize rows",
                year, stats["input_rows"], stats["selected_rows"],
            )
            for chunk in chunks:
                table = pa.Table.from_pandas(
                    chunk, schema=OUTPUT_SCHEMA, preserve_index=False, safe=False
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        part_output, OUTPUT_SCHEMA, compression="zstd"
                    )
                writer.write_table(table, row_group_size=100_000)
            # Release each year's batches before starting the next file.
            del chunks
    finally:
        if writer is not None:
            writer.close()

    if total_selected == 0 or not part_output.exists():
        part_output.unlink(missing_ok=True)
        raise RuntimeError(
            "No maize rows were found for the selected states and years. "
            "Check crop labels, state names and selected source years."
        )
    part_output.replace(output_path)

    metadata = {
        "project": "DeepMaize",
        "source": "Hugging Face public dataset",
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_commit": commit,
        "dataset_license_label": info.get("cardData", {}).get("license", "not specified"),
        "dataset_card_license_note": (
            "The dataset card cites original Government Open Data Licence (India), "
            "but the Hugging Face repository metadata labels the dataset license as "
            "'other'. Verify both terms and attribution before reuse."
        ),
        "original_source": "AGMARKNET / data.gov.in, Government of India",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_years": [start_year, end_year],
        "states": selected_states,
        "commodity_filter": commodity_pattern,
        "upstream_total_rows_scanned": int(total_rows),
        "filtered_price_rows": int(total_selected),
        "output_file": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "price_unit": (
            "INR/quintal, based on Agmarknet reporting convention; the Parquet "
            "schema itself has no unit column and this should be cross-checked "
            "against the original data.gov.in resource."
        ),
        "arrival_quantity_available": False,
        "upstream_files": yearly_metadata,
        "schema": OUTPUT_SCHEMA.names,
        "important": [
            "The source is a third-party repackaging of government AGMARKNET records.",
            "There is no arrival quantity column; arrivals must be sourced separately.",
            "The source's 2026 file may be incomplete; completed years are the default.",
            "This filtered file is not committed to Git; rerun this downloader to reproduce it.",
        ],
    }
    metadata_path = output_dir / "download_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--states", nargs="+", default=list(DEFAULT_STATES))
    parser.add_argument("--commodity-pattern", default="maize")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--batch-size", type=int, default=250_000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("data/market_data/hf_mandi"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        metadata = download_and_filter(
            output_dir=args.output_dir,
            start_year=args.start_year,
            end_year=args.end_year,
            states=args.states,
            commodity_pattern=args.commodity_pattern,
            repo_id=args.repo_id,
            revision=args.revision,
            batch_size=args.batch_size,
            timeout=args.timeout,
            retries=args.retries,
        )
    except Exception as exc:
        logging.exception("Hugging Face maize-price download failed: %s", exc)
        return 1
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
