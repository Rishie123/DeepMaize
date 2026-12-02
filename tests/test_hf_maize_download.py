"""Tests for the Hugging Face Agmarknet maize-price ingestion."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data.market_data.download_hf_maize_prices import (
    canonicalise_batch,
    download_and_filter,
    scan_year_file,
)
from src.prices.prepare_price_panel import prepare_price_panel


def source_frame():
    """Tiny fixture using the exact upstream column names shown on the dataset card."""
    return pd.DataFrame([
        {
            "State": "Maharashtra", "District": "Nagpur", "Market": "Nagpur APMC",
            "Commodity": "Maize", "Variety": "Yellow", "Grade": "FAQ",
            "Arrival_Date": pd.Timestamp("2020-06-01").date(),
            "Min_Price": 1400.0, "Max_Price": 1800.0, "Modal_Price": 1600.0,
            "Commodity_Code": 2,
        },
        {
            "State": "Maharashtra", "District": "Nagpur", "Market": "Nagpur APMC",
            "Commodity": "Maize", "Variety": "Yellow", "Grade": "FAQ",
            "Arrival_Date": pd.Timestamp("2020-06-15").date(),
            "Min_Price": 1500.0, "Max_Price": 1900.0, "Modal_Price": 1800.0,
            "Commodity_Code": 2,
        },
        {
            "State": "Madhya Pradesh", "District": "Indore", "Market": "Indore APMC",
            "Commodity": "Maize", "Variety": "Hybrid", "Grade": "FAQ",
            "Arrival_Date": pd.Timestamp("2020-06-03").date(),
            "Min_Price": 1450.0, "Max_Price": 1850.0, "Modal_Price": 1650.0,
            "Commodity_Code": 2,
        },
        {
            "State": "Maharashtra", "District": "Nagpur", "Market": "Nagpur APMC",
            "Commodity": "Wheat", "Variety": "Lokwan", "Grade": "FAQ",
            "Arrival_Date": pd.Timestamp("2020-06-03").date(),
            "Min_Price": 1800.0, "Max_Price": 2200.0, "Modal_Price": 2000.0,
            "Commodity_Code": 1,
        },
        {
            "State": "Chhattisgarh", "District": "Raipur", "Market": "Raipur APMC",
            "Commodity": "Maize", "Variety": "Yellow", "Grade": "FAQ",
            "Arrival_Date": pd.Timestamp("2020-06-04").date(),
            "Min_Price": 0.0, "Max_Price": 0.0, "Modal_Price": 0.0,
            "Commodity_Code": 2,
        },
        {
            "State": "Gujarat", "District": "Ahmedabad", "Market": "Ahmedabad APMC",
            "Commodity": "Maize", "Variety": "Yellow", "Grade": "FAQ",
            "Arrival_Date": pd.Timestamp("2020-06-04").date(),
            "Min_Price": 1300.0, "Max_Price": 1700.0, "Modal_Price": 1500.0,
            "Commodity_Code": 2,
        },
    ])


def test_canonicalise_exact_huggingface_schema_filters_states_and_maize():
    batch = source_frame()
    result = canonicalise_batch(
        batch,
        states={"maharashtra", "madhya pradesh", "chhattisgarh"},
        commodity_pattern="maize",
        year=2020,
    )
    assert len(result) == 3  # three valid maize rows in selected states
    assert set(result["state"]) == {"Maharashtra", "Madhya Pradesh"}
    assert set(result["commodity"].str.lower()) == {"maize"}
    assert {"date", "modal_price", "min_price", "max_price", "market"} <= set(result.columns)
    assert result["arrival_qty"].isna().all() if "arrival_qty" in result else True
    assert result["source_year_file"].eq(2020).all()


def test_scan_year_file_reads_in_batches_and_filters(tmp_path: Path):
    path = tmp_path / "mandi_daily_2020.parquet"
    pq.write_table(pa.Table.from_pandas(source_frame(), preserve_index=False), path)
    chunks, stats = scan_year_file(
        path, year=2020,
        states={"maharashtra", "madhya pradesh", "chhattisgarh"},
        commodity_pattern="maize", batch_size=2,
    )
    joined = pd.concat(chunks, ignore_index=True)
    assert stats == {"input_rows": 6, "selected_rows": 3}
    assert len(joined) == 3
    assert joined["modal_price"].gt(0).all()


def test_full_download_uses_pinned_revision_and_writes_filtered_parquet(
    tmp_path: Path, monkeypatch
):
    import data.market_data.download_hf_maize_prices as downloader

    source_path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pandas(source_frame(), preserve_index=False), source_path)
    monkeypatch.setattr(
        downloader, "get_dataset_info",
        lambda *args, **kwargs: {
            "sha": "test-commit",
            "cardData": {"license": "other"},
            "siblings": [{
                "rfilename": "data/mandi_daily_by_year/mandi_daily_2020.parquet"
            }],
        },
    )

    def fake_download(session, repo_id, revision, repo_path, destination, **kwargs):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
        return {
            "path": str(destination), "downloaded": True,
            "bytes": destination.stat().st_size, "sha256": "test",
        }

    monkeypatch.setattr(downloader, "download_file", fake_download)
    metadata = download_and_filter(
        output_dir=tmp_path / "output",
        start_year=2020, end_year=2020,
        states=["Maharashtra", "Madhya Pradesh", "Chhattisgarh"],
        commodity_pattern="maize", batch_size=2,
    )
    output = pd.read_parquet(tmp_path / "output/maize_prices.parquet")
    assert len(output) == 3
    assert metadata["resolved_commit"] == "test-commit"
    assert metadata["arrival_quantity_available"] is False
    assert metadata["filtered_price_rows"] == 3
    assert metadata["dataset_license_label"] == "other"
    assert (tmp_path / "output/download_metadata.json").exists()


def test_price_panel_accepts_canonical_parquet_and_does_not_invent_arrivals(tmp_path: Path):
    input_path = tmp_path / "maize_prices.parquet"
    frame = canonicalise_batch(
        source_frame(),
        states={"maharashtra", "madhya pradesh", "chhattisgarh"},
        commodity_pattern="maize", year=2020,
    )
    frame.to_parquet(input_path, index=False)
    output_path = tmp_path / "monthly.csv"

    panel, metadata = prepare_price_panel(input_path, output_path)

    nagpur = panel.loc[panel["market"].eq("Nagpur APMC")].iloc[0]
    assert len(panel) == 2
    assert np.isclose(nagpur["modal_price"], 1700.0)
    assert pd.isna(nagpur["arrival_qty"])
    assert metadata["source"].startswith("Hugging Face dataset")
    assert metadata["quality"]["unique_market_variety_series"] == 2
    assert output_path.exists()
