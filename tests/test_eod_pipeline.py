from datetime import date

from src.ingestion.eod_pipeline import get_latest_ingested_date, load_cap_bucket_mapping


def test_get_latest_ingested_date_empty_dir(tmp_path):
    assert get_latest_ingested_date(tmp_path) is None
    assert get_latest_ingested_date(tmp_path / "missing") is None


def test_get_latest_ingested_date_finds_max(tmp_path):
    (tmp_path / "eod_20261220.parquet").touch()
    (tmp_path / "eod_20261224.parquet").touch()
    (tmp_path / "eod_20261222.parquet").touch()
    (tmp_path / "ignore_me.parquet").touch()

    assert get_latest_ingested_date(tmp_path) == date(2026, 12, 24)


def test_load_cap_bucket_mapping(tmp_path):
    large = tmp_path / "large.csv"
    large.write_text("Symbol,Industry\nRELIANCE,Oil\n", encoding="utf-8")
    small = tmp_path / "small.csv"
    small.write_text("Symbol,Industry\nSMALL1,IT\nRELIANCE,Oil\n", encoding="utf-8")

    df = load_cap_bucket_mapping({"Large Cap": large, "Small Cap": small})
    mapping = dict(zip(df["symbol"], df["cap_bucket"]))
    assert mapping["RELIANCE"] == "Large Cap"
    assert mapping["SMALL1"] == "Small Cap"
