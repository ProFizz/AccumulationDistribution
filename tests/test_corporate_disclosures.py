import json

from src.analytics.ad_scoring import load_stock_disclosures_from_duckdb
from src.ingestion.corporate_pipeline import parse_pit_json, parse_sast_json, parse_shp_json


def test_parse_pit_json(tmp_path):
    f = tmp_path / "pit.json"
    f.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "symbol": "INFY",
                        "acqName": "PROMOTER A",
                        "personCategory": "Promoter",
                        "tdpTransactionType": "Buy",
                        "acqMode": "Market Purchase",
                        "secAcq": "10,000",
                        "befAcqSharesPer": "1.20",
                        "afterAcqSharesPer": "1.21",
                        "intimDt": "24-Dec-2026",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    df = parse_pit_json(f)
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "INFY"
    assert df.iloc[0]["quantity"] == 10000


def test_parse_sast_json(tmp_path):
    f = tmp_path / "sast.json"
    f.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "symbol": "TCS",
                        "acquirerName": "FUND X",
                        "acquisitionMode": "Open Market",
                        "noOfShareAcq": "50,000",
                        "totAcqSharePer": "0.15",
                        "totAfterAcqSharePer": "5.15",
                        "reg29Date": "24-Dec-2026",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    df = parse_sast_json(f)
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "TCS"
    assert df.iloc[0]["total_pct_after"] == 5.15


def test_parse_shp_json(tmp_path):
    f = tmp_path / "shp.json"
    f.write_text(
        json.dumps(
            [
                {
                    "date": "30-Sep-2026",
                    "pr_and_prgrp": "52.40",
                    "publicVal": "47.60",
                    "employeeTrusts": "0.00",
                }
            ]
        ),
        encoding="utf-8",
    )
    df = parse_shp_json(f, "TCS")
    assert len(df) == 1
    assert df.iloc[0]["promoter_pct"] == 52.40


def test_load_stock_disclosures_returns_tuple_when_missing_db(tmp_path):
    pit_df, sast_df = load_stock_disclosures_from_duckdb("TCS", db_path=tmp_path / "none.duckdb")
    assert pit_df.empty
    assert sast_df.empty
