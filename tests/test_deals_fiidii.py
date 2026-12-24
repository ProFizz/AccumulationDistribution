import json

from src.ingestion.deals_fiidii_pipeline import parse_deals_csv, parse_fiidii_json


def test_parse_deals_csv(tmp_path):
    csv_file = tmp_path / "bulk.csv"
    csv_file.write_text(
        "Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price\n"
        "24-DEC-2026,TCS,Tata Consultancy,ALPHA FUND,BUY,\"1,00,000\",\"4,100.50\"\n",
        encoding="utf-8",
    )
    df = parse_deals_csv(csv_file, deal_kind="BULK")
    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "TCS"
    assert df.iloc[0]["deal_type"] == "BUY"
    assert df.iloc[0]["quantity"] == 100000
    assert df.iloc[0]["deal_kind"] == "BULK"


def test_parse_fiidii_json(tmp_path):
    json_file = tmp_path / "fiidii.json"
    payload = [
        {
            "category": "DII",
            "date": "24-Dec-2026",
            "buyValue": "12,500.50",
            "sellValue": "10,000.00",
            "netValue": "2,500.50",
        },
        {
            "category": "FII/FPI",
            "date": "24-Dec-2026",
            "buyValue": "8,000.00",
            "sellValue": "9,500.00",
            "netValue": "-1,500.00",
        },
    ]
    json_file.write_text(json.dumps(payload), encoding="utf-8")
    df = parse_fiidii_json(json_file)
    assert len(df) == 2
    assert df.loc[df["category"] == "DII", "net_value_cr"].iloc[0] == 2500.50
    assert df.loc[df["category"] == "FII/FPI", "net_value_cr"].iloc[0] == -1500.00
