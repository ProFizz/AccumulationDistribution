from datetime import date

from src.analytics.ad_scoring import classify_oi_buildup
from src.ingestion.fo_pipeline import parse_fo_bhavcopy


def test_parse_fo_bhavcopy(tmp_path):
    csv_file = tmp_path / "fo.csv"
    csv_file.write_text(
        "FinInstrmTp,TckrSymb,OptnTp,StrkPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol\n"
        "STF,RELIANCE,,0,100000,10000,5000\n"
        "STO,RELIANCE,CE,1400,50000,2000,1000\n"
        "STO,RELIANCE,CE,1350,20000,1000,500\n"
        "STO,RELIANCE,PE,1250,75000,5000,1200\n",
        encoding="utf-8",
    )
    df = parse_fo_bhavcopy(csv_file, date(2026, 12, 24))
    assert len(df) == 1
    row = df.iloc[0]
    assert row["symbol"] == "RELIANCE"
    assert row["fut_oi"] == 100000
    assert row["fut_oi_chg"] == 10000
    assert row["pcr_oi"] == 1.07
    assert row["max_call_oi_strike"] == 1400
    assert row["max_put_oi_strike"] == 1250


def test_classify_oi_buildup():
    assert classify_oi_buildup(0.02, 500) == "Long Buildup"
    assert classify_oi_buildup(0.02, -500) == "Short Covering"
    assert classify_oi_buildup(-0.02, 500) == "Short Buildup"
    assert classify_oi_buildup(-0.02, -500) == "Long Unwinding"
    assert classify_oi_buildup(0.02, 0) is None
