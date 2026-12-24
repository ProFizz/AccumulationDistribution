import pandas as pd

from src.analytics.ad_scoring import attach_relative_strength


def test_attach_relative_strength_positive_for_outperformer():
    dates = pd.date_range("2026-01-01", periods=25, freq="B")
    scored = pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": "OUTPERF",
            "close": [100.0 + i * 2.0 for i in range(25)],
        }
    )
    benchmark = pd.DataFrame(
        {
            "trade_date": dates,
            "benchmark_close": [20000.0] * 25,
        }
    )

    out = attach_relative_strength(scored, benchmark, rs_window=50)
    assert out.iloc[-1]["mansfield_rs"] > 0.0


def test_attach_relative_strength_negative_for_underperformer():
    dates = pd.date_range("2026-01-01", periods=25, freq="B")
    scored = pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": "UNDERPERF",
            "close": [100.0 - i * 1.5 for i in range(25)],
        }
    )
    benchmark = pd.DataFrame(
        {
            "trade_date": dates,
            "benchmark_close": [20000.0] * 25,
        }
    )

    out = attach_relative_strength(scored, benchmark, rs_window=50)
    assert out.iloc[-1]["mansfield_rs"] < 0.0
