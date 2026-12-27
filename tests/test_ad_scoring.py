import numpy as np
import pandas as pd

from src.analytics.ad_scoring import classify_ad_score, compute_ad_scores


def _make_synthetic_df(days: int = 25, bullish: bool = True) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    rows = []
    price = 100.0
    for i, dt in enumerate(dates):
        prev_close = price
        if bullish:
            close = price + 1.0
            high = close + 0.1
            low = price - 0.5
            volume = 1000 + i * 100
            deliv_per = 65.0
        else:
            close = price - 1.0
            high = price + 0.5
            low = close - 0.1
            volume = 1000 + i * 100
            deliv_per = 65.0
        turnover = close * volume
        deliv_qty = volume * (deliv_per / 100.0)
        rows.append(
            {
                "trade_date": dt,
                "symbol": "TESTEQ",
                "series": "EQ",
                "company_name": "Test Corp",
                "industry": "IT",
                "in_nifty500": True,
                "open": prev_close,
                "high": high,
                "low": low,
                "close": close,
                "prev_close": prev_close,
                "volume": volume,
                "turnover": turnover,
                "trades": 100,
                "deliv_qty": deliv_qty,
                "deliv_per": deliv_per,
            }
        )
        price = close
    return pd.DataFrame(rows)


def test_classify_ad_score_bands():
    assert classify_ad_score(80.0) == "Strong Accumulation"
    assert classify_ad_score(60.0) == "Mild Accumulation"
    assert classify_ad_score(50.0) == "Neutral"
    assert classify_ad_score(35.0) == "Mild Distribution"
    assert classify_ad_score(20.0) == "Strong Distribution"
    assert classify_ad_score(np.nan) == "Neutral"


def test_bullish_series_scores_high_accumulation():
    df = _make_synthetic_df(days=25, bullish=True)
    scored = compute_ad_scores(df, windows=(5, 20), primary_window=20)
    last = scored.iloc[-1]
    assert last["clv"] > 0.7
    assert last["cmf_20"] > 0.7
    assert last["dmfr_20"] > 0.7
    assert last["ad_score"] >= 70.0
    assert last["ad_label"] == "Strong Accumulation"


def test_bearish_series_scores_strong_distribution():
    df = _make_synthetic_df(days=25, bullish=False)
    scored = compute_ad_scores(df, windows=(5, 20), primary_window=20)
    last = scored.iloc[-1]
    assert last["clv"] < -0.7
    assert last["cmf_20"] < -0.7
    assert last["dmfr_20"] < -0.7
    assert last["ad_score"] <= 30.0
    assert last["ad_label"] == "Strong Distribution"


def test_zero_range_day_clv_is_zero():
    df = _make_synthetic_df(days=5, bullish=True)
    df.loc[df.index[-1], ["high", "low", "close"]] = 105.0
    scored = compute_ad_scores(df, windows=(5,), primary_window=5)
    assert scored.iloc[-1]["clv"] == 0.0


def test_pocket_pivot_and_absorption_columns_present():
    df = _make_synthetic_df(days=25, bullish=True)
    scored = compute_ad_scores(df, windows=(5, 20), primary_window=20)
    expected = {
        "sma_50",
        "above_sma50",
        "pct_from_high",
        "pocket_pivot",
        "absorption_day",
        "pocket_pivots_5",
        "pocket_pivots_20",
        "absorption_days_5",
        "absorption_days_20",
    }
    assert expected.issubset(scored.columns)
    assert bool(scored.iloc[-1]["above_sma50"]) is True
    assert scored.iloc[-1]["pct_from_high"] <= 0.0


def test_weinstein_stage_and_consec_acc_days():
    df = _make_synthetic_df(days=130, bullish=True)
    scored = compute_ad_scores(df, windows=(5, 20), primary_window=20)
    last = scored.iloc[-1]
    assert last["weinstein_stage"] == "Stage 2 (Markup)"
    assert last["consec_acc_days"] >= 5
    assert "new_acc_5d" in scored.columns
    assert "deliv_above_median" in scored.columns
