import pandas as pd

from src.analytics.ad_scoring import compute_ad_scores
from src.analytics.sector_agg import (
    compute_accumulation_monitor,
    compute_breadth_history,
    compute_sector_summary,
    compute_stock_snapshot,
    compute_top_watchlist,
)


def _make_two_sector_df(days: int = 22) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    rows = []
    for sym, industry, bullish in [("BULL1", "IT", True), ("BEAR1", "Metals", False)]:
        price = 100.0
        for i, dt in enumerate(dates):
            prev_close = price
            close = price + (1.0 if bullish else -1.0)
            high = max(close, prev_close) + 0.2
            low = min(close, prev_close) - 0.2
            volume = 1000 + i * 50
            rows.append(
                {
                    "trade_date": dt,
                    "symbol": sym,
                    "series": "EQ",
                    "company_name": f"{sym} Corp",
                    "industry": industry,
                    "in_nifty500": True,
                    "open": prev_close,
                    "high": high,
                    "low": low,
                    "close": close,
                    "prev_close": prev_close,
                    "volume": volume,
                    "turnover": close * volume,
                    "trades": 100,
                    "deliv_qty": volume * 0.6,
                    "deliv_per": 60.0,
                }
            )
            price = close
    return pd.DataFrame(rows)


def test_sector_summary_ranks_accumulation_above_distribution():
    raw = _make_two_sector_df()
    scored = compute_ad_scores(raw, windows=(5, 20, 60), primary_window=20)
    summary = compute_sector_summary(scored, windows=(5, 20, 60), primary_window=20)

    assert len(summary) == 2
    assert summary.iloc[0]["industry"] == "IT"
    assert summary.iloc[0]["pct_accumulation"] == 100.0
    assert "rotation_5_20" in summary.columns
    assert "pp_stocks_5d" in summary.columns
    assert "abs_stocks_5d" in summary.columns
    assert summary.iloc[1]["industry"] == "Metals"
    assert summary.iloc[1]["pct_distribution"] == 100.0


def test_stock_snapshot_has_expected_columns():
    raw = _make_two_sector_df()
    scored = compute_ad_scores(raw, windows=(5, 20, 60), primary_window=20)
    snap = compute_stock_snapshot(scored, window=20)

    assert len(snap) == 2
    assert {"symbol", "industry", "score", "net_ad_days", "cmf", "dmfr", "label"}.issubset(
        snap.columns
    )


def test_compute_top_watchlist_filters_and_ranks():
    raw = _make_two_sector_df()
    scored = compute_ad_scores(raw, windows=(5, 20, 60), primary_window=20)
    summary = compute_sector_summary(scored, windows=(5, 20, 60), primary_window=20)
    snap = compute_stock_snapshot(scored, window=20)
    snap["turnover"] = 10e7  # 10 Cr
    snap["mansfield_rs"] = [3.5, -2.0]

    wl = compute_top_watchlist(snap, summary, top_n=30, min_turnover_cr=5.0)
    assert len(wl) == 1
    assert wl.iloc[0]["symbol"] == "BULL1"
    assert wl.iloc[0]["conviction_score"] > 0
    assert "signals" in wl.columns


def test_compute_breadth_history():
    raw = _make_two_sector_df(days=22)
    raw["cap_bucket"] = raw["symbol"].map({"BULL1": "Large Cap", "BEAR1": "Small Cap"})
    scored = compute_ad_scores(raw, windows=(5, 20), primary_window=20)
    hist = compute_breadth_history(scored, window=20)

    assert len(hist) == 22
    assert {"trade_date", "total_stocks", "acc_count", "acc_pct", "dod_change", "wow_change"}.issubset(
        hist.columns
    )
    assert hist.iloc[-1]["acc_pct"] == 50.0


def test_compute_accumulation_monitor():
    raw = _make_two_sector_df(days=22)
    raw["cap_bucket"] = raw["symbol"].map({"BULL1": "Large Cap", "BEAR1": "Small Cap"})
    scored = compute_ad_scores(raw, windows=(5, 20), primary_window=20)
    mon = compute_accumulation_monitor(scored, window=20)

    assert mon["total_acc"] == 1
    assert not mon["cap_df"].empty
    assert not mon["sector_flow_df"].empty
    assert len(mon["strength_df"]) == 4
    assert mon["cap_df"]["curr_cr"].sum() > 0
