from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from config.settings import DEFAULT_SERIES, DUCKDB_PATH, ROLLING_WINDOWS

DEFAULT_WEIGHTS = {
    "oneil": 0.30,
    "cmf": 0.30,
    "dmfr": 0.40,
}

AD_LABELS = (
    (70.0, "Strong Accumulation"),
    (55.0, "Mild Accumulation"),
    (45.0, "Neutral"),
    (30.0, "Mild Distribution"),
)


def load_eod_from_duckdb(
    db_path: Path = DUCKDB_PATH,
    series: str | None = DEFAULT_SERIES,
    nifty500_only: bool = False,
    total_market_only: bool = False,
) -> pd.DataFrame:
    """Load EOD data from DuckDB sorted by symbol and trade_date."""
    clauses = []
    if series:
        clauses.append(f"series = '{series}'")
    if nifty500_only:
        clauses.append("in_nifty500 = TRUE")
    elif total_market_only:
        clauses.append("in_total_market = TRUE")
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    query = f"""
        SELECT *
        FROM eod_data
        {where_sql}
        ORDER BY symbol, trade_date
    """
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute(query).df()


def load_benchmark_from_duckdb(
    index_name: str = "Nifty 50",
    db_path: Path = DUCKDB_PATH,
) -> pd.DataFrame:
    """Load daily closing values for a benchmark index (default: Nifty 50)."""
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            return con.execute(
                """
                SELECT trade_date, close AS benchmark_close, pct_change AS benchmark_pct
                FROM index_data
                WHERE LOWER(index_name) = LOWER(?)
                ORDER BY trade_date
                """,
                [index_name],
            ).df()
    except duckdb.CatalogException:
        return pd.DataFrame()


def attach_relative_strength(
    scored_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    rs_window: int = 50,
) -> pd.DataFrame:
    """Compute Mansfield Relative Strength (%) vs benchmark index."""
    if scored_df.empty or benchmark_df.empty:
        out = scored_df.copy()
        out["mansfield_rs"] = np.nan
        return out

    merged = scored_df.merge(
        benchmark_df[["trade_date", "benchmark_close"]].drop_duplicates("trade_date"),
        on="trade_date",
        how="left",
    )
    merged = merged.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    rs_ratio = merged["close"] / merged["benchmark_close"].replace(0, np.nan)
    rs_sma = rs_ratio.groupby(merged["symbol"]).transform(
        lambda s: s.rolling(window=rs_window, min_periods=min(rs_window, 20)).mean()
    )
    merged["mansfield_rs"] = (((rs_ratio / rs_sma.replace(0, np.nan)) - 1.0) * 100.0).round(2)
    prev_rs_5 = merged.groupby("symbol")["mansfield_rs"].shift(5)
    merged["rs_crossed_zero_5d"] = (merged["mansfield_rs"] > 0.0) & (prev_rs_5 <= 0.0)
    return merged


def load_deals_summary_from_duckdb(
    as_of_date: pd.Timestamp | None = None,
    lookback_days: int = 20,
    db_path: Path = DUCKDB_PATH,
) -> pd.DataFrame:
    """Aggregate Bulk/Block deals per symbol over the recent lookback window."""
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            df = con.execute("SELECT * FROM deals_data").df()
    except duckdb.CatalogException:
        return pd.DataFrame()

    if df.empty:
        return df

    end_dt = pd.Timestamp(as_of_date) if as_of_date is not None else df["deal_date"].max()
    start_dt = end_dt - pd.Timedelta(days=lookback_days * 2)
    recent = df[(df["deal_date"] >= start_dt) & (df["deal_date"] <= end_dt)].copy()
    if recent.empty:
        return pd.DataFrame()

    recent["signed_qty"] = np.where(recent["deal_type"] == "BUY", recent["quantity"], -recent["quantity"])
    summary = (
        recent.groupby("symbol", as_index=False)
        .agg(
            deal_count_20d=("deal_date", "count"),
            net_deal_qty_20d=("signed_qty", "sum"),
        )
    )
    return summary


def load_stock_deals_from_duckdb(
    symbol: str,
    db_path: Path = DUCKDB_PATH,
) -> pd.DataFrame:
    """Load recent Bulk/Block deals for a single symbol."""
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            return con.execute(
                """
                SELECT deal_date, deal_kind, deal_type, client_name, quantity, price
                FROM deals_data
                WHERE symbol = ?
                ORDER BY deal_date DESC
                LIMIT 20
                """,
                [symbol],
            ).df()
    except duckdb.CatalogException:
        return pd.DataFrame()


def load_fiidii_summary_from_duckdb(db_path: Path = DUCKDB_PATH) -> dict:
    """Return latest and 5D/20D net FII & DII cash flows (Rs Cr)."""
    if not db_path.exists():
        return {}
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            df = con.execute("SELECT * FROM fiidii_data ORDER BY trade_date DESC").df()
    except duckdb.CatalogException:
        return {}

    if df.empty:
        return {}

    latest_dt = df["trade_date"].max()
    latest = df[df["trade_date"] == latest_dt]
    fii_latest = latest.loc[latest["category"].str.contains("FII|FPI", case=False, na=False), "net_value_cr"].sum()
    dii_latest = latest.loc[latest["category"].str.contains("DII", case=False, na=False), "net_value_cr"].sum()

    return {
        "date": latest_dt,
        "fii_net_cr": float(fii_latest),
        "dii_net_cr": float(dii_latest),
    }


def load_insider_summary_from_duckdb(db_path: Path = DUCKDB_PATH) -> pd.DataFrame:
    """Count recent Insider (PIT) and SAST buys per symbol."""
    if not db_path.exists():
        return pd.DataFrame()

    counts: dict[str, int] = {}
    with duckdb.connect(str(db_path), read_only=True) as con:
        for view, col in (("pit_data", "tx_type"), ("sast_data", "tx_type")):
            try:
                df = con.execute(
                    f"""
                    SELECT symbol, COUNT(*) AS cnt
                    FROM {view}
                    WHERE LOWER({col}) LIKE '%buy%' OR LOWER({col}) LIKE '%acq%'
                    GROUP BY symbol
                    """
                ).df()
                for _, r in df.iterrows():
                    sym = str(r["symbol"]).strip()
                    counts[sym] = counts.get(sym, 0) + int(r["cnt"])
            except duckdb.CatalogException:
                continue

    if not counts:
        return pd.DataFrame()
    return pd.DataFrame(
        [{"symbol": k, "insider_sast_buys": v} for k, v in counts.items()]
    )


def load_stock_disclosures_from_duckdb(
    symbol: str,
    db_path: Path = DUCKDB_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return recent PIT and SAST filings for a single symbol."""
    pit_df = pd.DataFrame()
    sast_df = pd.DataFrame()
    if not db_path.exists():
        return pit_df, sast_df

    with duckdb.connect(str(db_path), read_only=True) as con:
        try:
            pit_df = con.execute(
                """
                SELECT intim_date, acq_name, person_category, tx_type, acq_mode, quantity, after_pct
                FROM pit_data
                WHERE symbol = ?
                ORDER BY intim_date DESC
                LIMIT 15
                """,
                [symbol],
            ).df()
        except duckdb.CatalogException:
            pass
        try:
            sast_df = con.execute(
                """
                SELECT filing_date, acquirer_name, tx_type, shares_acq, pct_acq, total_pct_after
                FROM sast_data
                WHERE symbol = ?
                ORDER BY filing_date DESC
                LIMIT 15
                """,
                [symbol],
            ).df()
        except duckdb.CatalogException:
            pass

    return pit_df, sast_df


def classify_oi_buildup(daily_ret: float, fut_oi_chg: float) -> str | None:
    """Classify Futures OI + Price action into Long/Short Buildup or Covering/Unwinding."""
    if pd.isna(daily_ret) or pd.isna(fut_oi_chg) or fut_oi_chg == 0:
        return None
    if daily_ret >= 0 and fut_oi_chg > 0:
        return "Long Buildup"
    if daily_ret >= 0 and fut_oi_chg < 0:
        return "Short Covering"
    if daily_ret < 0 and fut_oi_chg > 0:
        return "Short Buildup"
    return "Long Unwinding"


def load_fo_summary_from_duckdb(
    as_of_date: pd.Timestamp | None = None,
    db_path: Path = DUCKDB_PATH,
) -> pd.DataFrame:
    """Load latest-date Futures OI change, Option PCR, and Max Call/Put OI strikes."""
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            if as_of_date is not None:
                df = con.execute(
                    """
                    SELECT symbol, fut_oi_chg, fut_oi_chg_pct, pcr_oi, max_put_oi_strike, max_call_oi_strike
                    FROM fo_data
                    WHERE trade_date = ?
                    """,
                    [pd.Timestamp(as_of_date)],
                ).df()
                if not df.empty:
                    return df
            return con.execute(
                """
                SELECT symbol, fut_oi_chg, fut_oi_chg_pct, pcr_oi, max_put_oi_strike, max_call_oi_strike
                FROM fo_data
                WHERE trade_date = (SELECT MAX(trade_date) FROM fo_data)
                """
            ).df()
    except duckdb.CatalogException:
        return pd.DataFrame()

    with duckdb.connect(str(db_path), read_only=True) as con:
        try:
            pit_df = con.execute(
                """
                SELECT intim_date, acq_name, person_category, tx_type, acq_mode, quantity, after_pct
                FROM pit_data
                WHERE symbol = ?
                ORDER BY intim_date DESC
                LIMIT 15
                """,
                [symbol],
            ).df()
        except duckdb.CatalogException:
            pass
        try:
            sast_df = con.execute(
                """
                SELECT filing_date, acquirer_name, tx_type, shares_acq, pct_acq, total_pct_after
                FROM sast_data
                WHERE symbol = ?
                ORDER BY filing_date DESC
                LIMIT 15
                """,
                [symbol],
            ).df()
        except duckdb.CatalogException:
            pass

    return pit_df, sast_df


def classify_oi_buildup(daily_ret: float, fut_oi_chg: float) -> str | None:
    """Classify Futures OI + Price action into Long/Short Buildup or Covering/Unwinding."""
    if pd.isna(daily_ret) or pd.isna(fut_oi_chg) or fut_oi_chg == 0:
        return None
    if daily_ret >= 0 and fut_oi_chg > 0:
        return "Long Buildup"
    if daily_ret >= 0 and fut_oi_chg < 0:
        return "Short Covering"
    if daily_ret < 0 and fut_oi_chg > 0:
        return "Short Buildup"
    return "Long Unwinding"


def load_fo_summary_from_duckdb(
    as_of_date: pd.Timestamp | None = None,
    db_path: Path = DUCKDB_PATH,
) -> pd.DataFrame:
    """Load latest-date Futures OI change, Option PCR, and Max Call/Put OI strikes."""
    if not db_path.exists():
        return pd.DataFrame()
    try:
        with duckdb.connect(str(db_path), read_only=True) as con:
            if as_of_date is not None:
                df = con.execute(
                    """
                    SELECT symbol, fut_oi_chg, fut_oi_chg_pct, pcr_oi, max_put_oi_strike, max_call_oi_strike
                    FROM fo_data
                    WHERE trade_date = ?
                    """,
                    [pd.Timestamp(as_of_date)],
                ).df()
                if not df.empty:
                    return df
            return con.execute(
                """
                SELECT symbol, fut_oi_chg, fut_oi_chg_pct, pcr_oi, max_put_oi_strike, max_call_oi_strike
                FROM fo_data
                WHERE trade_date = (SELECT MAX(trade_date) FROM fo_data)
                """
            ).df()
    except duckdb.CatalogException:
        return pd.DataFrame()


def classify_ad_score(score: float) -> str:
    """Map a 0-100 composite A/D score into a qualitative label."""
    if pd.isna(score):
        return "Neutral"
    if score >= 70.0:
        return "Strong Accumulation"
    if score >= 55.0:
        return "Mild Accumulation"
    if score > 45.0:
        return "Neutral"
    if score > 30.0:
        return "Mild Distribution"
    return "Strong Distribution"


def _compute_symbol_metrics(group: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame:
    g = group.sort_values("trade_date").copy()

    # Daily price/volume comparisons (O'Neil / IBD style)
    g["prev_volume"] = g["volume"].shift(1)
    higher_vol = g["volume"] > g["prev_volume"]
    g["acc_day"] = ((g["close"] > g["prev_close"]) & higher_vol).astype("int8")
    g["dist_day"] = ((g["close"] < g["prev_close"]) & higher_vol).astype("int8")

    # Closing Location Value (CLV) in [-1, 1]
    hl_range = g["high"] - g["low"]
    raw_clv = ((g["close"] - g["low"]) - (g["high"] - g["close"])) / hl_range.replace(0, np.nan)
    g["clv"] = raw_clv.fillna(0.0).clip(-1.0, 1.0)

    # Chaikin Money Flow Volume & cumulative A/D Line
    g["mfv"] = g["clv"] * g["volume"]
    g["adl"] = g["mfv"].cumsum()

    # India-specific Delivery-Adjusted Flow
    deliv_pct_factor = (g["deliv_per"].clip(0.0, 100.0) / 100.0).fillna(0.0)
    g["deliv_value"] = np.where(
        g["turnover"].notna(),
        g["turnover"] * deliv_pct_factor,
        g["deliv_qty"].fillna(0.0) * g["close"],
    )
    g["deliv_flow"] = g["clv"] * g["deliv_value"]
    g["latest_deliv_cr"] = (g["deliv_value"] / 1e7).round(2)

    avg_deliv_20 = g["deliv_qty"].rolling(window=20, min_periods=5).mean()
    g["deliv_vol_ratio"] = g["deliv_qty"] / avg_deliv_20.replace(0, np.nan)

    # Daily return, 50 DMA, 150 DMA (30-week), and rolling high proximity (252D = ~1Y)
    g["daily_ret"] = (g["close"] - g["prev_close"]) / g["prev_close"].replace(0, np.nan)
    g["sma_50"] = g["close"].rolling(window=50, min_periods=20).mean()
    g["above_sma50"] = g["close"] > g["sma_50"]
    g["sma_150"] = g["close"].rolling(window=150, min_periods=100).mean()
    g["sma_150_slope"] = g["sma_150"] - g["sma_150"].shift(20)
    g["pct_from_sma150"] = ((g["close"] / g["sma_150"].replace(0, np.nan)) - 1.0) * 100.0
    rolling_high = g["high"].rolling(window=252, min_periods=20).max()
    g["pct_from_high"] = ((g["close"] / rolling_high.replace(0, np.nan)) - 1.0) * 100.0

    # Stock-relative Delivery % vs own 60D median
    g["deliv_median_60"] = g["deliv_per"].rolling(window=60, min_periods=15).median()
    g["deliv_above_median"] = g["deliv_per"] > g["deliv_median_60"]

    # O'Neil / Morales Pocket Pivot: up day with volume > max down-day volume in prior 10 sessions
    down_vol = np.where(g["close"] < g["prev_close"], g["volume"], 0.0)
    max_down_vol_10 = pd.Series(down_vol, index=g.index).shift(1).rolling(window=10, min_periods=5).max()
    g["pocket_pivot"] = (g["close"] > g["prev_close"]) & (g["volume"] > max_down_vol_10)

    # Wyckoff Absorption: tight price action + strong close (CLV) + high delivery spike
    g["absorption_day"] = (
        (g["daily_ret"].abs() <= 0.015)
        & (g["clv"] >= 0.30)
        & (g["deliv_vol_ratio"] >= 1.5)
        & (g["deliv_per"] >= 55.0)
    )

    g["pocket_pivots_5"] = g["pocket_pivot"].astype("int8").rolling(window=5, min_periods=1).sum()
    g["pocket_pivots_20"] = g["pocket_pivot"].astype("int8").rolling(window=20, min_periods=1).sum()
    g["absorption_days_5"] = g["absorption_day"].astype("int8").rolling(window=5, min_periods=1).sum()
    g["absorption_days_20"] = g["absorption_day"].astype("int8").rolling(window=20, min_periods=1).sum()

    # Rolling metrics across configured windows
    for w in windows:
        min_p = min(w, max(3, w // 4))
        acc_sum = g["acc_day"].rolling(window=w, min_periods=min_p).sum()
        dist_sum = g["dist_day"].rolling(window=w, min_periods=min_p).sum()
        g[f"acc_days_{w}"] = acc_sum
        g[f"dist_days_{w}"] = dist_sum
        g[f"net_ad_days_{w}"] = acc_sum - dist_sum

        vol_sum = g["volume"].rolling(window=w, min_periods=min_p).sum().replace(0, np.nan)
        mfv_sum = g["mfv"].rolling(window=w, min_periods=min_p).sum()
        g[f"cmf_{w}"] = (mfv_sum / vol_sum).fillna(0.0).clip(-1.0, 1.0)

        dval_sum = g["deliv_value"].rolling(window=w, min_periods=min_p).sum().replace(0, np.nan)
        dflow_sum = g["deliv_flow"].rolling(window=w, min_periods=min_p).sum()
        g[f"dmfr_{w}"] = (dflow_sum / dval_sum).fillna(0.0).clip(-1.0, 1.0)
        g[f"net_ad_flow_cr_{w}"] = (dflow_sum / 1e7).round(2)

    return g


def compute_ad_scores(
    df: pd.DataFrame,
    windows: tuple[int, ...] = ROLLING_WINDOWS,
    primary_window: int = 20,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute O'Neil A/D days, CLV/Chaikin, Delivery-Adjusted Flow, and composite 0-100 score."""
    if df.empty:
        return df.copy()
    if primary_window not in windows:
        raise ValueError(f"primary_window ({primary_window}) must be in windows {windows}")

    w_cfg = weights or DEFAULT_WEIGHTS
    total_w = sum(w_cfg.values())
    w_oneil = w_cfg["oneil"] / total_w
    w_cmf = w_cfg["cmf"] / total_w
    w_dmfr = w_cfg["dmfr"] / total_w

    scored = pd.concat(
        (_compute_symbol_metrics(grp, windows) for _, grp in df.groupby("symbol", sort=False)),
        ignore_index=True,
    )

    # Normalize each component to [0, 100]
    for w in windows:
        oneil_norm = (scored[f"net_ad_days_{w}"] / float(w)).clip(-1.0, 1.0)
        oneil_score = (oneil_norm + 1.0) * 50.0
        cmf_score = (scored[f"cmf_{w}"] + 1.0) * 50.0
        dmfr_score = (scored[f"dmfr_{w}"] + 1.0) * 50.0

        scored[f"ad_score_{w}"] = (
            w_oneil * oneil_score + w_cmf * cmf_score + w_dmfr * dmfr_score
        ).round(2)

    scored["ad_score"] = scored[f"ad_score_{primary_window}"]
    scored["ad_label"] = scored["ad_score"].apply(classify_ad_score)

    # Weinstein Stage 1-4 classification (using 150-day / ~30-week MA & slope)
    def _classify_stage(row: pd.Series) -> str | None:
        sma = row["sma_150"]
        slope = row["sma_150_slope"]
        close = row["close"]
        if pd.isna(sma) or pd.isna(slope) or pd.isna(close):
            return None
        if close > sma and slope > 0:
            return "Stage 2 (Markup)"
        if close < sma and slope < 0:
            return "Stage 4 (Markdown)"
        if close >= sma * 0.95 and slope >= -0.005 * sma:
            return "Stage 1 (Base)"
        return "Stage 3 (Top)"

    scored["weinstein_stage"] = scored.apply(_classify_stage, axis=1)

    # Consecutive accumulation days & newly entering accumulation (flipped in last 5D)
    in_acc = scored["ad_score"] >= 55.0
    streak_group = (~in_acc).groupby(scored["symbol"]).cumsum()
    scored["consec_acc_days"] = (
        in_acc.astype("int32").groupby([scored["symbol"], streak_group]).cumsum()
    )
    prev_in_acc_5 = in_acc.groupby(scored["symbol"]).shift(5).astype("boolean").fillna(False).to_numpy(dtype=bool)
    scored["new_acc_5d"] = in_acc.to_numpy(dtype=bool) & (~prev_in_acc_5)
    return scored
