import numpy as np
import pandas as pd

from src.analytics.ad_scoring import classify_ad_score

SECTOR_WINDOWS = (5, 20, 60)


def _weighted_avg(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float(values.mean()) if values.notna().any() else np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def compute_sector_summary(
    scored_df: pd.DataFrame,
    windows: tuple[int, ...] = SECTOR_WINDOWS,
    primary_window: int = 20,
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Aggregate stock-level A/D scores into sector-level breadth & delivered-value-weighted scores."""
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    df["industry"] = df["industry"].fillna("Unclassified")
    latest_date = pd.Timestamp(as_of_date) if as_of_date is not None else df["trade_date"].max()

    # Compute rolling delivered value sums per symbol for stable weighting
    df = df.sort_values(["symbol", "trade_date"])
    for w in windows:
        min_p = min(w, max(3, w // 4))
        df[f"dval_sum_{w}"] = (
            df.groupby("symbol")["deliv_value"]
            .transform(lambda s: s.rolling(window=w, min_periods=min_p).sum())
        )

    snap = df[df["trade_date"] == latest_date].copy()
    if snap.empty:
        return pd.DataFrame()

    rows = []
    for industry, grp in snap.groupby("industry"):
        row: dict = {
            "industry": industry,
            "stock_count": int(grp["symbol"].nunique()),
            "avg_deliv_per": round(float(grp["deliv_per"].mean()), 2),
        }
        for w in windows:
            score_col = f"ad_score_{w}"
            weight_col = f"dval_sum_{w}"
            w_score = _weighted_avg(grp[score_col], grp[weight_col])
            row[f"sector_score_{w}"] = round(w_score, 2) if pd.notna(w_score) else np.nan

        p_col = f"ad_score_{primary_window}"
        total = len(grp)
        acc_cnt = int((grp[p_col] >= 55.0).sum())
        strong_acc_cnt = int((grp[p_col] >= 70.0).sum())
        dist_cnt = int((grp[p_col] <= 45.0).sum())
        strong_dist_cnt = int((grp[p_col] <= 30.0).sum())

        pct_acc = (acc_cnt / total) * 100.0 if total else 0.0
        pct_dist = (dist_cnt / total) * 100.0 if total else 0.0

        row["pct_accumulation"] = round(pct_acc, 1)
        row["pct_strong_acc"] = round((strong_acc_cnt / total) * 100.0 if total else 0.0, 1)
        row["pct_distribution"] = round(pct_dist, 1)
        row["pct_strong_dist"] = round((strong_dist_cnt / total) * 100.0 if total else 0.0, 1)
        row["net_breadth"] = round(pct_acc - pct_dist, 1)
        row["rotation_5_20"] = round(row["sector_score_5"] - row["sector_score_20"], 2)
        row["pp_stocks_5d"] = int((grp["pocket_pivots_5"] > 0).sum()) if "pocket_pivots_5" in grp else 0
        row["abs_stocks_5d"] = int((grp["absorption_days_5"] > 0).sum()) if "absorption_days_5" in grp else 0
        row["sector_score"] = row[f"sector_score_{primary_window}"]
        row["sector_label"] = classify_ad_score(row["sector_score"])
        rows.append(row)

    result = pd.DataFrame(rows).sort_values("sector_score", ascending=False).reset_index(drop=True)
    return result


def compute_stock_snapshot(
    scored_df: pd.DataFrame,
    window: int = 20,
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return latest-date stock snapshot formatted for the drill-down table."""
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    df["industry"] = df["industry"].fillna("Unclassified")
    latest_date = pd.Timestamp(as_of_date) if as_of_date is not None else df["trade_date"].max()
    snap = df[df["trade_date"] == latest_date].copy()

    snap["score"] = snap[f"ad_score_{window}"]
    snap["net_ad_days"] = snap[f"net_ad_days_{window}"]
    snap["cmf"] = snap[f"cmf_{window}"]
    snap["dmfr"] = snap[f"dmfr_{window}"]
    snap["label"] = snap["score"].apply(classify_ad_score)
    return snap.sort_values("score", ascending=False).reset_index(drop=True)


def compute_top_watchlist(
    stock_snap: pd.DataFrame,
    sector_summary: pd.DataFrame,
    top_n: int = 30,
    min_turnover_cr: float = 5.0,
    require_above_sma50: bool = True,
    max_pct_from_high: float = -15.0,
    require_positive_rs: bool = True,
) -> pd.DataFrame:
    """Rank top cross-sector watchlist candidates using A/D, sector tailwind, trend, and flow signals."""
    if stock_snap.empty:
        return pd.DataFrame()

    df = stock_snap.copy()
    if not sector_summary.empty and "industry" in sector_summary.columns:
        sec_cols = [c for c in ("industry", "sector_score", "rotation_5_20") if c in sector_summary.columns]
        df = df.merge(sector_summary[sec_cols], on="industry", how="left")
    else:
        df["sector_score"] = np.nan
        df["rotation_5_20"] = np.nan

    # Hard hygiene filters
    if min_turnover_cr > 0 and "turnover" in df.columns:
        df = df[df["turnover"] >= min_turnover_cr * 1e7]
    if require_above_sma50 and "above_sma50" in df.columns:
        df = df[df["above_sma50"] == True]
    if max_pct_from_high is not None and "pct_from_high" in df.columns:
        df = df[df["pct_from_high"] >= max_pct_from_high]
    if require_positive_rs and "mansfield_rs" in df.columns and df["mansfield_rs"].notna().any():
        df = df[df["mansfield_rs"] > 0.0]

    if df.empty:
        return df

    scores: list[float] = []
    signal_tags: list[str] = []

    for _, row in df.iterrows():
        pts = 0.0
        tags: list[str] = []

        ad_sc = float(row.get("score") or 0.0)
        pts += (ad_sc / 100.0) * 30.0
        if ad_sc >= 55.0:
            tags.append(f"AD:{ad_sc:.0f}")

        dmfr = float(row.get("dmfr") or 0.0)
        if dmfr > 0.15:
            pts += 10.0
            tags.append("DMFR+")

        sec_sc = row.get("sector_score")
        if pd.notna(sec_sc) and float(sec_sc) >= 55.0:
            pts += 10.0
            tags.append("Sector↑")

        rot = row.get("rotation_5_20")
        if pd.notna(rot) and float(rot) > 0.0:
            pts += 10.0
            tags.append("Rot+")

        if (row.get("pocket_pivots_5") or 0) > 0:
            pts += 10.0
            tags.append("PP(5D)")
        if (row.get("absorption_days_5") or 0) > 0:
            pts += 5.0
            tags.append("Abs(5D)")

        d_ratio = row.get("deliv_vol_ratio")
        if pd.notna(d_ratio) and float(d_ratio) >= 1.5:
            pts += 5.0
            tags.append(f"Deliv:{float(d_ratio):.1f}x")

        rs = row.get("mansfield_rs")
        if pd.notna(rs) and float(rs) > 2.0:
            pts += 5.0
            tags.append("RS+")

        pct_hi = row.get("pct_from_high")
        if pd.notna(pct_hi) and float(pct_hi) >= -5.0:
            pts += 5.0
            tags.append("NearHigh")

        buildup = row.get("fo_buildup")
        pcr = row.get("pcr_oi")
        if buildup == "Long Buildup" or (pd.notna(pcr) and float(pcr) >= 1.0):
            pts += 5.0
            tags.append(buildup if buildup == "Long Buildup" else f"PCR:{float(pcr):.2f}")

        if (row.get("deal_count_20d") or 0) > 0 or (row.get("insider_sast_buys") or 0) > 0:
            pts += 5.0
            tags.append("Deal/Insider")

        scores.append(round(pts, 1))
        signal_tags.append(" • ".join(tags))

    df["conviction_score"] = scores
    df["signals"] = signal_tags
    return df.sort_values(["conviction_score", "score"], ascending=[False, False]).head(top_n).reset_index(drop=True)
