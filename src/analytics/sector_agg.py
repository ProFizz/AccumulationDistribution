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
        if "weinstein_stage" in grp and grp["weinstein_stage"].notna().any():
            stage2_cnt = int((grp["weinstein_stage"] == "Stage 2 (Markup)").sum())
            row["pct_stage2"] = round((stage2_cnt / total) * 100.0 if total else 0.0, 1)
        else:
            row["pct_stage2"] = np.nan
        row["avg_rs"] = (
            round(float(grp["mansfield_rs"].mean()), 2)
            if "mansfield_rs" in grp and grp["mansfield_rs"].notna().any()
            else np.nan
        )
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
    snap["net_ad_flow_cr"] = (
        snap[f"net_ad_flow_cr_{window}"] if f"net_ad_flow_cr_{window}" in snap.columns else 0.0
    )
    snap["label"] = snap["score"].apply(classify_ad_score)
    return snap.sort_values("score", ascending=False).reset_index(drop=True)


def compute_top_watchlist(
    stock_snap: pd.DataFrame,
    sector_summary: pd.DataFrame,
    top_n: int = 30,
    min_turnover_cr: float = 5.0,
    min_net_flow_cr: float = 0.0,
    require_above_sma50: bool = True,
    max_pct_from_high: float = -15.0,
    require_positive_rs: bool = True,
) -> pd.DataFrame:
    """Rank top cross-sector watchlist candidates using A/D, ₹ flow, sector tailwind, trend, and F&O signals."""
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
    if min_net_flow_cr > 0 and "net_ad_flow_cr" in df.columns:
        df = df[df["net_ad_flow_cr"] >= min_net_flow_cr]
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
        pts += (ad_sc / 100.0) * 28.0
        if ad_sc >= 55.0:
            tags.append(f"AD:{ad_sc:.0f}")

        dmfr = float(row.get("dmfr") or 0.0)
        if dmfr > 0.15:
            pts += 8.0
            tags.append("DMFR+")

        # Log-scaled institutional ₹ flow bonus (rewards large ₹ Cr without letting mega-caps dominate)
        net_cr = float(row.get("net_ad_flow_cr") or 0.0)
        if net_cr > 0:
            pts += min(8.0, float(np.log10(1.0 + net_cr) * 3.0))
            if net_cr >= 25.0:
                tags.append(f"₹{net_cr:.0f}Cr")

        sec_sc = row.get("sector_score")
        if pd.notna(sec_sc) and float(sec_sc) >= 55.0:
            pts += 10.0
            tags.append("Sector↑")

        rot = row.get("rotation_5_20")
        if pd.notna(rot) and float(rot) > 0.0:
            pts += 8.0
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
            pts += 4.0
            tags.append(buildup if buildup == "Long Buildup" else f"PCR:{float(pcr):.2f}")

        if (row.get("deal_count_20d") or 0) > 0 or (row.get("insider_sast_buys") or 0) > 0:
            pts += 4.0
            tags.append("Deal/Insider")

        scores.append(round(pts, 1))
        signal_tags.append(" • ".join(tags))

    df["conviction_score"] = scores
    df["signals"] = signal_tags
    return df.sort_values(["conviction_score", "score"], ascending=[False, False]).head(top_n).reset_index(drop=True)


def compute_breadth_history(
    scored_df: pd.DataFrame,
    window: int = 20,
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute daily Accumulation Universe size (% & count) overall and by Cap tier up to as_of_date."""
    if scored_df.empty:
        return pd.DataFrame()

    score_col = f"ad_score_{window}"
    if score_col not in scored_df.columns:
        return pd.DataFrame()

    df = scored_df.copy()
    if as_of_date is not None:
        df = df[df["trade_date"] <= pd.Timestamp(as_of_date)]
    if df.empty:
        return pd.DataFrame()

    df["in_acc"] = df[score_col] >= 55.0
    daily = (
        df.groupby("trade_date", as_index=False)
        .agg(
            total_stocks=("symbol", "nunique"),
            acc_count=("in_acc", "sum"),
        )
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    daily["acc_pct"] = ((daily["acc_count"] / daily["total_stocks"].replace(0, np.nan)) * 100.0).round(1)
    daily["dod_change"] = daily["acc_count"].diff(1)
    daily["wow_change"] = daily["acc_count"].diff(5)

    if "cap_bucket" in df.columns:
        cap_piv = (
            df.groupby(["trade_date", "cap_bucket"])["in_acc"]
            .mean()
            .mul(100.0)
            .round(1)
            .unstack(fill_value=np.nan)
            .reset_index()
        )
        daily = daily.merge(cap_piv, on="trade_date", how="left")

    return daily


def compute_accumulation_monitor(
    scored_df: pd.DataFrame,
    window: int = 20,
    as_of_date: pd.Timestamp | None = None,
) -> dict:
    """Compute Accumulation Monitor summary: Hero DoD/WoW, Cap & Sector ₹ Cr flows, and Strength tiers."""
    if scored_df.empty:
        return {}

    score_col = f"ad_score_{window}"
    if score_col not in scored_df.columns:
        return {}

    df = scored_df.copy()
    if as_of_date is not None:
        df = df[df["trade_date"] <= pd.Timestamp(as_of_date)]
    if df.empty:
        return {}

    dates = sorted(df["trade_date"].unique())
    curr_dt = dates[-1]
    prev_dt = dates[-2] if len(dates) >= 2 else None

    df["industry"] = df["industry"].fillna("Unclassified")
    if "cap_bucket" not in df.columns:
        df["cap_bucket"] = "Other"
    if "latest_deliv_cr" not in df.columns:
        df["latest_deliv_cr"] = 0.0

    curr_acc = df[(df["trade_date"] == curr_dt) & (df[score_col] >= 55.0)].copy()
    prev_acc = (
        df[(df["trade_date"] == prev_dt) & (df[score_col] >= 55.0)].copy()
        if prev_dt is not None
        else pd.DataFrame(columns=df.columns)
    )

    total_acc = int(curr_acc["symbol"].nunique())
    prev_total = int(prev_acc["symbol"].nunique()) if prev_dt is not None else 0
    dod_diff = total_acc - prev_total if prev_dt is not None else 0
    dod_pct = round((dod_diff / prev_total) * 100.0, 1) if prev_total else 0.0

    # Cap-tier breakdown (counts + % of total + T-1 vs T ₹ Crores)
    cap_rows = []
    for cap in ("Large Cap", "Mid Cap", "Small Cap", "Micro Cap", "Other"):
        c_sub = curr_acc[curr_acc["cap_bucket"] == cap]
        p_sub = prev_acc[prev_acc["cap_bucket"] == cap]
        cnt = int(c_sub["symbol"].nunique())
        if cnt == 0 and len(p_sub) == 0 and cap == "Other":
            continue
        curr_cr = round(float(c_sub["latest_deliv_cr"].sum()), 2)
        prev_cr = round(float(p_sub["latest_deliv_cr"].sum()), 2)
        cap_rows.append(
            {
                "segment": cap,
                "count": cnt,
                "pct_of_total": round((cnt / total_acc) * 100.0, 1) if total_acc else 0.0,
                "prev_cr": prev_cr,
                "curr_cr": curr_cr,
                "diff_cr": round(curr_cr - prev_cr, 2),
            }
        )
    cap_df = pd.DataFrame(cap_rows)

    # Sectoral breakdown (counts + % of total + T-1 vs T ₹ Crores)
    all_sectors = sorted(set(curr_acc["industry"]).union(set(prev_acc["industry"])))
    sec_rows = []
    for sec in all_sectors:
        c_sub = curr_acc[curr_acc["industry"] == sec]
        p_sub = prev_acc[prev_acc["industry"] == sec]
        cnt = int(c_sub["symbol"].nunique())
        curr_cr = round(float(c_sub["latest_deliv_cr"].sum()), 2)
        prev_cr = round(float(p_sub["latest_deliv_cr"].sum()), 2)
        sec_rows.append(
            {
                "sector": sec,
                "count": cnt,
                "pct_of_total": round((cnt / total_acc) * 100.0, 1) if total_acc else 0.0,
                "prev_cr": prev_cr,
                "curr_cr": curr_cr,
                "diff_cr": round(curr_cr - prev_cr, 2),
            }
        )
    sector_flow_df = (
        pd.DataFrame(sec_rows).sort_values(["count", "curr_cr"], ascending=[False, False]).reset_index(drop=True)
        if sec_rows
        else pd.DataFrame()
    )

    # 4 Accumulation Strength tiers
    tiers = [
        ("Strongest (>=80)", curr_acc[curr_acc[score_col] >= 80.0]),
        ("Strong (70-80)", curr_acc[(curr_acc[score_col] >= 70.0) & (curr_acc[score_col] < 80.0)]),
        ("Good (60-70)", curr_acc[(curr_acc[score_col] >= 60.0) & (curr_acc[score_col] < 70.0)]),
        ("Decent (55-60)", curr_acc[(curr_acc[score_col] >= 55.0) & (curr_acc[score_col] < 60.0)]),
    ]
    strength_rows = []
    for label, sub in tiers:
        cnt = int(sub["symbol"].nunique())
        strength_rows.append(
            {
                "tier": label,
                "count": cnt,
                "pct_of_total": round((cnt / total_acc) * 100.0, 1) if total_acc else 0.0,
                "deliv_cr": round(float(sub["latest_deliv_cr"].sum()), 2),
            }
        )
    strength_df = pd.DataFrame(strength_rows)

    return {
        "curr_date": pd.Timestamp(curr_dt),
        "prev_date": pd.Timestamp(prev_dt) if prev_dt is not None else None,
        "total_acc": total_acc,
        "prev_total": prev_total,
        "dod_diff": dod_diff,
        "dod_pct": dod_pct,
        "cap_df": cap_df,
        "sector_flow_df": sector_flow_df,
        "strength_df": strength_df,
    }
