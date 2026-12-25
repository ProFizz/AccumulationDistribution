import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from st_aggrid import AgGrid, GridOptionsBuilder

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEFAULT_SERIES, DUCKDB_PATH
from src.analytics.ad_scoring import (
    attach_relative_strength,
    classify_oi_buildup,
    compute_ad_scores,
    load_benchmark_from_duckdb,
    load_deals_summary_from_duckdb,
    load_eod_from_duckdb,
    load_fiidii_summary_from_duckdb,
    load_fo_summary_from_duckdb,
    load_insider_summary_from_duckdb,
    load_stock_deals_from_duckdb,
    load_stock_disclosures_from_duckdb,
)
from src.ingestion.cloud_sync import ensure_cloud_data
from src.ingestion.corporate_pipeline import fetch_and_cache_shp
from src.ingestion.fo_pipeline import fetch_option_chain_snapshot
from src.analytics.sector_agg import (
    SECTOR_WINDOWS,
    compute_sector_summary,
    compute_stock_snapshot,
    compute_top_watchlist,
)

st.set_page_config(
    page_title="NSE Sector A/D Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner="Loading EOD data & computing A/D scores...")
def load_scored_data(series_filter: str | None, universe_opt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_eod_from_duckdb(
        db_path=DUCKDB_PATH,
        series=series_filter,
        nifty500_only=(universe_opt == "Nifty 500"),
        total_market_only=(universe_opt == "Nifty Total Market (750)"),
    )
    benchmark_df = load_benchmark_from_duckdb("Nifty 50", db_path=DUCKDB_PATH)
    if raw.empty:
        return raw, benchmark_df
    scored = compute_ad_scores(raw, windows=(5, 20, 50, 60), primary_window=20)
    scored = attach_relative_strength(scored, benchmark_df, rs_window=50)
    return scored, benchmark_df


def build_sector_heatmap(summary_df: pd.DataFrame) -> go.Figure:
    xs, ys, zs = [], [], []
    cols = [("5D Score", "sector_score_5"), ("20D Score", "sector_score_20"), ("60D Score", "sector_score_60")]
    for _, row in summary_df.iterrows():
        for label, col in cols:
            xs.append(label)
            ys.append(row["industry"])
            zs.append(float(row[col]) if pd.notna(row[col]) else 50.0)

    fig = go.Figure(
        data=go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            marker=dict(
                symbol="square",
                size=30,
                color=zs,
                colorscale="RdYlGn",
                cmin=20,
                cmax=80,
                showscale=True,
                colorbar=dict(title="Score"),
            ),
            text=[f"{v:.1f}" for v in zs],
            textposition="middle center",
            textfont=dict(color="black", size=11),
            hovertemplate="%{y}<br>%{x}: %{marker.color:.1f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=max(460, len(summary_df) * 34),
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(side="top", fixedrange=True),
        yaxis=dict(autorange="reversed", fixedrange=True),
        title="Sector Delivered-Value-Weighted A/D Score (Click any tile)",
    )
    return fig


def build_sector_rotation_scatter(summary_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        data=go.Scatter(
            x=summary_df["sector_score_20"],
            y=summary_df["rotation_5_20"],
            mode="markers+text",
            text=summary_df["industry"],
            textposition="top center",
            marker=dict(
                size=summary_df["stock_count"].clip(lower=6, upper=40),
                color=summary_df["net_breadth"],
                colorscale="RdYlGn",
                cmin=-50,
                cmax=50,
                showscale=True,
                colorbar=dict(title="Net Breadth %"),
            ),
            hovertemplate=(
                "%{text}<br>20D Score: %{x:.1f}<br>5D-20D Rotation: %{y:+.1f}"
                "<br>Net Breadth: %{marker.color:.1f}%<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=50, line_dash="dash", line_color="gray", opacity=0.6)
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.6)
    fig.update_layout(
        height=max(420, len(summary_df) * 26),
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis_title="20D Sector A/D Score",
        yaxis_title="Rotation Momentum (5D - 20D)",
        title="Sector Rotation Quadrant (Top-Right = Leading, Top-Left = Emerging)",
    )
    return fig


def build_stock_chart(stock_df: pd.DataFrame, symbol: str) -> go.Figure:
    sdf = stock_df.sort_values("trade_date")
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.50, 0.25, 0.25],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=(
            f"{symbol} — Price, 50 DMA & Smart-Money Signals",
            "Volume & Delivery %",
            "Cumulative A/D Line (CLV)",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=sdf["trade_date"],
            open=sdf["open"],
            high=sdf["high"],
            low=sdf["low"],
            close=sdf["close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    if "sma_50" in sdf and sdf["sma_50"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=sdf["trade_date"],
                y=sdf["sma_50"],
                name="50 DMA",
                line=dict(color="#1f77b4", width=1.5, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if "pocket_pivot" in sdf:
        pp_df = sdf[sdf["pocket_pivot"]]
        if not pp_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=pp_df["trade_date"],
                    y=pp_df["low"] * 0.985,
                    mode="markers",
                    name="Pocket Pivot",
                    marker=dict(symbol="triangle-up", size=10, color="#00c853"),
                ),
                row=1,
                col=1,
            )

    if "absorption_day" in sdf:
        abs_df = sdf[sdf["absorption_day"]]
        if not abs_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=abs_df["trade_date"],
                    y=abs_df["high"] * 1.015,
                    mode="markers",
                    name="Wyckoff Absorption",
                    marker=dict(symbol="diamond", size=8, color="#ff9800"),
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Bar(x=sdf["trade_date"], y=sdf["volume"], name="Volume", marker_color="rgba(100,149,237,0.5)"),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sdf["trade_date"],
            y=sdf["deliv_per"],
            name="Delivery %",
            line=dict(color="orange", width=2),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    fig.add_trace(
        go.Scatter(
            x=sdf["trade_date"],
            y=sdf["adl"],
            name="Cumulative A/D",
            line=dict(color="#2ca02c", width=2),
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        height=720,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Delivery %", row=2, col=1, secondary_y=True, range=[0, 100])
    return fig


def _render_clickable_grid(
    df: pd.DataFrame,
    key: str,
    header_tooltips: dict[str, str],
    id_col: str = "Symbol",
    pinned_width: int = 120,
    height: int = 420,
    show_filters: bool = False,
) -> str | None:
    """Render an AgGrid table with no checkboxes where clicking any row returns id_col."""
    grid_df = df.copy()
    for col in grid_df.select_dtypes(include=["float", "float32", "float64"]).columns:
        grid_df[col] = grid_df[col].round(2)

    gb = GridOptionsBuilder.from_dataframe(grid_df)
    gb.configure_default_column(
        resizable=True,
        sortable=True,
        filter=show_filters,
        floatingFilter=show_filters,
        suppressHeaderMenuButton=not show_filters,
        wrapHeaderText=True,
        autoHeaderHeight=True,
        cellStyle={"textAlign": "left"},
        headerClass="ag-left-aligned-header",
    )
    gb.configure_selection(selection_mode="single", use_checkbox=False)
    for col in grid_df.columns:
        col_width = max(95, len(str(col)) * 10 + 36)
        kwargs: dict = {
            "type": [],
            "cellStyle": {"textAlign": "left"},
            "width": col_width,
            "minWidth": col_width,
        }
        if col in header_tooltips:
            kwargs["headerTooltip"] = header_tooltips[col]
        if col == id_col:
            kwargs["pinned"] = "left"
            kwargs["width"] = max(pinned_width, col_width)
            kwargs["minWidth"] = max(pinned_width, col_width)
        gb.configure_column(col, **kwargs)

    resp = AgGrid(
        grid_df,
        gridOptions=gb.build(),
        update_on=["selectionChanged"],
        height=min(height, max(180, 38 * (len(grid_df) + 2))),
        theme="streamlit",
        key=key,
    )
    sel = resp.selected_rows
    if sel is None:
        return None
    if isinstance(sel, pd.DataFrame):
        return str(sel.iloc[0][id_col]) if not sel.empty and id_col in sel.columns else None
    if isinstance(sel, list) and len(sel) > 0 and isinstance(sel[0], dict):
        return str(sel[0].get(id_col)) if sel[0].get(id_col) else None
    return None


def main() -> None:
    st.title("NSE Sector-Wise Accumulation & Distribution Dashboard")

    if not ensure_cloud_data():
        st.error(
            f"DuckDB not found at `{DUCKDB_PATH}` and no GitHub `data` branch snapshot was found. "
            "Run Phase 1 ingestion (`scripts/run_daily.py`) or push your `data` branch first."
        )
        return

    with st.expander("Filters", expanded=True):
        fc1, fc2, fc3, fc4, fc5, fc6 = st.columns([1.4, 0.9, 0.8, 1.0, 1.7, 0.7])
        universe_opt = fc1.selectbox(
            "Universe",
            ["Nifty Total Market (750)", "Nifty 500", "All EQ/BE"],
            index=0,
            help=(
                "Nifty Total Market (750) covers large, mid, small & micro-caps with official NSE "
                "sector tags. Nifty 500 narrows to top 500. All EQ/BE includes ~3,000+ NSE stocks "
                "(unmapped stocks appear under 'Unclassified')."
            ),
        )
        default_turnover_by_universe = {
            "Nifty Total Market (750)": 0.0,
            "Nifty 500": 0.0,
            "All EQ/BE": 5.0,
        }
        if universe_opt != st.session_state.get("last_universe_opt"):
            st.session_state["last_universe_opt"] = universe_opt
            st.session_state["min_turnover_cr"] = default_turnover_by_universe.get(universe_opt, 0.0)

        series_opt = fc2.selectbox(
            "Series",
            ["EQ only", "EQ + BE"],
            index=0,
            help=(
                "EQ: normal equity (intraday + delivery allowed). "
                "BE: Trade-to-Trade surveillance segment where 100% delivery is mandatory."
            ),
        )
        window = fc3.selectbox(
            "Timeframe",
            list(SECTOR_WINDOWS),
            index=1,
            format_func=lambda w: f"{w}D",
            help=(
                "Rolling lookback window for A/D scores, breadth, and stock metrics. "
                "5D = short-term thrust, 20D = swing/institutional footprint, 60D = positional trend."
            ),
        )
        min_turnover_cr = fc4.number_input(
            "Min Turnover (₹ Cr)",
            min_value=0.0,
            step=1.0,
            key="min_turnover_cr",
            help=(
                "Filters out illiquid stocks whose latest daily traded value is below this threshold "
                "(auto-defaults to ₹ 0 Cr for Nifty 500/750 and ₹ 5 Cr for All EQ/BE)."
            ),
        )
        cap_options = ["Large Cap", "Mid Cap", "Small Cap", "Micro Cap", "Other"]
        selected_caps = fc5.multiselect(
            "Cap Category",
            cap_options,
            default=cap_options,
            help=(
                "Official NSE/SEBI market-cap tiers: Large (Nifty 100), Mid (Midcap 150), "
                "Small (Smallcap 250), Micro (Microcap 250), and Other (<750)."
            ),
        )
        fc6.write("")
        if fc6.button("🔄 Refresh", help="Clear cache and re-sync latest data snapshot."):
            ensure_cloud_data(force_refresh=True)
            st.cache_data.clear()
            st.rerun()

    series_filter = DEFAULT_SERIES if series_opt == "EQ only" else None

    scored_df, benchmark_df = load_scored_data(series_filter, universe_opt)
    if scored_df.empty:
        st.warning("No data available for the selected filters.")
        return

    latest_date = scored_df["trade_date"].max()
    stock_snap = compute_stock_snapshot(scored_df, window=window, as_of_date=latest_date)

    deals_summary = load_deals_summary_from_duckdb(as_of_date=latest_date, db_path=DUCKDB_PATH)
    if not deals_summary.empty:
        stock_snap = stock_snap.merge(deals_summary, on="symbol", how="left")
        stock_snap["deal_count_20d"] = stock_snap["deal_count_20d"].fillna(0).astype(int)
    else:
        stock_snap["deal_count_20d"] = 0

    insider_summary = load_insider_summary_from_duckdb(db_path=DUCKDB_PATH)
    if not insider_summary.empty:
        stock_snap = stock_snap.merge(insider_summary, on="symbol", how="left")
        stock_snap["insider_sast_buys"] = stock_snap["insider_sast_buys"].fillna(0).astype(int)
    else:
        stock_snap["insider_sast_buys"] = 0

    fo_summary = load_fo_summary_from_duckdb(as_of_date=latest_date, db_path=DUCKDB_PATH)
    if not fo_summary.empty:
        stock_snap = stock_snap.merge(fo_summary, on="symbol", how="left")
        stock_snap["fo_buildup"] = [
            classify_oi_buildup(r, chg)
            for r, chg in zip(stock_snap["daily_ret"], stock_snap["fut_oi_chg"])
        ]
    else:
        stock_snap["pcr_oi"] = None
        stock_snap["fo_buildup"] = None
        stock_snap["max_put_oi_strike"] = None
        stock_snap["max_call_oi_strike"] = None

    fiidii_summary = load_fiidii_summary_from_duckdb(db_path=DUCKDB_PATH)

    if min_turnover_cr > 0:
        valid_symbols = stock_snap.loc[stock_snap["turnover"] >= min_turnover_cr * 1e7, "symbol"]
        filtered_scored = scored_df[scored_df["symbol"].isin(valid_symbols)]
        stock_snap = stock_snap[stock_snap["symbol"].isin(valid_symbols)]
    else:
        filtered_scored = scored_df

    if "cap_bucket" in stock_snap.columns and selected_caps:
        cap_syms = stock_snap.loc[stock_snap["cap_bucket"].isin(selected_caps), "symbol"]
        filtered_scored = filtered_scored[filtered_scored["symbol"].isin(cap_syms)]
        stock_snap = stock_snap[stock_snap["symbol"].isin(cap_syms)]

    sector_summary = compute_sector_summary(filtered_scored, primary_window=window, as_of_date=latest_date)

    # Top KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("As of Date", pd.Timestamp(latest_date).strftime("%Y-%m-%d"))
    if not benchmark_df.empty:
        latest_bm = benchmark_df.iloc[-1]
        pct = latest_bm.get("benchmark_pct")
        delta_str = f"{pct:+.2f}%" if pd.notna(pct) else None
        c2.metric("Nifty 50", f"{latest_bm['benchmark_close']:,.1f}", delta=delta_str)
    else:
        c2.metric("Nifty 50", "N/A")
    c3.metric("Stocks Tracked", f"{len(stock_snap):,}")
    acc_sectors = int((sector_summary["sector_score"] >= 55.0).sum()) if not sector_summary.empty else 0
    c4.metric("Sectors Accumulating", f"{acc_sectors} / {len(sector_summary)}")
    mkt_breadth = (stock_snap["score"] >= 55.0).mean() * 100.0 if not stock_snap.empty else 0.0
    c5.metric(f"Market Breadth ({window}D Acc %)", f"{mkt_breadth:.1f}%")

    if fiidii_summary:
        f_col1, f_col2, _ = st.columns([1, 1, 3])
        f_dt = pd.Timestamp(fiidii_summary["date"]).strftime("%Y-%m-%d")
        f_col1.metric(f"FII/FPI Net ({f_dt})", f"₹ {fiidii_summary['fii_net_cr']:+,.1f} Cr")
        f_col2.metric(f"DII Net ({f_dt})", f"₹ {fiidii_summary['dii_net_cr']:+,.1f} Cr")

    # 1. Sector Heatmap + Table
    st.subheader("1. Sector Rotation & Breadth")
    col_hm, col_tbl = st.columns([1.05, 1.2])
    clicked_sector: str | None = None
    with col_hm:
        tab_hm, tab_rot = st.tabs(["Heatmap (5D/20D/60D)", "Rotation Quadrant"])
        with tab_hm:
            hm_event = st.plotly_chart(
                build_sector_heatmap(sector_summary),
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="sector_heatmap",
            )
            if hm_event and hm_event.selection and hm_event.selection.points:
                pt = hm_event.selection.points[0]
                if "y" in pt and pt["y"] in sector_summary["industry"].values:
                    clicked_sector = pt["y"]
        with tab_rot:
            rot_event = st.plotly_chart(
                build_sector_rotation_scatter(sector_summary),
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="sector_rotation",
            )
            if rot_event and rot_event.selection and rot_event.selection.points:
                pt = rot_event.selection.points[0]
                if "text" in pt and pt["text"] in sector_summary["industry"].values:
                    clicked_sector = pt["text"]
                elif "point_index" in pt:
                    clicked_sector = sector_summary.iloc[pt["point_index"]]["industry"]
    with col_tbl:
        display_cols = [
            "industry",
            "stock_count",
            "sector_score_5",
            "sector_score_20",
            "sector_score_60",
            "rotation_5_20",
            "net_breadth",
            "pp_stocks_5d",
            "abs_stocks_5d",
            "sector_label",
        ]
        sector_display_df = sector_summary[display_cols].rename(
            columns={
                "industry": "Sector / Industry",
                "stock_count": "Stocks",
                "sector_score_5": "5D",
                "sector_score_20": "20D",
                "sector_score_60": "60D",
                "rotation_5_20": "5D-20D",
                "net_breadth": "Net Breadth %",
                "pp_stocks_5d": "PP (5D)",
                "abs_stocks_5d": "Abs (5D)",
                "sector_label": "Status",
            }
        )
        sector_tooltips = {
            "Sector / Industry": "Official NSE Industry / Sector (pinned left; click any row to inspect in Section 2).",
            "Stocks": "Number of stocks in this sector matching your current filters.",
            "5D": "Delivered-Value-weighted 5-day Sector A/D Score (0-100).",
            "20D": "Delivered-Value-weighted 20-day Sector A/D Score (0-100).",
            "60D": "Delivered-Value-weighted 60-day Sector A/D Score (0-100).",
            "5D-20D": "Rotation Momentum (5D minus 20D score). Positive = accelerating accumulation.",
            "Net Breadth %": "% of sector stocks in Accumulation (>=55) minus % in Distribution (<=45).",
            "PP (5D)": "Number of stocks in this sector with a Pocket Pivot in the last 5 sessions.",
            "Abs (5D)": "Number of stocks in this sector with a Wyckoff Absorption day in the last 5 sessions.",
            "Status": "Qualitative A/D band for the selected primary timeframe.",
        }
        sec1_filters = st.toggle(
            "🔍 Column Filters",
            value=False,
            key="sec1_col_filters",
            help="Show or hide column search/filter boxes in the Sector table.",
        )
        clicked_tbl_sector = _render_clickable_grid(
            sector_display_df,
            key="sector_summary_grid",
            header_tooltips=sector_tooltips,
            id_col="Sector / Industry",
            pinned_width=185,
            height=580,
            show_filters=sec1_filters,
        )
        if clicked_tbl_sector and clicked_tbl_sector != st.session_state.get("last_clicked_tbl_sector"):
            st.session_state["last_clicked_tbl_sector"] = clicked_tbl_sector
            clicked_sector = clicked_tbl_sector

    # 2. Filtered Stock List & Top 30 Watchlist
    h2_col, f2_col = st.columns([4, 1])
    h2_col.subheader("2. Stock Screening & Top 30 Watchlist")
    sec2_filters = f2_col.toggle(
        "🔍 Column Filters",
        value=False,
        key="sec2_col_filters",
        help="Show or hide column search/filter boxes in the Stock & Watchlist tables.",
    )
    sectors = sector_summary["industry"].tolist()
    if not sectors:
        st.info("No sectors match the current sidebar filters.")
        return

    if clicked_sector:
        if clicked_sector != st.session_state.get("last_clicked_sector"):
            st.session_state["last_clicked_sector"] = clicked_sector
            st.session_state["selected_sector"] = clicked_sector
    else:
        st.session_state["last_clicked_sector"] = None

    if st.session_state.get("selected_sector") not in sectors:
        st.session_state["selected_sector"] = sectors[0]

    tab_sec, tab_top = st.tabs(["By Selected Sector", "Top 30 Watchlist (All Sectors)"])

    with tab_sec:
        selected_sector = st.selectbox(
            "Select Sector / Industry",
            sectors,
            key="selected_sector",
            help="Click any sector in the Heatmap / Rotation chart or pick from this dropdown.",
        )
        sec_stocks = stock_snap[stock_snap["industry"] == selected_sector].copy()

        f1, f2, f3, f4, f5, f6, f7, f8 = st.columns(8)
        if f1.checkbox(
            "Pocket Pivot (last 5D)",
            help=(
                "O'Neil / Gil Morales early-entry signal: shows stocks that had at least one "
                "up-day in the last 5 sessions where volume exceeded the highest down-day volume "
                "of the prior 10 sessions (smart-money buying inside a base)."
            ),
        ):
            sec_stocks = sec_stocks[sec_stocks["pocket_pivots_5"] > 0]
        if f2.checkbox(
            "Wyckoff Absorption (last 5D)",
            help=(
                "Stealth accumulation signal: tight price range (|return| <= 1.5%), strong close "
                "(CLV >= 0.30), delivery volume >= 1.5x its 20D average, and Delivery % >= 55%."
            ),
        ):
            sec_stocks = sec_stocks[sec_stocks["absorption_days_5"] > 0]
        if f3.checkbox(
            "Above 50 DMA",
            help=(
                "Trend filter (Weinstein / Minervini): keeps only stocks closing above their "
                "50-day Simple Moving Average."
            ),
        ):
            sec_stocks = sec_stocks[sec_stocks["above_sma50"] == True]
        if f4.checkbox(
            "Within 15% of High",
            help=(
                "Leadership filter (O'Neil / Minervini): keeps stocks trading within 15% of their "
                "rolling period high (avoids weak laggards in deep downtrends)."
            ),
        ):
            sec_stocks = sec_stocks[sec_stocks["pct_from_high"] >= -15.0]
        if f5.checkbox(
            "Outperforming Nifty 50",
            help=(
                "Mansfield Relative Strength > 0: keeps stocks outperforming Nifty 50 relative to "
                "their 50-day average relative strength ratio."
            ),
        ):
            sec_stocks = sec_stocks[sec_stocks["mansfield_rs"] > 0.0]
        if f6.checkbox(
            "Has Bulk/Block Deal",
            help="Filters to stocks with at least one NSE Bulk or Block deal recorded in recent sessions.",
        ):
            sec_stocks = sec_stocks[sec_stocks["deal_count_20d"] > 0]
        if f7.checkbox(
            "Has Insider/SAST Buy",
            help="Filters to stocks with recent SEBI PIT Insider or SAST Reg 29 buy/acquisition filings.",
        ):
            sec_stocks = sec_stocks[sec_stocks["insider_sast_buys"] > 0]
        if f8.checkbox(
            "F&O Stocks Only",
            help="Filters to stocks in the NSE Futures & Options segment (have PCR, OI Buildup, and Option Chain).",
        ):
            sec_stocks = sec_stocks[sec_stocks["pcr_oi"].notna()]

        stock_cols = [
            "symbol",
            "company_name",
            "cap_bucket",
            "close",
            "score",
            "label",
            "deliv_per",
            "deliv_vol_ratio",
            "mansfield_rs",
            "dmfr",
            "net_ad_days",
            "above_sma50",
            "pct_from_high",
            "pocket_pivots_20",
            "absorption_days_20",
            "fo_buildup",
            "pcr_oi",
            "deal_count_20d",
            "insider_sast_buys",
            "max_put_oi_strike",
            "max_call_oi_strike",
        ]
        sec_display_df = sec_stocks[stock_cols].rename(
            columns={
                "symbol": "Symbol",
                "company_name": "Company",
                "cap_bucket": "Cap",
                "close": "Close",
                "mansfield_rs": "RS vs Nifty50",
                "pct_from_high": "% vs High",
                "above_sma50": ">50 DMA",
                "deliv_per": "Deliv %",
                "deliv_vol_ratio": "Deliv Ratio",
                "net_ad_days": f"Net A/D ({window}D)",
                "pocket_pivots_20": "PP (20D)",
                "absorption_days_20": "Abs (20D)",
                "deal_count_20d": "Deals",
                "insider_sast_buys": "Insider/SAST",
                "pcr_oi": "PCR (OI)",
                "fo_buildup": "F&O Buildup",
                "max_put_oi_strike": "Put Wall",
                "max_call_oi_strike": "Call Wall",
                "dmfr": f"DMFR ({window}D)",
                "score": f"A/D Score ({window}D)",
                "label": "Status",
            }
        )
        sec_tooltips = {
            "Symbol": "NSE ticker symbol (pinned left; click any row to load Section 3).",
            "Company": "Company name from NSE index constituents.",
            "Cap": "Market-cap tier: Large (Nifty 100), Mid (Midcap 150), Small (Smallcap 250), Micro (Microcap 250).",
            "Close": "Latest EOD closing price (₹).",
            "RS vs Nifty50": "Mansfield Relative Strength (%) vs Nifty 50 (50D baseline). Positive = outperforming Nifty 50.",
            "% vs High": "Distance from rolling period high (0% = at high; within -15% indicates leadership).",
            ">50 DMA": "True if latest close is above the 50-day Simple Moving Average.",
            "Deliv %": "Percentage of latest traded volume settled into demat accounts (positional conviction).",
            "Deliv Ratio": "Latest delivery quantity divided by its 20-day average (>1.5x flags abnormal institutional activity).",
            f"Net A/D ({window}D)": f"O'Neil/IBD higher-volume up-days minus higher-volume down-days over the last {window} sessions.",
            "PP (20D)": "Count of Pocket Pivot days in the last 20 sessions (up-day volume > max down-day volume of prior 10D).",
            "Abs (20D)": "Count of Wyckoff Absorption days in the last 20 sessions (tight price + high CLV + delivery spike).",
            "Deals": "Number of NSE Bulk or Block deals recorded in recent sessions.",
            "Insider/SAST": "Recent SEBI PIT Insider or SAST Reg 29 buy/acquisition filings.",
            "PCR (OI)": "Put-Call Ratio (Total Put OI / Total Call OI). Rising PCR (>1.0) signals strong Put writing support.",
            "F&O Buildup": "Futures OI + Price: Long Buildup confirms accumulation; Short Covering = shorts exiting.",
            "Put Wall": "Option strike with highest Put Open Interest (institutional support floor).",
            "Call Wall": "Option strike with highest Call Open Interest (institutional resistance ceiling).",
            f"DMFR ({window}D)": f"Delivery Money Flow Ratio (-1 to +1) over {window}D: CLV weighted by delivered value.",
            f"A/D Score ({window}D)": f"Composite 0-100 score (30% O'Neil A/D + 30% CMF + 40% Delivery Flow) over {window}D.",
            "Status": "Qualitative A/D band: Strong/Mild Accumulation (>=55), Neutral (45-55), Mild/Strong Distribution (<=45).",
        }
        clicked_sec_sym = _render_clickable_grid(
            sec_display_df,
            key=f"sector_stocks_grid_{selected_sector}",
            header_tooltips=sec_tooltips,
            show_filters=sec2_filters,
        )
        if clicked_sec_sym and clicked_sec_sym != st.session_state.get("last_clicked_sec_sym"):
            st.session_state["last_clicked_sec_sym"] = clicked_sec_sym
            st.session_state["inspect_source"] = "Selected Sector"
            st.session_state["selected_symbol"] = clicked_sec_sym

    with tab_top:
        st.caption(
            "Quantitative research watchlist ranking top setups across all sectors (verify fundamentals & risk management before trading)."
        )
        w1, w2, w3, w4 = st.columns(4)
        wl_min_turn = w1.number_input(
            "Watchlist Min Turnover (₹ Cr)",
            min_value=0.0,
            value=5.0,
            step=1.0,
            help=(
                "Liquidity hygiene filter: excludes thinly traded stocks whose latest daily "
                "traded value is below this threshold (default ₹ 5 Cr)."
            ),
        )
        wl_above_50 = w2.checkbox(
            "Require > 50 DMA",
            value=True,
            help=(
                "Stage 2 trend filter (Weinstein / Minervini): includes only stocks closing "
                "above their 50-day Simple Moving Average to avoid catching falling knives."
            ),
        )
        wl_near_high = w3.checkbox(
            "Require Within 15% of High",
            value=True,
            help=(
                "Leadership filter (O'Neil / Minervini): keeps stocks trading within 15% of "
                "their rolling period high rather than deep-drawdown laggards."
            ),
        )
        wl_pos_rs = w4.checkbox(
            "Require RS > 0 vs Nifty 50",
            value=True,
            help=(
                "Mansfield Relative Strength filter: keeps only stocks outperforming the Nifty 50 "
                "benchmark relative to their 50-day RS baseline."
            ),
        )

        watchlist_df = compute_top_watchlist(
            stock_snap,
            sector_summary,
            top_n=30,
            min_turnover_cr=wl_min_turn,
            require_above_sma50=wl_above_50,
            max_pct_from_high=-15.0 if wl_near_high else None,
            require_positive_rs=wl_pos_rs,
        )
        if watchlist_df.empty:
            st.info("No stocks pass the current Watchlist hygiene filters.")
        else:
            wl_cols = [
                "symbol",
                "industry",
                "cap_bucket",
                "close",
                "conviction_score",
                "score",
                "deliv_per",
                "deliv_vol_ratio",
                "mansfield_rs",
                "signals",
            ]
            wl_display_df = watchlist_df[wl_cols].rename(
                columns={
                    "symbol": "Symbol",
                    "industry": "Sector",
                    "cap_bucket": "Cap",
                    "close": "Close",
                    "conviction_score": "Conviction",
                    "score": f"A/D ({window}D)",
                    "deliv_per": "Deliv %",
                    "deliv_vol_ratio": "Deliv Ratio",
                    "mansfield_rs": "RS vs Nifty50",
                    "signals": "Why Flagged",
                }
            )
            wl_tooltips = {
                "Symbol": "NSE ticker symbol (click any row to load Section 3).",
                "Conviction": "Multi-factor setup score (0-100) combining A/D, Sector Tailwind, Triggers, RS, and F&O/Deals.",
                f"A/D ({window}D)": f"Composite 0-100 A/D score over {window}D.",
                "Deliv %": "Latest delivery settlement percentage.",
                "Deliv Ratio": "Latest delivery quantity / 20D average.",
                "RS vs Nifty50": "Mansfield Relative Strength (%) vs Nifty 50.",
                "Why Flagged": "Summary of active institutional & technical triggers.",
            }
            clicked_wl_sym = _render_clickable_grid(
                wl_display_df,
                key="watchlist_grid",
                header_tooltips=wl_tooltips,
                show_filters=sec2_filters,
            )
            if clicked_wl_sym and clicked_wl_sym != st.session_state.get("last_clicked_wl_sym"):
                st.session_state["last_clicked_wl_sym"] = clicked_wl_sym
                st.session_state["inspect_source"] = "Top 30 Watchlist"
                st.session_state["selected_symbol"] = clicked_wl_sym

    # 3. Stock Detail Chart
    st.subheader("3. Stock Drill-Down")
    source_choice = st.radio(
        "Inspect Stock From",
        ["Selected Sector", "Top 30 Watchlist"],
        horizontal=True,
        key="inspect_source",
        help="Click a row in Section 2 or choose whether the dropdown lists stocks from the selected sector or Top 30 Watchlist.",
    )
    if source_choice == "Top 30 Watchlist" and not watchlist_df.empty:
        symbols = watchlist_df["symbol"].tolist()
    else:
        symbols = sec_stocks["symbol"].tolist()
    if symbols:
        if st.session_state.get("selected_symbol") not in symbols:
            st.session_state["selected_symbol"] = symbols[0]
        selected_symbol = st.selectbox(
            "Select Stock",
            symbols,
            key="selected_symbol",
            help=(
                "Click any row in Section 2 or select a stock here to inspect its Candlestick + 50 DMA, "
                "Pocket Pivot / Absorption markers, Volume + Delivery %, and Cumulative A/D Line."
            ),
        )
        sym_history = filtered_scored[filtered_scored["symbol"] == selected_symbol]
        if not sym_history.empty:
            latest_sym = sym_history.sort_values("trade_date").iloc[-1]
            m1, m2, m3, m4, m5 = st.columns(5)
            sma_val = latest_sym.get("sma_50")
            m1.metric(
                "50 DMA",
                f"₹ {sma_val:,.2f}" if pd.notna(sma_val) else "N/A",
                help="50-day Simple Moving Average (blue dotted line). Price above 50 DMA confirms Stage 2 trend health.",
            )
            m2.metric(
                "Pocket Pivots (20D) ▲",
                f"{int(latest_sym.get('pocket_pivots_20', 0))}",
                help="Green ▲ markers: up-days where volume exceeded the max down-day volume of the prior 10 sessions.",
            )
            m3.metric(
                "Wyckoff Absorption (20D) ◆",
                f"{int(latest_sym.get('absorption_days_20', 0))}",
                help="Orange ◆ markers: tight price action (|ret| <= 1.5%) + strong close (CLV >= 0.30) + delivery spike (>= 1.5x).",
            )
            deliv_val = latest_sym.get("deliv_per")
            m4.metric(
                "Latest Delivery %",
                f"{deliv_val:.1f}%" if pd.notna(deliv_val) else "N/A",
                help="Orange line in middle panel: % of daily volume taken into demat accounts (filters out intraday noise).",
            )
            adl_val = latest_sym.get("adl", 0.0)
            m5.metric(
                "Cumulative A/D (CLV)",
                f"{adl_val:,.0f}",
                help="Green line in bottom panel: running sum of CLV × Volume. Rising A/D during flat price signals stealth accumulation.",
            )
        st.plotly_chart(build_stock_chart(sym_history, selected_symbol), width="stretch")

        stock_deals = load_stock_deals_from_duckdb(selected_symbol, db_path=DUCKDB_PATH)
        if not stock_deals.empty:
            st.markdown(f"**Recent Bulk / Block Deals — {selected_symbol}**")
            st.dataframe(stock_deals, width="stretch", hide_index=True)

        pit_df, sast_df = load_stock_disclosures_from_duckdb(selected_symbol, db_path=DUCKDB_PATH)
        if not pit_df.empty:
            st.markdown(f"**Recent Insider Trading (PIT) — {selected_symbol}**")
            st.dataframe(pit_df, width="stretch", hide_index=True)
        if not sast_df.empty:
            st.markdown(f"**Recent SAST Reg 29 Filings — {selected_symbol}**")
            st.dataframe(sast_df, width="stretch", hide_index=True)

        if st.button(
            f"Load Quarterly Shareholding Pattern ({selected_symbol})",
            help="Fetches and caches quarterly Promoter/Public shareholding from NSE on demand.",
        ):
            try:
                shp_df = fetch_and_cache_shp(selected_symbol)
                if shp_df.empty:
                    st.info("No shareholding pattern records returned by NSE for this symbol.")
                else:
                    st.dataframe(shp_df, width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(f"Could not fetch Shareholding Pattern from NSE: {exc}")

        is_fo = stock_snap.loc[stock_snap["symbol"] == selected_symbol, "pcr_oi"].notna().any()
        if is_fo and st.button(
            f"Load Option Chain ({selected_symbol})",
            help="Fetches near-expiry strike-by-strike Call/Put OI and IV from NSE on demand.",
        ):
            try:
                oc_df = fetch_option_chain_snapshot(selected_symbol)
                if oc_df.empty:
                    st.info("No option chain records returned by NSE for this symbol.")
                else:
                    st.dataframe(oc_df, width="stretch", hide_index=True)
            except Exception as exc:
                st.warning(f"Could not fetch Option Chain from NSE: {exc}")


if __name__ == "__main__":
    main()
