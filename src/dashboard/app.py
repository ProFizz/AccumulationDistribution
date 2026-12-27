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
    compute_accumulation_monitor,
    compute_breadth_history,
    compute_sector_summary,
    compute_stock_snapshot,
    compute_top_watchlist,
)

st.set_page_config(
    page_title="NSE Sector A/D Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_shadcn_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        [data-testid="stMetric"] {
            background-color: #18181b;
            border: 1px solid #27272a;
            border-radius: 10px;
            padding: 12px 16px;
        }
        [data-testid="stMetricLabel"] { color: #a1a1aa; font-size: 0.82rem; }
        [data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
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
                line=dict(color="#38bdf8", width=1.5, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if "sma_150" in sdf and sdf["sma_150"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=sdf["trade_date"],
                y=sdf["sma_150"],
                name="150 DMA (30W)",
                line=dict(color="#f59e0b", width=1.8, dash="dash"),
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


def build_breadth_chart(breadth_df: pd.DataFrame, window: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=breadth_df["trade_date"],
            y=breadth_df["acc_pct"],
            name="Overall Acc %",
            line=dict(color="#10b981", width=3),
        )
    )
    cap_colors = {
        "Large Cap": "#38bdf8",
        "Mid Cap": "#a855f7",
        "Small Cap": "#f59e0b",
        "Micro Cap": "#ec4899",
    }
    for cap, color in cap_colors.items():
        if cap in breadth_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=breadth_df["trade_date"],
                    y=breadth_df[cap],
                    name=cap,
                    line=dict(color=color, width=1.5, dash="dot"),
                )
            )
    fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=35, b=10),
        yaxis_title="% Stocks in Accumulation",
        title=f"Accumulation Universe Breadth Over Time ({window}D Score >= 55)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _render_accumulation_monitor(
    monitor: dict,
    breadth_hist: pd.DataFrame,
    stock_snap: pd.DataFrame,
    window: int,
) -> None:
    """Render the Accumulation Monitor executive view (Hero, Cap Share, Top Sectors, Strength Tiers, ₹ Cr Flows)."""
    if not monitor:
        st.info("Not enough data to compute Accumulation Monitor.")
        return

    curr_str = monitor["curr_date"].strftime("%d %b %Y")
    prev_str = monitor["prev_date"].strftime("%d %b %Y") if monitor["prev_date"] is not None else "N/A"
    total_acc = monitor["total_acc"]
    dod_diff = monitor["dod_diff"]
    dod_pct = monitor["dod_pct"]
    cap_df = monitor["cap_df"]
    sector_flow_df = monitor["sector_flow_df"]
    strength_df = monitor["strength_df"]

    # Auto-generated market summary
    top_cap_row = cap_df.sort_values("count", ascending=False).iloc[0] if not cap_df.empty else None
    top_sec_row = sector_flow_df.iloc[0] if not sector_flow_df.empty else None
    trend_word = "expanded" if dod_diff > 0 else ("contracted" if dod_diff < 0 else "held steady")
    summary_parts = [f"Accumulation breadth **{trend_word}** to **{total_acc} stocks** on {curr_str} ({dod_diff:+d} / {dod_pct:+.1f}% vs {prev_str})."]
    if top_cap_row is not None and top_sec_row is not None:
        summary_parts.append(
            f"**{top_cap_row['segment']}** leads cap share at **{top_cap_row['pct_of_total']:.1f}%**, "
            f"while **{top_sec_row['sector']}** leads sectors with **{int(top_sec_row['count'])}** accumulating stocks."
        )
    st.info(" ".join(summary_parts))

    # Cap-Tier Share Cards
    st.markdown("##### Segment-Wise Accumulation Universe")
    st.caption(
        "ℹ️ Shows how many stocks are in accumulation (A/D Score >= 55) across each market-cap tier "
        "and their % share of the total accumulation universe."
    )
    if not cap_df.empty:
        cap_cols = st.columns(len(cap_df))
        for col, (_, row) in zip(cap_cols, cap_df.iterrows()):
            col.metric(
                label=f"{row['segment']} ({row['pct_of_total']:.1f}%)",
                value=f"{int(row['count'])} stocks",
                delta=f"₹ {row['curr_cr']:,.1f} Cr ({row['diff_cr']:+,.1f} Cr)",
            )

    # Top 13 Sectors Horizontal Bar + 4 Strength Tiers
    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        if not sector_flow_df.empty:
            top_sec = sector_flow_df.head(13).iloc[::-1]
            fig_bar = go.Figure(
                go.Bar(
                    x=top_sec["count"],
                    y=top_sec["sector"],
                    orientation="h",
                    marker_color="#10b981",
                    text=[f"{int(c)} ({p:.1f}%)" for c, p in zip(top_sec["count"], top_sec["pct_of_total"])],
                    textposition="outside",
                    hovertemplate="%{y}: %{x} stocks<extra></extra>",
                )
            )
            fig_bar.update_layout(
                height=400,
                margin=dict(l=10, r=60, t=35, b=10),
                xaxis_title="Stocks Showing Accumulation",
                title="Top Sectors by Accumulation Count",
            )
            st.plotly_chart(fig_bar, width="stretch")

    with c_right:
        st.markdown("##### Accumulation Strength Tiers")
        st.caption(
            "ℹ️ Splits accumulating stocks into 4 conviction tiers based on their 0–100 A/D Score "
            "(Strongest >=80, Strong 70–80, Good 60–70, Decent 55–60)."
        )
        if not strength_df.empty:
            s_cols = st.columns(2)
            for idx, (_, row) in enumerate(strength_df.iterrows()):
                s_cols[idx % 2].metric(
                    label=row["tier"],
                    value=f"{int(row['count'])} ({row['pct_of_total']:.1f}%)",
                    delta=f"₹ {row['deliv_cr']:,.1f} Cr",
                    delta_color="off",
                )

    with st.expander("🔎 View Underlying Stocks by Strength Tier", expanded=False):
        tier_options = ["Strongest (>=80)", "Strong (70-80)", "Good (60-70)", "Decent (55-60)"]
        selected_tier = st.radio(
            "Select Strength Tier",
            tier_options,
            index=1,
            horizontal=True,
            help="Choose a conviction tier to inspect all stocks currently in that A/D Score band.",
        )
        tier_bounds = {
            "Strongest (>=80)": (80.0, 101.0),
            "Strong (70-80)": (70.0, 80.0),
            "Good (60-70)": (60.0, 70.0),
            "Decent (55-60)": (55.0, 60.0),
        }
        lo, hi = tier_bounds[selected_tier]
        tier_df = stock_snap[(stock_snap["score"] >= lo) & (stock_snap["score"] < hi)].copy()
        if tier_df.empty:
            st.info(f"No stocks currently in {selected_tier}.")
        else:
            t_cols = [
                c
                for c in (
                    "symbol",
                    "industry",
                    "cap_bucket",
                    "close",
                    "score",
                    "latest_deliv_cr",
                    "net_ad_flow_cr",
                    "deliv_per",
                    "mansfield_rs",
                    "weinstein_stage",
                )
                if c in tier_df.columns
            ]
            tier_display = tier_df[t_cols].rename(
                columns={
                    "symbol": "Symbol",
                    "industry": "Sector",
                    "cap_bucket": "Cap",
                    "close": "Close",
                    "score": f"A/D Score ({window}D)",
                    "latest_deliv_cr": "Deliv (₹Cr)",
                    "net_ad_flow_cr": f"Net Flow ({window}D ₹Cr)",
                    "deliv_per": "Deliv %",
                    "mansfield_rs": "RS vs Nifty50",
                    "weinstein_stage": "Stage",
                }
            )
            st.dataframe(
                tier_display,
                column_config={
                    "Symbol": st.column_config.TextColumn("Symbol", help="NSE ticker symbol."),
                    "Sector": st.column_config.TextColumn("Sector", help="Official NSE Sector / Industry."),
                    "Cap": st.column_config.TextColumn("Cap", help="Market-cap tier (Large / Mid / Small / Micro)."),
                    "Close": st.column_config.NumberColumn("Close", format="%.2f", help="Latest EOD closing price (₹)."),
                    f"A/D Score ({window}D)": st.column_config.NumberColumn(
                        f"A/D Score ({window}D)",
                        format="%.1f",
                        help=f"Composite 0-100 A/D score over {window}D.",
                    ),
                    "Deliv (₹Cr)": st.column_config.NumberColumn(
                        "Deliv (₹Cr)", format="₹ %.2f Cr", help="Latest session delivered value in ₹ Crores."
                    ),
                    f"Net Flow ({window}D ₹Cr)": st.column_config.NumberColumn(
                        f"Net Flow ({window}D ₹Cr)",
                        format="₹ %+.2f Cr",
                        help=f"Cumulative CLV-weighted delivered ₹ Crores over {window}D.",
                    ),
                    "Deliv %": st.column_config.NumberColumn(
                        "Deliv %", format="%.1f%%", help="Latest delivery settlement percentage."
                    ),
                    "RS vs Nifty50": st.column_config.NumberColumn(
                        "RS vs Nifty50",
                        format="%.2f",
                        help="Mansfield Relative Strength (%) vs Nifty 50 (50D baseline).",
                    ),
                    "Stage": st.column_config.TextColumn(
                        "Stage", help="Weinstein Stage 1-4 based on 150-day (30-week) MA & slope."
                    ),
                },
                width="stretch",
                hide_index=True,
                height=min(380, max(160, 38 * (len(tier_display) + 1))),
            )
            st.download_button(
                f"⬇️ Export {selected_tier} CSV",
                data=tier_display.to_csv(index=False).encode("utf-8"),
                file_name=f"tier_{selected_tier.split(' ')[0].lower()}.csv",
                mime="text/csv",
            )

    # Segment & Sectoral ₹ Crores (Prev Day vs Today vs Difference)
    st.markdown(f"##### Delivered Accumulation Flow (₹ Crores): {prev_str} vs {curr_str}")
    st.caption(
        "ℹ️ Compares total delivered ₹ Crores among accumulating stocks yesterday (T-1) vs. today (T) "
        "to highlight where real institutional rupee liquidity is rotating in or out."
    )
    st.caption("Segment-Wise (₹ Crores)")
    if not cap_df.empty:
        prev_col = f"{prev_str} (₹ Cr)"
        curr_col = f"{curr_str} (₹ Cr)"
        seg_tbl = cap_df[["segment", "prev_cr", "curr_cr", "diff_cr"]].rename(
            columns={
                "segment": "Segment",
                "prev_cr": prev_col,
                "curr_cr": curr_col,
                "diff_cr": "Difference (₹ Cr)",
            }
        )
        st.dataframe(
            seg_tbl,
            column_config={
                "Segment": st.column_config.TextColumn("Segment", help="Market-cap tier."),
                prev_col: st.column_config.NumberColumn(
                    prev_col, format="₹ %.2f Cr", help="Previous session delivered ₹ Cr in accumulating stocks."
                ),
                curr_col: st.column_config.NumberColumn(
                    curr_col, format="₹ %.2f Cr", help="Latest session delivered ₹ Cr in accumulating stocks."
                ),
                "Difference (₹ Cr)": st.column_config.NumberColumn(
                    "Difference (₹ Cr)", format="₹ %+.2f Cr", help="Day-over-day change in delivered ₹ Cr (+ = inflow, - = outflow)."
                ),
            },
            width="stretch",
            hide_index=True,
        )

    if not sector_flow_df.empty:
        st.caption("Sectoral ₹ Crore Flow & Daily Shift")
        prev_col = f"{prev_str} (₹ Cr)"
        curr_col = f"{curr_str} (₹ Cr)"
        s_tbl, s_chart = st.columns([1.1, 1.2])
        with s_tbl:
            st.caption("ℹ️ All sectors sorted by accumulating stock count (`Stocks`), showing T-1 vs T ₹ Cr and daily shift.")
            sec_tbl = sector_flow_df[["sector", "count", "prev_cr", "curr_cr", "diff_cr"]].rename(
                columns={
                    "sector": "Sector",
                    "count": "Stocks",
                    "prev_cr": prev_col,
                    "curr_cr": curr_col,
                    "diff_cr": "Difference (₹ Cr)",
                }
            )
            st.dataframe(
                sec_tbl,
                column_config={
                    "Sector": st.column_config.TextColumn("Sector", help="Official NSE Sector / Industry."),
                    "Stocks": st.column_config.NumberColumn("Stocks", format="%d", help="Count of accumulating stocks in this sector."),
                    prev_col: st.column_config.NumberColumn(
                        prev_col, format="₹ %.2f Cr", help="Previous session delivered ₹ Cr in accumulating stocks."
                    ),
                    curr_col: st.column_config.NumberColumn(
                        curr_col, format="₹ %.2f Cr", help="Latest session delivered ₹ Cr in accumulating stocks."
                    ),
                    "Difference (₹ Cr)": st.column_config.NumberColumn(
                        "Difference (₹ Cr)", format="₹ %+.2f Cr", help="Day-over-day ₹ Cr shift (+ = money rotating in)."
                    ),
                },
                width="stretch",
                hide_index=True,
                height=380,
            )

        with s_chart:
            st.caption("ℹ️ Top 15 biggest day-over-day rupee movers (green = inflow vs. yesterday, red = outflow/cooling).")
            top_diff = sector_flow_df.reindex(
                sector_flow_df["diff_cr"].abs().sort_values(ascending=False).index
            ).head(15).iloc[::-1]
            fig_diff = go.Figure(
                go.Bar(
                    x=top_diff["diff_cr"],
                    y=top_diff["sector"],
                    orientation="h",
                    marker_color=["#10b981" if v >= 0 else "#ef4444" for v in top_diff["diff_cr"]],
                    text=[f"{v:+,.0f} Cr" for v in top_diff["diff_cr"]],
                    textposition="outside",
                )
            )
            fig_diff.update_layout(
                height=380,
                margin=dict(l=10, r=70, t=35, b=10),
                xaxis_title="Difference (₹ Crores)",
                title="Top Sectoral ₹ Flow Shifts (Today vs Prev Day)",
            )
            st.plotly_chart(fig_diff, width="stretch")

    if not breadth_hist.empty:
        st.caption(
            "ℹ️ Tracks the % of stocks in accumulation over time across Cap tiers. "
            "Expanding mid/small-cap breadth confirms uptrends; falling breadth during flat/rising Nifty 50 warns of distribution."
        )
        st.plotly_chart(build_breadth_chart(breadth_hist, window), width="stretch")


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
    _inject_shadcn_css()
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
        date_slot = st.empty()

    series_filter = DEFAULT_SERIES if series_opt == "EQ only" else None

    scored_df, benchmark_df = load_scored_data(series_filter, universe_opt)
    if scored_df.empty:
        st.warning("No data available for the selected filters.")
        return

    available_dates = sorted(scored_df["trade_date"].dt.date.unique(), reverse=True)
    with date_slot.container():
        d_col, _ = st.columns([1.4, 5.1])
        chosen_date = d_col.selectbox(
            "As-of Date",
            available_dates,
            index=0,
            format_func=lambda d: d.strftime("%Y-%m-%d"),
            help=(
                "Rewind the entire dashboard (KPIs, Breadth Trend, Sector Heatmap, Watchlist, "
                "and Stock Chart) to any past trading session."
            ),
        )

    latest_date = pd.Timestamp(chosen_date)
    scored_df = scored_df[scored_df["trade_date"] <= latest_date]
    benchmark_view = (
        benchmark_df[benchmark_df["trade_date"] <= latest_date]
        if not benchmark_df.empty
        else benchmark_df
    )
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
    breadth_hist = compute_breadth_history(filtered_scored, window=window, as_of_date=latest_date)
    monitor_data = compute_accumulation_monitor(filtered_scored, window=window, as_of_date=latest_date)

    # Top KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("As of Date", pd.Timestamp(latest_date).strftime("%Y-%m-%d"))
    if not benchmark_view.empty:
        latest_bm = benchmark_view.iloc[-1]
        pct = latest_bm.get("benchmark_pct")
        delta_str = f"{pct:+.2f}%" if pd.notna(pct) else None
        c2.metric("Nifty 50", f"{latest_bm['benchmark_close']:,.1f}", delta=delta_str)
    else:
        c2.metric("Nifty 50", "N/A")
    c3.metric("Stocks Tracked", f"{len(stock_snap):,}")
    acc_sectors = int((sector_summary["sector_score"] >= 55.0).sum()) if not sector_summary.empty else 0
    c4.metric("Sectors Accumulating", f"{acc_sectors} / {len(sector_summary)}")

    mkt_breadth = (stock_snap["score"] >= 55.0).mean() * 100.0 if not stock_snap.empty else 0.0
    breadth_delta = None
    if not breadth_hist.empty and pd.notna(breadth_hist.iloc[-1].get("dod_change")):
        dod = int(breadth_hist.iloc[-1]["dod_change"])
        wow = breadth_hist.iloc[-1].get("wow_change")
        wow_str = f" | WoW {int(wow):+d}" if pd.notna(wow) else ""
        breadth_delta = f"DoD {dod:+d}{wow_str} stocks"
    c5.metric(f"Market Breadth ({window}D Acc %)", f"{mkt_breadth:.1f}%", delta=breadth_delta)

    if fiidii_summary:
        f_col1, f_col2, _ = st.columns([1, 1, 3])
        f_dt = pd.Timestamp(fiidii_summary["date"]).strftime("%Y-%m-%d")
        f_col1.metric(f"FII/FPI Net ({f_dt})", f"₹ {fiidii_summary['fii_net_cr']:+,.1f} Cr")
        f_col2.metric(f"DII Net ({f_dt})", f"₹ {fiidii_summary['dii_net_cr']:+,.1f} Cr")

    tab_monitor, tab_explorer = st.tabs(["📊 Accumulation Monitor", "🔍 Sector & Stock Explorer"])

    with tab_monitor:
        _render_accumulation_monitor(monitor_data, breadth_hist, stock_snap, window)

    with tab_explorer:

        # 1. Sector Heatmap + Table
        st.subheader("1. Sector Rotation & Breadth")
        st.caption(
            "ℹ️ Identifies leading and rotating sectors. Look for sectors where 5D > 20D > 60D (positive 5D-20D) "
            "with broad Net Breadth % and high Stage 2 %. Click any tile, quadrant dot, or table row to filter Section 2."
        )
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
                "pct_stage2",
                "avg_rs",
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
                    "pct_stage2": "Stage 2 %",
                    "avg_rs": "Avg RS",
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
                "Stage 2 %": "% of sector stocks in Weinstein Stage 2 (above rising 150-day / 30-week MA).",
                "Avg RS": "Average Mansfield Relative Strength (%) vs Nifty 50 across sector constituents.",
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
        st.caption(
            "ℹ️ Screen individual stocks within the selected sector or view the Top 30 Watchlist across all sectors. "
            "Combine A/D Score (>=55), Stage 2, RS > 0, and Net Flow (₹Cr) to spot institutional leaders. Click any row to load Section 3."
        )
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

            g1, g2, g3, g4, _ = st.columns([1, 1, 1, 1, 4])
            if g1.checkbox(
                "Stage 2 Only",
                help="Weinstein Stage 2 (Markup): Close > 150-day (30-week) MA and MA slope is rising.",
            ):
                sec_stocks = sec_stocks[sec_stocks["weinstein_stage"] == "Stage 2 (Markup)"]
            if g2.checkbox(
                "New Accumulation (5D)",
                help="Stocks that crossed into Accumulation (A/D Score >= 55) within the last 5 sessions.",
            ):
                sec_stocks = sec_stocks[sec_stocks["new_acc_5d"] == True]
            if g3.checkbox(
                "RS Crossed Zero (5D)",
                help="Fresh leadership: Mansfield RS crossed from <= 0 to > 0 vs Nifty 50 in the last 5 sessions.",
            ):
                sec_stocks = sec_stocks[sec_stocks["rs_crossed_zero_5d"] == True]
            if g4.checkbox(
                "Deliv > 60D Median",
                help="Stock-relative delivery conviction: latest Delivery % is above its own 60-day median.",
            ):
                sec_stocks = sec_stocks[sec_stocks["deliv_above_median"] == True]

            stock_cols = [
                "symbol",
                "company_name",
                "cap_bucket",
                "close",
                "score",
                "label",
                "net_ad_flow_cr",
                "latest_deliv_cr",
                "weinstein_stage",
                "consec_acc_days",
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
                    "net_ad_flow_cr": f"Net Flow ({window}D ₹Cr)",
                    "latest_deliv_cr": "Deliv (₹Cr)",
                    "weinstein_stage": "Stage",
                    "consec_acc_days": "Consec A/D",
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
                f"Net Flow ({window}D ₹Cr)": f"Cumulative CLV-weighted delivered ₹ Crores over {window}D (+ = accumulated, - = distributed).",
                "Deliv (₹Cr)": "Latest session delivered value in ₹ Crores.",
                "Stage": "Weinstein Stage 1-4 based on 150-day (30-week) MA & its 20D slope.",
                "Consec A/D": "Consecutive trading sessions holding A/D Score >= 55.",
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
            st.download_button(
                "⬇️ Export Sector Stocks CSV",
                data=sec_display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"sector_{selected_sector.replace(' ', '_')}.csv",
                mime="text/csv",
            )
            if clicked_sec_sym and clicked_sec_sym != st.session_state.get("last_clicked_sec_sym"):
                st.session_state["last_clicked_sec_sym"] = clicked_sec_sym
                st.session_state["inspect_source"] = "Selected Sector"
                st.session_state["selected_symbol"] = clicked_sec_sym

        with tab_top:
            st.caption(
                "Quantitative research watchlist ranking top setups across all sectors (verify fundamentals & risk management before trading)."
            )
            w1, w2, w3, w4, w5 = st.columns(5)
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
            wl_min_flow = w2.number_input(
                "Min Net A/D Flow (₹ Cr)",
                min_value=0.0,
                value=0.0,
                step=5.0,
                help="Minimum cumulative CLV-weighted delivered ₹ Crores over the selected timeframe.",
            )
            wl_above_50 = w3.checkbox(
                "Require > 50 DMA",
                value=True,
                help=(
                    "Stage 2 trend filter (Weinstein / Minervini): includes only stocks closing "
                    "above their 50-day Simple Moving Average to avoid catching falling knives."
                ),
            )
            wl_near_high = w4.checkbox(
                "Require Within 15% of High",
                value=True,
                help=(
                    "Leadership filter (O'Neil / Minervini): keeps stocks trading within 15% of "
                    "their rolling period high rather than deep-drawdown laggards."
                ),
            )
            wl_pos_rs = w5.checkbox(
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
                min_net_flow_cr=wl_min_flow,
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
                    "net_ad_flow_cr",
                    "latest_deliv_cr",
                    "weinstein_stage",
                    "consec_acc_days",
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
                        "net_ad_flow_cr": f"Net Flow ({window}D ₹Cr)",
                        "latest_deliv_cr": "Deliv (₹Cr)",
                        "weinstein_stage": "Stage",
                        "consec_acc_days": "Consec A/D",
                        "deliv_per": "Deliv %",
                        "deliv_vol_ratio": "Deliv Ratio",
                        "mansfield_rs": "RS vs Nifty50",
                        "signals": "Why Flagged",
                    }
                )
                wl_tooltips = {
                    "Symbol": "NSE ticker symbol (click any row to load Section 3).",
                    "Sector": "Official NSE Sector / Industry.",
                    "Cap": "Market-cap tier (Large / Mid / Small / Micro).",
                    "Close": "Latest EOD closing price (₹).",
                    "Conviction": "Multi-factor setup score (0-100) combining A/D, ₹ Flow, Sector Tailwind, Triggers, RS, and F&O/Deals.",
                    f"A/D ({window}D)": f"Composite 0-100 A/D score over {window}D.",
                    f"Net Flow ({window}D ₹Cr)": f"Cumulative CLV-weighted delivered ₹ Crores over {window}D.",
                    "Deliv (₹Cr)": "Latest session delivered value in ₹ Crores.",
                    "Stage": "Weinstein Stage 1-4 based on 150-day (30-week) MA & slope.",
                    "Consec A/D": "Consecutive sessions with A/D Score >= 55.",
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
                st.download_button(
                    "⬇️ Export Top 30 Watchlist CSV",
                    data=wl_display_df.to_csv(index=False).encode("utf-8"),
                    file_name="top_30_watchlist.csv",
                    mime="text/csv",
                )
                if clicked_wl_sym and clicked_wl_sym != st.session_state.get("last_clicked_wl_sym"):
                    st.session_state["last_clicked_wl_sym"] = clicked_wl_sym
                    st.session_state["inspect_source"] = "Top 30 Watchlist"
                    st.session_state["selected_symbol"] = clicked_wl_sym

        # 3. Stock Detail Chart
        st.subheader("3. Stock Drill-Down")
        st.caption(
            "ℹ️ Inspect price structure (50 & 150 DMA), Pocket Pivot (▲) / Wyckoff Absorption (◆) triggers, "
            "Delivery % spikes, Cumulative A/D Line slope, and corporate disclosures/option chain."
        )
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
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                sma_val = latest_sym.get("sma_50")
                m1.metric(
                    "50 DMA",
                    f"₹ {sma_val:,.2f}" if pd.notna(sma_val) else "N/A",
                    help="50-day Simple Moving Average (blue dotted line). Price above 50 DMA confirms short-term trend health.",
                )
                stage_val = latest_sym.get("weinstein_stage")
                m2.metric(
                    "Weinstein Stage",
                    str(stage_val).split(" ")[0] + " " + str(stage_val).split(" ")[1] if pd.notna(stage_val) else "N/A",
                    help="Stage 1-4 based on 150-day (30-week) MA (amber dashed line) and its 20D slope.",
                )
                m3.metric(
                    "Pocket Pivots (20D) ▲",
                    f"{int(latest_sym.get('pocket_pivots_20', 0))}",
                    help="Green ▲ markers: up-days where volume exceeded the max down-day volume of the prior 10 sessions.",
                )
                m4.metric(
                    "Wyckoff Absorption (20D) ◆",
                    f"{int(latest_sym.get('absorption_days_20', 0))}",
                    help="Orange ◆ markers: tight price action (|ret| <= 1.5%) + strong close (CLV >= 0.30) + delivery spike (>= 1.5x).",
                )
                deliv_val = latest_sym.get("deliv_per")
                m5.metric(
                    "Latest Delivery %",
                    f"{deliv_val:.1f}%" if pd.notna(deliv_val) else "N/A",
                    help="Orange line in middle panel: % of daily volume taken into demat accounts (filters out intraday noise).",
                )
                adl_val = latest_sym.get("adl", 0.0)
                m6.metric(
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
