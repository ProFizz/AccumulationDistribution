# NSE Sector-Wise Accumulation & Distribution Dashboard

An automated End-of-Day (EOD) Indian equity (NSE) data pipeline and interactive quantitative dashboard inspired by institutional **smart-money Accumulation/Distribution (A/D)** methodologies (Sandeep Majjigi, William O'Neil, Stan Weinstein, Mark Minervini, and Richard Wyckoff).

It tracks positional institutional footprints using NSE Delivery Volume, Closing Location Value (CLV), Relative Strength, Bulk/Block Deals, FII/DII Cash Flows, and Insider/SAST disclosures—rolling stock-level signals up to sectors so you can spot early sector rotation and leading stocks.

---

## Tech Stack
- **Dashboard:** Python + Streamlit + Plotly
- **Storage & Query Engine:** Local Parquet + DuckDB (`data/db/nse_ad.duckdb`)
- **Data Sources (Public NSE Archives & Disclosures):**
  - NSE UDiFF Bhavcopy (OHLCV, Turnover, Trades)
  - NSE `sec_bhavdata_full` (Delivery Quantity & Delivery %)
  - NSE Index Constituents (Nifty Total Market 750, Nifty 500, Large/Mid/Small/Micro-Cap buckets)
  - NSE Index EOD (`ind_close_all` — Nifty 50 & Sectoral Indices)
  - NSE UDiFF F&O Bhavcopy (Futures OI, Option OI, PCR, Call/Put Walls) & On-Demand Option Chain
  - NSE Bulk & Block Deals, FII/DII Daily Cash Flow, SEBI PIT/SAST Disclosures, and On-Demand Shareholding Patterns

---

## Setup & Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Initial Historical Backfill
To populate ~80+ trading days of history (needed for `20D`, `50D`, and `60D` rolling windows):
```powershell
python scripts/backfill.py --days 120
```

### Daily Update & Dashboard Launch
Run the one-command launcher (activates `.venv`, catches up any missed trading days up to today, and opens `http://localhost:8501/`):
```powershell
.\start_dashboard.ps1
```

Useful launcher flags:
- `.\start_dashboard.ps1 -SkipFetch` — Open dashboard immediately without fetching new data (e.g. weekends/holidays).
- `.\start_dashboard.ps1 -Date 2026-12-24` — Ingest a specific date and launch.

### Running Tests
```powershell
python -m pytest -v
```

---

## Cloud Hosting (Streamlit Community Cloud + Laptop Cron)
You can host the UI 24/7 for free on **Streamlit Community Cloud** while keeping NSE data ingestion on your home Linux/Windows laptop (avoiding cloud IP `403` blocks):

1. **Push your data snapshot** to the `data` branch (from Windows or Linux):
   ```powershell
   .\scripts\push_data.ps1
   ```
   On Linux (`cron` at 6:30 PM IST Mon–Fri):
   ```cron
   30 18 * * 1-5 /home/<user>/AccumulationDistribution/scripts/push_data.sh >> /home/<user>/nse_ad_cron.log 2>&1
   ```
2. **Deploy on `share.streamlit.io`:**
   - Repository: `ProFizz/AccumulationDistribution`, Branch: `main`, Main file path: `src/dashboard/app.py`.
   - On startup, `app.py` automatically downloads `data/processed/` and `data/reference/` from the `data` branch and builds DuckDB views.
   - Click **🔄 Refresh** in the top filter bar anytime to pull newly pushed data.

---

## Dashboard Guide: Filters, Indicators & Interpretation

### Top Filters Bar
- **Universe:**
  - `Nifty Total Market (750)` *(default)* — Top 750 large, mid, small, and micro-cap stocks with official NSE sector/industry tags.
  - `Nifty 500` — Top 500 constituents.
  - `All EQ/BE` — All ~3,000+ NSE stocks ingested in DuckDB (stocks outside Top 750 appear under `Unclassified`).
- **Series:**
  - `EQ only` *(default)* — Standard equity segment where both intraday and delivery trades are allowed (keeps Delivery % signals apples-to-apples).
  - `EQ + BE` — Includes Trade-to-Trade (`BE`) surveillance stocks where 100% delivery is mandatory.
- **Timeframe (`5D` / `20D` / `60D`):** Primary rolling window for A/D scores, breadth, and stock rankings (`5D` = short-term thrust, `20D` = institutional swing footprint, `60D` = positional trend).
- **Min Turnover (₹ Cr):** Filters out illiquid stocks below a minimum latest daily traded value.
- **Cap Category:** Official NSE/SEBI market-cap tiers (`Large Cap`, `Mid Cap`, `Small Cap`, `Micro Cap`, `Other`).

---

### Top KPI & Market Regime Strip
- **Nifty 50:** Latest benchmark close and daily % change.
- **Stocks Tracked / Sectors Accumulating / Market Breadth:** Overall market health (`%` of tracked stocks with A/D Score `>= 55`).
- **FII/FPI Net & DII Net (₹ Cr):** Latest daily net institutional cash flows.

---

### Section 1: Sector Rotation & Breadth
Displays **Heatmap (5D/20D/60D)** tiles, a **Rotation Quadrant** scatter plot, and the **Sector Summary Table**.
*(Clicking any tile in the Heatmap or marker in the Rotation Quadrant automatically selects that sector in Section 2.)*

| Column | Meaning & How to Interpret |
| :--- | :--- |
| **5D / 20D / 60D** | Delivered-Value-weighted sector A/D score (`0–100`). `>= 70` Strong Accumulation, `55–70` Mild Accumulation, `45–55` Neutral, `30–45` Mild Distribution, `<= 30` Strong Distribution. |
| **5D-20D** | **Rotation Momentum.** Positive values (`5D > 20D > 60D`) flag sectors early in a fresh accumulation cycle. |
| **Net Breadth %** | `% of sector stocks in Accumulation (>=55)` minus `% in Distribution (<=45)`. Confirms whether strength is broad-based or driven by 1–2 heavyweights. |
| **PP (5D) / Abs (5D)** | Count of stocks in the sector firing a Pocket Pivot or Wyckoff Absorption day in the last 5 sessions. |

---

### Section 2: Stock Screening & Top 30 Watchlist
Section 2 provides two tabs:
- **By Selected Sector:** Drill down into all stocks in the chosen sector (with columns ordered from primary decision metrics on the left to supporting details on the right).
- **Top 30 Watchlist (All Sectors):** Cross-sector scanner ranking the top 30 high-conviction setups passing configurable hygiene filters (`Min Turnover ₹ 5 Cr`, `> 50 DMA`, `Within 15% of High`, `RS > 0 vs Nifty 50`). Each stock gets a `Conviction` score (`0–100`) and a **`Why Flagged`** summary (e.g., `AD:74 • DMFR+ • Sector↑ • PP(5D) • RS+ • Long Buildup`).

#### Quick Signal Filters
- **Pocket Pivot (last 5D):** Up-day where volume > highest down-day volume of the prior 10 sessions (O'Neil/Morales early base accumulation).
- **Wyckoff Absorption (last 5D):** Tight price (`|return| <= 1.5%`) + strong close (`CLV >= 0.30`) + delivery spike (`>= 1.5x` 20D avg) + `Delivery % >= 55%`.
- **Above 50 DMA:** Trend filter (`Close > 50-day SMA`).
- **Within 15% of High:** Leadership filter (`% vs High >= -15%`).
- **Outperforming Nifty 50:** Mansfield Relative Strength `> 0`.
- **Has Bulk/Block Deal / Has Insider/SAST Buy:** Cross-verifies accumulation with official exchange deal prints or SEBI PIT/SAST filings.
- **F&O Stocks Only:** Filters to stocks in the NSE Futures & Options segment.

#### Key Stock Metrics
- **RS vs Nifty50:** Mansfield Relative Strength (`%`). Positive = outperforming Nifty 50 relative to its 50D RS baseline.
- **Deliv % & Deliv Ratio:** Latest delivery percentage and today's delivery quantity divided by its 20D average (`> 1.5x` signals abnormal institutional activity).
- **Net A/D:** O'Neil-style count of higher-volume up-days minus higher-volume down-days.
- **PCR (OI):** Put-Call Ratio (`Total Put OI / Total Call OI`). Rising PCR (`> 1.0`) alongside high delivery % signals Put-writing support underneath the stock.
- **F&O Buildup:** Futures OI + Price matrix (`Long Buildup`, `Short Covering`, `Short Buildup`, `Long Unwinding`).
- **Put Wall / Call Wall:** Option strikes with the highest Put OI (institutional support floor) and highest Call OI (resistance ceiling).
- **DMFR (`-1` to `+1`):** Delivery Money Flow Ratio—weights Closing Location Value (`CLV`) by **delivered value** rather than total volume.
- **A/D Score (`0–100`):** Composite blend of **30% O'Neil A/D + 30% CMF + 40% DMFR**.

---

### Section 3: Stock Chart & Disclosures
- **Inspect Stock From:** Switch between `Selected Sector` and `Top 30 Watchlist` in the stock dropdown.
- **5-Indicator Strip:** Latest `50 DMA`, `Pocket Pivots (20D) ▲`, `Wyckoff Absorption (20D) ◆`, `Latest Delivery %`, and `Cumulative A/D (CLV)`.
- **3-Panel Interactive Chart:**
  1. Candlestick + `50 DMA` + `Pocket Pivot (▲)` & `Absorption (◆)` markers.
  2. Volume bars + `Delivery %` overlay.
  3. **Cumulative A/D Line** — look for a steadily rising A/D line while price consolidates or forms higher lows.
- **Disclosures, Shareholding & Option Chain:** Displays recent Bulk/Block Deals, Insider (PIT), and SAST Reg 29 filings when present, plus on-demand **Load Quarterly Shareholding Pattern** and **Load Option Chain** (for F&O stocks) buttons.
