# Project Rules — NSE Sector Accumulation & Distribution Dashboard

## 1. Tech Stack & Hosting
- **Language & Runtime:** Python 3.12+ (`.venv` locally, Streamlit Community Cloud for 24/7 UI).
- **UI Framework:** Streamlit + Plotly + `streamlit-aggrid` (optionally `streamlit-shadcn-ui` + `.streamlit/config.toml` for `shadcn`-inspired styling).
- **Storage & Analytics:** Local Parquet (`data/processed/`) + DuckDB (`data/db/nse_ad.duckdb`) + Pandas/NumPy.
- **Deployment Split:**
  - `main` branch: Application code, tests, scripts, and config only (never commit `data/` or `.venv/`).
  - `data` branch: Processed Parquet files and reference CSVs pushed via `scripts/push_data.sh` / `scripts/push_data.ps1` and bootstrapped by `src/ingestion/cloud_sync.py`.

## 2. NSE Data & Rate-Limit Safety
- Prefer static archives on `nsearchives.nseindia.com` over `/api/` JSON endpoints whenever possible.
- Reuse a single `NSEClient` session across batch/backfill loops so `https://www.nseindia.com/` is only hit once per batch.
- Keep sequential requests with a `1.5s–2.0s` delay during backfills and fail fast on HTTP `403` or `429`.
- Never run uncached bulk loops against `/api/option-chain-equities` or `/api/corporate-share-holdings-master`—keep those on-demand per symbol.

## 3. Code & Testing Standards
- Keep quantitative calculations in pure functions inside `src/analytics/` (`ad_scoring.py`, `sector_agg.py`) so they remain unit-testable without DuckDB or Streamlit.
- Every new metric, parser, or filter must have unit tests in `tests/` and pass `python -m pytest -v` before pushing.
- Preserve local Windows (`start_dashboard.ps1`) and Linux (`scripts/push_data.sh`) compatibility.
- Use `width="stretch"` (never deprecated `use_container_width`) on Streamlit components.

## 4. UI / UX Standards
- Keep filters in a compact top bar (`initial_sidebar_state="collapsed"`) to maximize chart and table width.
- All `AgGrid` tables must:
  - Disable row checkboxes (`use_checkbox=False`) and support click-to-drill-down.
  - Hide column search filters by default behind a `🔍 Column Filters` toggle.
  - Left-align all headers and cell values, round floats to 2 decimal places, and size columns to show full header names.
- **Mandatory Tooltips & Section Summaries:**
  - Every dashboard section/chart/table **must** include a concise `ℹ️` high-level summary caption explaining what it indicates and how to read it.
  - **Every column in every table** (`AgGrid` `headerTooltip` and `st.dataframe` `st.column_config.*(..., help=...)`) **must** have a descriptive tooltip—never leave a column without a tooltip.
- Provide `(?)` / `help` explanations on all filters, selectors, and indicators.
