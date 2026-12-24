# NSE Sector-Wise Accumulation & Distribution Dashboard

Automated End-of-Day (EOD) NSE pipeline and quantitative dashboard to track institutional accumulation/distribution across Nifty 500 stocks and sectors.

## Stack
- **Dashboard:** Python + Streamlit + Plotly
- **Storage:** Local Parquet + DuckDB
- **Universe:** Nifty 500 (`EQ` series)

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Phase 1: Daily EOD Ingestion
Run post-market (~6:30 PM IST) for today or a specific trading date:
```powershell
python scripts/run_daily.py --date 2026-12-24
```
