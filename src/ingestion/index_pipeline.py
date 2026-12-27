import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import requests

from config.settings import DUCKDB_PATH, EOD_PARQUET_DIR, INDEX_PARQUET_DIR
from src.ingestion.nse_client import NSEClient


def parse_index_close(csv_path: Path, trade_date: date) -> pd.DataFrame:
    """Parse ind_close_all CSV into standardized index EOD columns."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    col_map = {
        "Index Name": "index_name",
        "Open Index Value": "open",
        "High Index Value": "high",
        "Low Index Value": "low",
        "Closing Index Value": "close",
        "Points Change": "points_change",
        "Change(%)": "pct_change",
        "Volume": "volume",
        "Turnover (Rs. Cr.)": "turnover_cr",
        "P/E": "pe",
        "P/B": "pb",
        "Div Yield": "div_yield",
    }
    available = [c for c in col_map if c in df.columns]
    out = df[available].rename(columns={c: col_map[c] for c in available}).copy()
    out["index_name"] = out["index_name"].astype(str).str.strip()

    for col in out.columns:
        if col != "index_name":
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["trade_date"] = pd.Timestamp(trade_date)
    return out


def refresh_index_duckdb_view(
    db_path: Path = DUCKDB_PATH,
    parquet_dir: Path = INDEX_PARQUET_DIR,
) -> None:
    """Create or replace DuckDB view over all processed Index EOD Parquet files."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_glob = str(parquet_dir / "*.parquet").replace("\\", "/")
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"CREATE OR REPLACE VIEW index_data AS SELECT * FROM read_parquet('{parquet_glob}');"
        )


def run_index_ingestion(
    trade_date: date,
    force: bool = False,
    refresh_view: bool = True,
    client: NSEClient | None = None,
) -> Path:
    """Download, parse, and store NSE Index EOD data for a single trade date."""
    nse = client or NSEClient()
    raw_path = nse.download_index_close(trade_date, force=force)
    df = parse_index_close(raw_path, trade_date)

    INDEX_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = INDEX_PARQUET_DIR / f"indices_{trade_date.strftime('%Y%m%d')}.parquet"
    df.to_parquet(out_parquet, index=False)

    if refresh_view:
        refresh_index_duckdb_view()
    return out_parquet


def get_latest_index_date(parquet_dir: Path = INDEX_PARQUET_DIR) -> date | None:
    """Return the most recent trade_date found in processed Index Parquet filenames."""
    if not parquet_dir.exists():
        return None
    dates: list[date] = []
    for path in parquet_dir.glob("indices_*.parquet"):
        stem = path.stem.removeprefix("indices_")
        if len(stem) == 8 and stem.isdigit():
            dates.append(datetime.strptime(stem, "%Y%m%d").date())
    return max(dates) if dates else None


def _get_earliest_eod_date(eod_dir: Path = EOD_PARQUET_DIR) -> date | None:
    if not eod_dir.exists():
        return None
    dates: list[date] = []
    for path in eod_dir.glob("eod_*.parquet"):
        stem = path.stem.removeprefix("eod_")
        if len(stem) == 8 and stem.isdigit():
            dates.append(datetime.strptime(stem, "%Y%m%d").date())
    return min(dates) if dates else None


def sync_index_to_latest(
    end_date: date | None = None,
    force: bool = False,
    delay: float = 0.8,
) -> tuple[int, int]:
    """Catch up missing Index EOD days (aligning to earliest EOD date if empty)."""
    target_end = end_date or date.today()
    latest = get_latest_index_date()
    if latest is not None:
        start_date = latest + timedelta(days=1)
    else:
        start_date = _get_earliest_eod_date() or target_end

    if start_date > target_end:
        return (0, 0)

    ingested = 0
    skipped = 0
    current = start_date

    while current <= target_end:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        out_parquet = INDEX_PARQUET_DIR / f"indices_{current.strftime('%Y%m%d')}.parquet"
        if out_parquet.exists() and not force:
            skipped += 1
            current += timedelta(days=1)
            continue

        try:
            out_path = run_index_ingestion(current, force=force, refresh_view=False)
            print(f"[INDEX OK] {current.isoformat()} -> {out_path.name}")
            ingested += 1
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status == 404:
                print(f"[INDEX SKIP] {current.isoformat()} (holiday or not published yet)")
            else:
                print(f"[INDEX WARN] {current.isoformat()} HTTP {status}: {exc}")
            skipped += 1
        except Exception as exc:
            print(f"[INDEX ERROR] {current.isoformat()}: {exc}")
            skipped += 1

        if current < target_end and delay > 0:
            time.sleep(delay)
        current += timedelta(days=1)

    if ingested > 0:
        refresh_index_duckdb_view()

    return (ingested, skipped)
