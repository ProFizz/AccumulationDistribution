import json
import time
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from config.settings import (
    DUCKDB_PATH,
    PIT_PARQUET_DIR,
    SAST_PARQUET_DIR,
    SHP_PARQUET_DIR,
)
from src.ingestion.nse_client import NSEClient


def parse_pit_json(json_path: Path) -> pd.DataFrame:
    """Parse NSE Insider Trading (PIT) JSON into standardized rows."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    records = raw.get("data", raw) if isinstance(raw, dict) else raw
    if not records:
        return pd.DataFrame()

    rows = []
    for item in records:
        rows.append(
            {
                "symbol": str(item.get("symbol", "")).strip(),
                "acq_name": str(item.get("acqName", "")).strip(),
                "person_category": str(item.get("personCategory", "")).strip(),
                "tx_type": str(item.get("tdpTransactionType", "")).strip(),
                "acq_mode": str(item.get("acqMode", "")).strip(),
                "quantity": pd.to_numeric(
                    str(item.get("secAcq", "0")).replace(",", ""), errors="coerce"
                ),
                "bef_pct": pd.to_numeric(item.get("befAcqSharesPer"), errors="coerce"),
                "after_pct": pd.to_numeric(item.get("afterAcqSharesPer"), errors="coerce"),
                "intim_date": pd.to_datetime(
                    item.get("intimDt") or item.get("date"), dayfirst=True, errors="coerce"
                ),
            }
        )
    df = pd.DataFrame(rows)
    return df[df["symbol"] != ""].dropna(subset=["intim_date"])


def parse_sast_json(json_path: Path) -> pd.DataFrame:
    """Parse NSE SAST Reg 29 JSON into standardized rows."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    records = raw.get("data", raw) if isinstance(raw, dict) else raw
    if not records:
        return pd.DataFrame()

    rows = []
    for item in records:
        rows.append(
            {
                "symbol": str(item.get("symbol", "")).strip(),
                "acquirer_name": str(item.get("acquirerName", "")).strip(),
                "tx_type": str(item.get("acquisitionMode") or item.get("type", "")).strip(),
                "shares_acq": pd.to_numeric(
                    str(item.get("noOfShareAcq", "0")).replace(",", ""), errors="coerce"
                ),
                "pct_acq": pd.to_numeric(item.get("totAcqSharePer"), errors="coerce"),
                "total_pct_after": pd.to_numeric(item.get("totAfterAcqSharePer"), errors="coerce"),
                "filing_date": pd.to_datetime(
                    item.get("reg29Date") or item.get("timestamp"), dayfirst=True, errors="coerce"
                ),
            }
        )
    df = pd.DataFrame(rows)
    return df[df["symbol"] != ""].dropna(subset=["filing_date"])


def parse_shp_json(json_path: Path, symbol: str) -> pd.DataFrame:
    """Parse NSE Shareholding Pattern JSON into quarterly promoter/public percentages."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else raw.get("data", [])
    if not records:
        return pd.DataFrame()

    rows = []
    for item in records:
        rows.append(
            {
                "symbol": symbol.strip().upper(),
                "as_of_date": pd.to_datetime(item.get("date"), dayfirst=True, errors="coerce"),
                "promoter_pct": pd.to_numeric(item.get("pr_and_prgrp"), errors="coerce"),
                "public_pct": pd.to_numeric(item.get("publicVal"), errors="coerce"),
                "employee_trust_pct": pd.to_numeric(item.get("employeeTrusts"), errors="coerce"),
            }
        )
    df = pd.DataFrame(rows).dropna(subset=["as_of_date"])
    return df.sort_values("as_of_date", ascending=False).reset_index(drop=True)


def _refresh_view(view_name: str, parquet_dir: Path, db_path: Path = DUCKDB_PATH) -> None:
    if not list(parquet_dir.glob("*.parquet")):
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_glob = str(parquet_dir / "*.parquet").replace("\\", "/")
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{parquet_glob}');"
        )


def run_corporate_disclosures_ingestion(
    lookback_days: int = 30,
    tag_date: date | None = None,
    force: bool = False,
) -> None:
    """Fetch recent Insider Trading (PIT) and SAST disclosures and update DuckDB views."""
    client = NSEClient()
    to_dt = tag_date or date.today()
    from_dt = to_dt - timedelta(days=lookback_days)

    try:
        pit_json = client.download_pit_disclosures(from_dt, to_dt, force=force)
        pit_df = parse_pit_json(pit_json)
        if not pit_df.empty:
            PIT_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
            out_p = PIT_PARQUET_DIR / f"pit_{to_dt.strftime('%Y%m%d')}.parquet"
            pit_df.to_parquet(out_p, index=False)
            _refresh_view("pit_data", PIT_PARQUET_DIR)
            print(f"[PIT OK] {len(pit_df)} rows -> {out_p.name}")
    except Exception as exc:
        print(f"[PIT WARN] {exc}")

    time.sleep(2.0)

    try:
        sast_json = client.download_sast_disclosures(from_dt, to_dt, force=force)
        sast_df = parse_sast_json(sast_json)
        if not sast_df.empty:
            SAST_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
            out_p = SAST_PARQUET_DIR / f"sast_{to_dt.strftime('%Y%m%d')}.parquet"
            sast_df.to_parquet(out_p, index=False)
            _refresh_view("sast_data", SAST_PARQUET_DIR)
            print(f"[SAST OK] {len(sast_df)} rows -> {out_p.name}")
    except Exception as exc:
        print(f"[SAST WARN] {exc}")


def fetch_and_cache_shp(symbol: str, force: bool = False) -> pd.DataFrame:
    """Fetch and cache quarterly Shareholding Pattern for a single symbol on demand."""
    clean_sym = symbol.strip().upper()
    SHP_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = SHP_PARQUET_DIR / f"shp_{clean_sym}.parquet"
    if parquet_path.exists() and not force:
        return pd.read_parquet(parquet_path)

    client = NSEClient()
    raw_json = client.download_shareholding_pattern(clean_sym, force=force)
    df = parse_shp_json(raw_json, clean_sym)
    if not df.empty:
        df.to_parquet(parquet_path, index=False)
        _refresh_view("shp_data", SHP_PARQUET_DIR)
    return df
