import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

from config.settings import DUCKDB_PATH, EOD_PARQUET_DIR, FO_PARQUET_DIR
from src.ingestion.nse_client import NSEClient


def parse_fo_bhavcopy(csv_path: Path, trade_date: date) -> pd.DataFrame:
    """Aggregate UDiFF F&O Bhavcopy into per-symbol Futures OI and Option PCR / OI walls."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return pd.DataFrame()

    df["FinInstrmTp"] = df["FinInstrmTp"].astype(str).str.strip()
    df["TckrSymb"] = df["TckrSymb"].astype(str).str.strip()
    df["OptnTp"] = df.get("OptnTp", pd.Series("", index=df.index)).astype(str).str.strip()

    for col in ("OpnIntrst", "ChngInOpnIntrst", "StrkPric", "TtlTradgVol"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Stock Futures (STF) and Stock Options (STO)
    fut = df[df["FinInstrmTp"] == "STF"]
    opt = df[df["FinInstrmTp"] == "STO"]

    symbols = sorted(set(fut["TckrSymb"]).union(set(opt["TckrSymb"])))
    if not symbols:
        return pd.DataFrame()

    fut_agg = (
        fut.groupby("TckrSymb", as_index=False)
        .agg(fut_oi=("OpnIntrst", "sum"), fut_oi_chg=("ChngInOpnIntrst", "sum"))
        .rename(columns={"TckrSymb": "symbol"})
    )

    ce = opt[opt["OptnTp"] == "CE"]
    pe = opt[opt["OptnTp"] == "PE"]

    ce_agg = ce.groupby("TckrSymb", as_index=False).agg(call_oi=("OpnIntrst", "sum")).rename(
        columns={"TckrSymb": "symbol"}
    )
    pe_agg = pe.groupby("TckrSymb", as_index=False).agg(put_oi=("OpnIntrst", "sum")).rename(
        columns={"TckrSymb": "symbol"}
    )

    # Strike with max Call OI (resistance) and max Put OI (support) across expiries
    ce_strikes = ce.groupby(["TckrSymb", "StrkPric"], as_index=False)["OpnIntrst"].sum()
    max_ce = (
        ce_strikes.sort_values("OpnIntrst", ascending=False)
        .drop_duplicates("TckrSymb")
        .rename(columns={"TckrSymb": "symbol", "StrkPric": "max_call_oi_strike"})[["symbol", "max_call_oi_strike"]]
    )

    pe_strikes = pe.groupby(["TckrSymb", "StrkPric"], as_index=False)["OpnIntrst"].sum()
    max_pe = (
        pe_strikes.sort_values("OpnIntrst", ascending=False)
        .drop_duplicates("TckrSymb")
        .rename(columns={"TckrSymb": "symbol", "StrkPric": "max_put_oi_strike"})[["symbol", "max_put_oi_strike"]]
    )

    out = pd.DataFrame({"symbol": symbols})
    out = (
        out.merge(fut_agg, on="symbol", how="left")
        .merge(ce_agg, on="symbol", how="left")
        .merge(pe_agg, on="symbol", how="left")
        .merge(max_ce, on="symbol", how="left")
        .merge(max_pe, on="symbol", how="left")
    )

    for col in ("fut_oi", "fut_oi_chg", "call_oi", "put_oi"):
        out[col] = out[col].fillna(0.0)

    prev_oi = (out["fut_oi"] - out["fut_oi_chg"]).replace(0, np.nan)
    out["fut_oi_chg_pct"] = ((out["fut_oi_chg"] / prev_oi) * 100.0).round(2)
    out["pcr_oi"] = (out["put_oi"] / out["call_oi"].replace(0, np.nan)).round(2)
    out["trade_date"] = pd.Timestamp(trade_date)
    return out


def refresh_fo_duckdb_view(
    db_path: Path = DUCKDB_PATH,
    parquet_dir: Path = FO_PARQUET_DIR,
) -> None:
    """Create or replace DuckDB view over all processed F&O Parquet files."""
    if not list(parquet_dir.glob("*.parquet")):
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_glob = str(parquet_dir / "*.parquet").replace("\\", "/")
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"CREATE OR REPLACE VIEW fo_data AS SELECT * FROM read_parquet('{parquet_glob}');"
        )


def run_fo_ingestion(
    trade_date: date,
    force: bool = False,
    refresh_view: bool = True,
) -> Path:
    """Download, aggregate, and store F&O Bhavcopy summary for a single trade date."""
    client = NSEClient()
    raw_path = client.download_fo_bhavcopy(trade_date, force=force)
    df = parse_fo_bhavcopy(raw_path, trade_date)

    FO_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = FO_PARQUET_DIR / f"fo_{trade_date.strftime('%Y%m%d')}.parquet"
    df.to_parquet(out_parquet, index=False)

    if refresh_view:
        refresh_fo_duckdb_view()
    return out_parquet


def get_latest_fo_date(parquet_dir: Path = FO_PARQUET_DIR) -> date | None:
    if not parquet_dir.exists():
        return None
    dates: list[date] = []
    for path in parquet_dir.glob("fo_*.parquet"):
        stem = path.stem.removeprefix("fo_")
        if len(stem) == 8 and stem.isdigit():
            dates.append(datetime.strptime(stem, "%Y%m%d").date())
    return max(dates) if dates else None


def _get_latest_eod_date(eod_dir: Path = EOD_PARQUET_DIR) -> date | None:
    if not eod_dir.exists():
        return None
    dates: list[date] = []
    for path in eod_dir.glob("eod_*.parquet"):
        stem = path.stem.removeprefix("eod_")
        if len(stem) == 8 and stem.isdigit():
            dates.append(datetime.strptime(stem, "%Y%m%d").date())
    return max(dates) if dates else None


def sync_fo_to_latest(
    end_date: date | None = None,
    lookback_if_empty: int = 25,
    force: bool = False,
    delay: float = 0.8,
) -> tuple[int, int]:
    """Catch up missing F&O Bhavcopy days up to end_date."""
    target_end = end_date or date.today()
    latest = get_latest_fo_date()
    if latest is not None:
        start_date = latest + timedelta(days=1)
    else:
        anchor = _get_latest_eod_date() or target_end
        start_date = anchor - timedelta(days=lookback_if_empty)

    if start_date > target_end:
        return (0, 0)

    ingested = 0
    skipped = 0
    current = start_date

    while current <= target_end:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        out_parquet = FO_PARQUET_DIR / f"fo_{current.strftime('%Y%m%d')}.parquet"
        if out_parquet.exists() and not force:
            skipped += 1
            current += timedelta(days=1)
            continue

        try:
            out_path = run_fo_ingestion(current, force=force, refresh_view=False)
            print(f"[FO OK] {current.isoformat()} -> {out_path.name}")
            ingested += 1
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status == 404:
                print(f"[FO SKIP] {current.isoformat()} (holiday or not published yet)")
            else:
                print(f"[FO WARN] {current.isoformat()} HTTP {status}: {exc}")
            skipped += 1
        except Exception as exc:
            print(f"[FO ERROR] {current.isoformat()}: {exc}")
            skipped += 1

        if current < target_end and delay > 0:
            time.sleep(delay)
        current += timedelta(days=1)

    if ingested > 0:
        refresh_fo_duckdb_view()

    return (ingested, skipped)


def fetch_option_chain_snapshot(symbol: str, force: bool = False) -> pd.DataFrame:
    """Fetch near-expiry strike-by-strike Option Chain (OI & IV) for a single F&O stock."""
    client = NSEClient()
    raw_json = client.download_option_chain(symbol, force=force)
    payload = json.loads(raw_json.read_text(encoding="utf-8"))
    records = payload.get("records", {}).get("data", [])
    if not records:
        return pd.DataFrame()

    rows = []
    for rec in records:
        strike = rec.get("strikePrice")
        expiry = rec.get("expiryDate")
        ce = rec.get("CE") or {}
        pe = rec.get("PE") or {}
        rows.append(
            {
                "expiry": expiry,
                "strike": strike,
                "ce_oi": ce.get("openInterest", 0),
                "ce_chg_oi": ce.get("changeinOpenInterest", 0),
                "ce_iv": ce.get("impliedVolatility", 0),
                "pe_oi": pe.get("openInterest", 0),
                "pe_chg_oi": pe.get("changeinOpenInterest", 0),
                "pe_iv": pe.get("impliedVolatility", 0),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    nearest_exp = df["expiry"].iloc[0]
    return df[df["expiry"] == nearest_exp].sort_values("strike").reset_index(drop=True)
