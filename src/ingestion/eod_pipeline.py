import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import requests

from config.settings import (
    ALLOWED_SERIES,
    CAP_BUCKET_FILES,
    DUCKDB_PATH,
    EOD_PARQUET_DIR,
    NIFTY500_CSV,
    TOTAL_MARKET_CSV,
)
from src.ingestion.nse_client import NSEClient


def load_nifty500_universe(csv_path: Path = NIFTY500_CSV) -> pd.DataFrame:
    """Load index constituent symbols and their NSE Industry/Sector mapping."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df[["Symbol", "Company Name", "Industry"]].rename(
        columns={"Symbol": "symbol", "Company Name": "company_name", "Industry": "industry"}
    )
    df["symbol"] = df["symbol"].astype(str).str.strip()
    return df.drop_duplicates(subset=["symbol"])


def load_universe_mapping(
    total_market_csv: Path = TOTAL_MARKET_CSV,
    nifty500_csv: Path = NIFTY500_CSV,
) -> pd.DataFrame:
    """Build combined sector/industry mapping from Nifty Total Market (750) and Nifty 500."""
    n500 = load_nifty500_universe(nifty500_csv)
    n500["in_nifty500"] = True

    if total_market_csv.exists():
        tm = load_nifty500_universe(total_market_csv)
        tm["in_total_market"] = True
        combined = tm.merge(
            n500[["symbol", "in_nifty500"]],
            on="symbol",
            how="outer",
        )
        # Fill any symbol only present in Nifty 500
        if combined["company_name"].isna().any():
            n500_idx = n500.set_index("symbol")
            missing_mask = combined["company_name"].isna()
            combined.loc[missing_mask, "company_name"] = combined.loc[missing_mask, "symbol"].map(
                n500_idx["company_name"]
            )
            combined.loc[missing_mask, "industry"] = combined.loc[missing_mask, "symbol"].map(
                n500_idx["industry"]
            )
        combined["in_nifty500"] = combined["in_nifty500"].fillna(False).astype(bool)
        combined["in_total_market"] = combined["in_total_market"].fillna(False).astype(bool)
        return combined

    n500["in_total_market"] = True
    return n500


def load_cap_bucket_mapping(cap_paths: dict[str, Path] | None = None) -> pd.DataFrame:
    """Map NSE symbols to Large Cap / Mid Cap / Small Cap / Micro Cap buckets."""
    sources = cap_paths or {k: v[0] for k, v in CAP_BUCKET_FILES.items()}
    seen: dict[str, str] = {}
    for label in ("Large Cap", "Mid Cap", "Small Cap", "Micro Cap"):
        path = sources.get(label)
        if path and path.exists():
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            if "Symbol" in df.columns:
                for sym in df["Symbol"].astype(str).str.strip():
                    if sym and sym not in seen:
                        seen[sym] = label
    if not seen:
        return pd.DataFrame(columns=["symbol", "cap_bucket"])
    return pd.DataFrame([{"symbol": k, "cap_bucket": v} for k, v in seen.items()])


def parse_bhavcopy(bhavcopy_path: Path) -> pd.DataFrame:
    """Parse UDiFF Bhavcopy CSV and standardize OHLCV columns for allowed series."""
    df = pd.read_csv(bhavcopy_path)
    df.columns = [c.strip() for c in df.columns]

    df["SctySrs"] = df["SctySrs"].astype(str).str.strip()
    df = df[df["SctySrs"].isin(ALLOWED_SERIES)].copy()
    col_map = {
        "TckrSymb": "symbol",
        "SctySrs": "series",
        "OpnPric": "open",
        "HghPric": "high",
        "LwPric": "low",
        "ClsPric": "close",
        "PrvsClsgPric": "prev_close",
        "TtlTradgVol": "volume",
        "TtlTrfVal": "turnover",
        "TtlNbOfTxsExctd": "trades",
    }
    df = df[list(col_map.keys())].rename(columns=col_map)
    df["symbol"] = df["symbol"].astype(str).str.strip()
    return df


def parse_delivery(delivery_path: Path) -> pd.DataFrame:
    """Parse sec_bhavdata_full CSV and extract delivery quantity and percentage."""
    df = pd.read_csv(delivery_path)
    df.columns = [c.strip() for c in df.columns]

    df["SERIES"] = df["SERIES"].astype(str).str.strip()
    df = df[df["SERIES"].isin(ALLOWED_SERIES)].copy()
    df = df[["SYMBOL", "SERIES", "DELIV_QTY", "DELIV_PER"]].rename(
        columns={
            "SYMBOL": "symbol",
            "SERIES": "series",
            "DELIV_QTY": "deliv_qty",
            "DELIV_PER": "deliv_per",
        }
    )
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["deliv_qty"] = pd.to_numeric(df["deliv_qty"], errors="coerce")
    df["deliv_per"] = pd.to_numeric(df["deliv_per"], errors="coerce")
    return df


def refresh_duckdb_view(db_path: Path = DUCKDB_PATH, parquet_dir: Path = EOD_PARQUET_DIR) -> None:
    """Create or replace DuckDB view over all processed EOD Parquet files."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_glob = str(parquet_dir / "*.parquet").replace("\\", "/")
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"CREATE OR REPLACE VIEW eod_data AS SELECT * FROM read_parquet('{parquet_glob}');"
        )


def get_latest_ingested_date(parquet_dir: Path = EOD_PARQUET_DIR) -> date | None:
    """Return the most recent trade_date found in processed Parquet filenames."""
    if not parquet_dir.exists():
        return None
    dates: list[date] = []
    for path in parquet_dir.glob("eod_*.parquet"):
        stem = path.stem.removeprefix("eod_")
        if len(stem) == 8 and stem.isdigit():
            dates.append(datetime.strptime(stem, "%Y%m%d").date())
    return max(dates) if dates else None


def run_eod_ingestion(
    trade_date: date,
    force: bool = False,
    refresh_view: bool = True,
    client: NSEClient | None = None,
) -> Path:
    """Download, merge, and store all allowed-series EOD + Delivery data for a trade date."""
    nse = client or NSEClient()
    nifty_path = nse.download_nifty500_list(force=force)
    tm_path = nse.download_total_market_list(force=force)
    cap_paths = nse.download_cap_bucket_lists(force=force)
    bhav_path = nse.download_bhavcopy(trade_date, force=force)
    deliv_path = nse.download_delivery_data(trade_date, force=force)

    universe_df = load_universe_mapping(total_market_csv=tm_path, nifty500_csv=nifty_path)
    cap_df = load_cap_bucket_mapping(cap_paths)
    bhav_df = parse_bhavcopy(bhav_path)
    deliv_df = parse_delivery(deliv_path)

    merged = (
        bhav_df.merge(deliv_df, on=["symbol", "series"], how="left")
        .merge(universe_df, on="symbol", how="left")
        .merge(cap_df, on="symbol", how="left")
    )
    merged["in_nifty500"] = merged["in_nifty500"].fillna(False).astype(bool)
    merged["in_total_market"] = merged["in_total_market"].fillna(False).astype(bool)
    merged["cap_bucket"] = merged["cap_bucket"].fillna("Other")
    merged["trade_date"] = pd.Timestamp(trade_date)

    column_order = [
        "trade_date",
        "symbol",
        "series",
        "company_name",
        "industry",
        "cap_bucket",
        "in_nifty500",
        "in_total_market",
        "open",
        "high",
        "low",
        "close",
        "prev_close",
        "volume",
        "turnover",
        "trades",
        "deliv_qty",
        "deliv_per",
    ]
    merged = merged[column_order]

    EOD_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = EOD_PARQUET_DIR / f"eod_{trade_date.strftime('%Y%m%d')}.parquet"
    merged.to_parquet(out_parquet, index=False)

    if refresh_view:
        refresh_duckdb_view()
    return out_parquet


def retag_existing_parquets(
    parquet_dir: Path = EOD_PARQUET_DIR,
    force_download: bool = False,
) -> int:
    """Re-apply Nifty Total Market, Nifty 500, and Cap Bucket tags to all existing EOD Parquet files."""
    client = NSEClient()
    nifty_path = client.download_nifty500_list(force=force_download)
    tm_path = client.download_total_market_list(force=force_download)
    cap_paths = client.download_cap_bucket_lists(force=force_download)
    universe_df = load_universe_mapping(total_market_csv=tm_path, nifty500_csv=nifty_path)
    cap_df = load_cap_bucket_mapping(cap_paths)

    files = sorted(parquet_dir.glob("eod_*.parquet"))
    for path in files:
        df = pd.read_parquet(path)
        df = df.drop(
            columns=[
                c
                for c in ("company_name", "industry", "cap_bucket", "in_nifty500", "in_total_market")
                if c in df.columns
            ]
        )
        df = df.merge(universe_df, on="symbol", how="left").merge(cap_df, on="symbol", how="left")
        df["in_nifty500"] = df["in_nifty500"].fillna(False).astype(bool)
        df["in_total_market"] = df["in_total_market"].fillna(False).astype(bool)
        df["cap_bucket"] = df["cap_bucket"].fillna("Other")
        df.to_parquet(path, index=False)

    if files:
        refresh_duckdb_view(parquet_dir=parquet_dir)
    return len(files)


def sync_to_latest(
    end_date: date | None = None,
    force: bool = False,
    delay: float = 0.8,
) -> tuple[int, int]:
    """Catch up all missing trading days from the latest ingested date through end_date."""
    target_end = end_date or date.today()
    latest = get_latest_ingested_date()
    start_date = (latest + timedelta(days=1)) if latest is not None else target_end

    if start_date > target_end:
        print(f"Already up to date (latest: {latest.isoformat()}).")
        return (0, 0)

    ingested = 0
    skipped = 0
    current = start_date

    while current <= target_end:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        out_parquet = EOD_PARQUET_DIR / f"eod_{current.strftime('%Y%m%d')}.parquet"
        if out_parquet.exists() and not force:
            skipped += 1
            current += timedelta(days=1)
            continue

        try:
            out_path = run_eod_ingestion(current, force=force, refresh_view=False)
            print(f"[OK] {current.isoformat()} -> {out_path.name}")
            ingested += 1
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status == 404:
                print(f"[SKIP] {current.isoformat()} (holiday or not published yet)")
            else:
                print(f"[WARN] {current.isoformat()} HTTP {status}: {exc}")
            skipped += 1
        except Exception as exc:
            print(f"[ERROR] {current.isoformat()}: {exc}")
            skipped += 1

        if current < target_end and delay > 0:
            time.sleep(delay)
        current += timedelta(days=1)

    if ingested > 0:
        refresh_duckdb_view()

    return (ingested, skipped)
