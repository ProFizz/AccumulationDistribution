import json
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from config.settings import DEALS_PARQUET_DIR, DUCKDB_PATH, FIIDII_PARQUET_DIR
from src.ingestion.nse_client import NSEClient


def parse_deals_csv(csv_path: Path, deal_kind: str) -> pd.DataFrame:
    """Parse NSE Bulk or Block deals CSV into standardized columns."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return pd.DataFrame()

    # Handle minor column name variations across NSE bulk/block CSVs
    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low == "date":
            rename_map[col] = "deal_date"
        elif low == "symbol":
            rename_map[col] = "symbol"
        elif "client" in low:
            rename_map[col] = "client_name"
        elif "buy" in low and "sell" in low:
            rename_map[col] = "deal_type"
        elif "quantity" in low:
            rename_map[col] = "quantity"
        elif "price" in low:
            rename_map[col] = "price"

    out = df[list(rename_map.keys())].rename(columns=rename_map).copy()
    out["deal_date"] = pd.to_datetime(out["deal_date"], dayfirst=True, errors="coerce")
    out["symbol"] = out["symbol"].astype(str).str.strip()
    out["client_name"] = out["client_name"].astype(str).str.strip()
    out["deal_type"] = out["deal_type"].astype(str).str.strip().str.upper()
    out["quantity"] = pd.to_numeric(
        out["quantity"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    out["price"] = pd.to_numeric(
        out["price"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    out["deal_kind"] = deal_kind
    return out.dropna(subset=["deal_date", "symbol"])


def parse_fiidii_json(json_path: Path) -> pd.DataFrame:
    """Parse NSE fiidiiTradeReact JSON into standardized FII/DII cash flow rows."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not raw:
        return pd.DataFrame()

    rows = []
    for item in raw:
        rows.append(
            {
                "trade_date": pd.to_datetime(item.get("date"), dayfirst=True, errors="coerce"),
                "category": str(item.get("category", "")).strip(),
                "buy_value_cr": pd.to_numeric(
                    str(item.get("buyValue", "0")).replace(",", ""), errors="coerce"
                ),
                "sell_value_cr": pd.to_numeric(
                    str(item.get("sellValue", "0")).replace(",", ""), errors="coerce"
                ),
                "net_value_cr": pd.to_numeric(
                    str(item.get("netValue", "0")).replace(",", ""), errors="coerce"
                ),
            }
        )
    df = pd.DataFrame(rows)
    return df.dropna(subset=["trade_date"])


def _refresh_view(view_name: str, parquet_dir: Path, db_path: Path = DUCKDB_PATH) -> None:
    if not list(parquet_dir.glob("*.parquet")):
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_glob = str(parquet_dir / "*.parquet").replace("\\", "/")
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{parquet_glob}');"
        )


def run_deals_and_fiidii_ingestion(tag_date: date | None = None, force: bool = False) -> None:
    """Fetch latest Bulk/Block deals and FII/DII cash flow and update DuckDB views."""
    client = NSEClient()
    d = tag_date or date.today()

    # 1. Bulk & Block deals
    deal_frames = []
    for kind, fn in (("BULK", client.download_bulk_deals), ("BLOCK", client.download_block_deals)):
        try:
            raw_csv = fn(tag_date=d, force=force)
            parsed = parse_deals_csv(raw_csv, deal_kind=kind)
            if not parsed.empty:
                deal_frames.append(parsed)
        except Exception as exc:
            print(f"[DEALS WARN] {kind}: {exc}")

    if deal_frames:
        all_deals = pd.concat(deal_frames, ignore_index=True)
        DEALS_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
        for dt, grp in all_deals.groupby(all_deals["deal_date"].dt.strftime("%Y%m%d")):
            out_p = DEALS_PARQUET_DIR / f"deals_{dt}.parquet"
            grp.to_parquet(out_p, index=False)
            print(f"[DEALS OK] {dt} -> {out_p.name} ({len(grp)} rows)")
        _refresh_view("deals_data", DEALS_PARQUET_DIR)

    # 2. FII / DII cash flow
    try:
        raw_json = client.download_fiidii(tag_date=d, force=force)
        fiidii_df = parse_fiidii_json(raw_json)
        if not fiidii_df.empty:
            FIIDII_PARQUET_DIR.mkdir(parents=True, exist_ok=True)
            dt = fiidii_df["trade_date"].max().strftime("%Y%m%d")
            out_p = FIIDII_PARQUET_DIR / f"fiidii_{dt}.parquet"
            fiidii_df.to_parquet(out_p, index=False)
            print(f"[FIIDII OK] {dt} -> {out_p.name}")
            _refresh_view("fiidii_data", FIIDII_PARQUET_DIR)
    except Exception as exc:
        print(f"[FIIDII WARN] {exc}")
