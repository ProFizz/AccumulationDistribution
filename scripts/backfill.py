import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EOD_PARQUET_DIR, INDEX_PARQUET_DIR
from src.ingestion.eod_pipeline import refresh_duckdb_view, run_eod_ingestion
from src.ingestion.index_pipeline import refresh_index_duckdb_view, run_index_ingestion
from src.ingestion.nse_client import NSEClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill historical NSE EOD + Delivery + Index data across a date range."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=120,
        help="Number of calendar days back from --end to backfill (default: 120).",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Optional start date in YYYY-MM-DD format (overrides --days).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=date.today().isoformat(),
        help="End date in YYYY-MM-DD format (default: today).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to pause between trading days (default: 2.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw files even if they already exist locally.",
    )
    args = parser.parse_args()

    end_date = datetime.strptime(args.end, "%Y-%m-%d").date()
    start_date = (
        datetime.strptime(args.start, "%Y-%m-%d").date()
        if args.start
        else end_date - timedelta(days=args.days)
    )

    client = NSEClient()
    current = start_date
    ingested = 0
    idx_ingested = 0
    skipped = 0

    while current <= end_date:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        eod_parquet = EOD_PARQUET_DIR / f"eod_{current.strftime('%Y%m%d')}.parquet"
        idx_parquet = INDEX_PARQUET_DIR / f"indices_{current.strftime('%Y%m%d')}.parquet"
        did_network = False

        if not eod_parquet.exists() or args.force:
            try:
                out_path = run_eod_ingestion(
                    current, force=args.force, refresh_view=False, client=client
                )
                print(f"[OK] {current.isoformat()} -> {out_path.name}")
                ingested += 1
                did_network = True
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                if status in (403, 429):
                    print(f"[STOP] {current.isoformat()} HTTP {status} — failing fast to avoid block.")
                    break
                if status == 404:
                    print(f"[SKIP] {current.isoformat()} (holiday or unavailable: HTTP 404)")
                else:
                    print(f"[WARN] {current.isoformat()} HTTP {status}: {exc}")
                skipped += 1
                did_network = True
            except Exception as exc:
                print(f"[ERROR] {current.isoformat()}: {exc}")
                skipped += 1
                did_network = True

        if (not idx_parquet.exists() or args.force) and eod_parquet.exists():
            try:
                idx_path = run_index_ingestion(
                    current, force=args.force, refresh_view=False, client=client
                )
                print(f"[INDEX OK] {current.isoformat()} -> {idx_path.name}")
                idx_ingested += 1
                did_network = True
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                if status in (403, 429):
                    print(f"[STOP] {current.isoformat()} HTTP {status} on Index — failing fast.")
                    break
                if status != 404:
                    print(f"[INDEX WARN] {current.isoformat()} HTTP {status}: {exc}")
                did_network = True
            except Exception as exc:
                print(f"[INDEX WARN] {current.isoformat()}: {exc}")
                did_network = True

        if did_network and current < end_date and args.delay > 0:
            time.sleep(args.delay)
        current += timedelta(days=1)

    if ingested > 0:
        refresh_duckdb_view()
    if idx_ingested > 0:
        refresh_index_duckdb_view()

    print(f"Backfill done: {ingested} EOD ingested, {idx_ingested} Index ingested, {skipped} skipped.")


if __name__ == "__main__":
    main()
