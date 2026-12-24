import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.eod_pipeline import run_eod_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill historical NSE EOD + Delivery data across a date range."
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
        default=1.0,
        help="Seconds to pause between trading days (default: 1.0).",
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

    current = start_date
    ingested = 0
    skipped = 0

    while current <= end_date:
        if current.weekday() >= 5:
            current += timedelta(days=1)
            continue

        try:
            out_path = run_eod_ingestion(current, force=args.force)
            print(f"[OK] {current.isoformat()} -> {out_path.name}")
            ingested += 1
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            if status == 404:
                print(f"[SKIP] {current.isoformat()} (holiday or unavailable: HTTP 404)")
            else:
                print(f"[WARN] {current.isoformat()} HTTP {status}: {exc}")
            skipped += 1
        except Exception as exc:
            print(f"[ERROR] {current.isoformat()}: {exc}")
            skipped += 1

        if current < end_date and args.delay > 0:
            time.sleep(args.delay)
        current += timedelta(days=1)

    print(f"Backfill done: {ingested} ingested, {skipped} skipped.")


if __name__ == "__main__":
    main()
