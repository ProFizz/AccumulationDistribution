import argparse
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.corporate_pipeline import run_corporate_disclosures_ingestion
from src.ingestion.deals_fiidii_pipeline import run_deals_and_fiidii_ingestion
from src.ingestion.eod_pipeline import run_eod_ingestion, sync_to_latest
from src.ingestion.fo_pipeline import run_fo_ingestion, sync_fo_to_latest
from src.ingestion.index_pipeline import run_index_ingestion, sync_index_to_latest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync missing NSE EOD + Delivery data up to today, or ingest a specific date."
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Optional specific trade date in YYYY-MM-DD format. If omitted, syncs all missing days up to today.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download raw files even if they already exist locally.",
    )
    args = parser.parse_args()

    if args.date:
        trade_date = datetime.strptime(args.date, "%Y-%m-%d").date()
        out_path = run_eod_ingestion(trade_date, force=args.force)
        print(f"Ingestion complete: {out_path}")
        try:
            idx_path = run_index_ingestion(trade_date, force=args.force)
            print(f"Index ingestion complete: {idx_path}")
        except Exception as exc:
            print(f"[INDEX WARN] {trade_date.isoformat()}: {exc}")
        try:
            fo_path = run_fo_ingestion(trade_date, force=args.force)
            print(f"F&O ingestion complete: {fo_path}")
        except Exception as exc:
            print(f"[FO WARN] {trade_date.isoformat()}: {exc}")
    else:
        ingested, skipped = sync_to_latest(force=args.force)
        print(f"Sync complete: {ingested} ingested, {skipped} skipped.")
        idx_ingested, idx_skipped = sync_index_to_latest(force=args.force)
        print(f"Index sync complete: {idx_ingested} ingested, {idx_skipped} skipped.")
        fo_ingested, fo_skipped = sync_fo_to_latest(force=args.force)
        print(f"F&O sync complete: {fo_ingested} ingested, {fo_skipped} skipped.")

    run_deals_and_fiidii_ingestion(force=args.force)
    run_corporate_disclosures_ingestion(lookback_days=30, force=args.force)


if __name__ == "__main__":
    main()
