import io
import os
import shutil
import tarfile
from pathlib import Path

import duckdb
import requests

from config.settings import (
    BASE_DIR,
    DATA_DIR,
    DEALS_PARQUET_DIR,
    DUCKDB_PATH,
    EOD_PARQUET_DIR,
    FIIDII_PARQUET_DIR,
    FO_PARQUET_DIR,
    INDEX_PARQUET_DIR,
    PIT_PARQUET_DIR,
    SAST_PARQUET_DIR,
    SHP_PARQUET_DIR,
)

DATA_ARCHIVE_URL = (
    "https://github.com/ProFizz/AccumulationDistribution/archive/refs/heads/{branch}.tar.gz"
)

VIEW_DIRS = (
    ("eod_data", EOD_PARQUET_DIR),
    ("index_data", INDEX_PARQUET_DIR),
    ("deals_data", DEALS_PARQUET_DIR),
    ("fiidii_data", FIIDII_PARQUET_DIR),
    ("pit_data", PIT_PARQUET_DIR),
    ("sast_data", SAST_PARQUET_DIR),
    ("shp_data", SHP_PARQUET_DIR),
    ("fo_data", FO_PARQUET_DIR),
)


def rebuild_all_duckdb_views(db_path: Path = DUCKDB_PATH) -> int:
    """Create or replace DuckDB views for every non-empty processed Parquet directory."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    created = 0
    with duckdb.connect(str(db_path)) as con:
        for view_name, parquet_dir in VIEW_DIRS:
            if parquet_dir.exists() and list(parquet_dir.glob("*.parquet")):
                parquet_glob = str(parquet_dir / "*.parquet").replace("\\", "/")
                con.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{parquet_glob}');"
                )
                created += 1
    return created


def download_data_branch_snapshot(
    branch: str = "data",
    target_base: Path = BASE_DIR,
    timeout: int = 60,
) -> bool:
    """Download data/processed and data/reference from the GitHub data branch."""
    url = os.environ.get("NSE_DATA_ARCHIVE_URL", DATA_ARCHIVE_URL.format(branch=branch))
    resp = requests.get(url, timeout=timeout)
    if resp.status_code == 404:
        return False
    resp.raise_for_status()

    extract_root = target_base / ".tmp_data_extract"
    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
            tf.extractall(extract_root)

        extracted_dirs = [p for p in extract_root.iterdir() if p.is_dir()]
        if not extracted_dirs:
            return False
        repo_root = extracted_dirs[0]
        src_data = repo_root / "data"
        if not src_data.exists():
            return False

        for sub in ("processed", "reference"):
            src_sub = src_data / sub
            dst_sub = DATA_DIR / sub
            if src_sub.exists():
                dst_sub.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)
        return True
    finally:
        shutil.rmtree(extract_root, ignore_errors=True)


def ensure_cloud_data(force_refresh: bool = False) -> bool:
    """Ensure processed Parquet data and DuckDB views exist (downloads from data branch if missing)."""
    has_local_eod = EOD_PARQUET_DIR.exists() and any(EOD_PARQUET_DIR.glob("eod_*.parquet"))
    if has_local_eod and DUCKDB_PATH.exists() and not force_refresh:
        return True

    if not has_local_eod or force_refresh:
        ok = download_data_branch_snapshot()
        if not ok and not has_local_eod:
            return False

    rebuild_all_duckdb_views()
    return True
