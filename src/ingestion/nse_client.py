import io
import zipfile
from datetime import date
from pathlib import Path

import requests

from urllib.parse import quote

from config.settings import (
    CAP_BUCKET_FILES,
    NIFTY500_CSV,
    NSE_BHAVCOPY_UDIFF_URL,
    NSE_BLOCK_DEALS_URL,
    NSE_BULK_DEALS_URL,
    NSE_DELIVERY_URL,
    NSE_FIIDII_API_URL,
    NSE_FO_BHAVCOPY_URL,
    NSE_HOME_URL,
    NSE_INDEX_CLOSE_URL,
    NSE_NIFTY500_URL,
    NSE_OPTION_CHAIN_URL,
    NSE_PIT_API_URL,
    NSE_SAST_API_URL,
    NSE_SHP_API_URL,
    NSE_TOTAL_MARKET_URL,
    RAW_DIR,
    REFERENCE_DIR,
    REQUEST_HEADERS,
    TOTAL_MARKET_CSV,
)


class NSEClient:
    """Downloads NSE EOD Bhavcopy (UDiFF), Delivery data, and Nifty 500 constituents."""

    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(REQUEST_HEADERS)
        self._initialized = False

    def _ensure_session(self) -> None:
        if not self._initialized:
            resp = self.session.get(NSE_HOME_URL, timeout=self.timeout)
            resp.raise_for_status()
            self._initialized = True

    def download_nifty500_list(self, force: bool = False) -> Path:
        """Download the latest Nifty 500 constituents & industry mapping CSV."""
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        if NIFTY500_CSV.exists() and not force:
            return NIFTY500_CSV

        self._ensure_session()
        resp = self.session.get(NSE_NIFTY500_URL, timeout=self.timeout)
        resp.raise_for_status()
        NIFTY500_CSV.write_bytes(resp.content)
        return NIFTY500_CSV

    def download_total_market_list(self, force: bool = False) -> Path:
        """Download the latest Nifty Total Market (750) constituents & industry mapping CSV."""
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        if TOTAL_MARKET_CSV.exists() and not force:
            return TOTAL_MARKET_CSV

        self._ensure_session()
        resp = self.session.get(NSE_TOTAL_MARKET_URL, timeout=self.timeout)
        resp.raise_for_status()
        TOTAL_MARKET_CSV.write_bytes(resp.content)
        return TOTAL_MARKET_CSV

    def download_cap_bucket_lists(self, force: bool = False) -> dict[str, Path]:
        """Download Large, Mid, Small, and Micro Cap index constituent CSVs."""
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for label, (out_path, url) in CAP_BUCKET_FILES.items():
            if not out_path.exists() or force:
                self._ensure_session()
                resp = self.session.get(url, timeout=self.timeout)
                resp.raise_for_status()
                out_path.write_bytes(resp.content)
            paths[label] = out_path
        return paths

    def download_bhavcopy(self, trade_date: date, force: bool = False) -> Path:
        """Download and extract UDiFF Bhavcopy CSV for a given trade date."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        date_str = trade_date.strftime("%Y%m%d")
        out_path = RAW_DIR / f"bhavcopy_{date_str}.csv"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_BHAVCOPY_UDIFF_URL.format(date_str=date_str)
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found inside Bhavcopy zip for {trade_date}")
            out_path.write_bytes(zf.read(csv_names[0]))

        return out_path

    def download_delivery_data(self, trade_date: date, force: bool = False) -> Path:
        """Download sec_bhavdata_full CSV containing delivery quantity and percentage."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        date_ddmmyyyy = trade_date.strftime("%d%m%Y")
        date_str = trade_date.strftime("%Y%m%d")
        out_path = RAW_DIR / f"delivery_{date_str}.csv"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_DELIVERY_URL.format(date_ddmmyyyy=date_ddmmyyyy)
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_index_close(self, trade_date: date, force: bool = False) -> Path:
        """Download ind_close_all CSV containing EOD values for all NSE indices."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        date_ddmmyyyy = trade_date.strftime("%d%m%Y")
        date_str = trade_date.strftime("%Y%m%d")
        out_path = RAW_DIR / f"indices_{date_str}.csv"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_INDEX_CLOSE_URL.format(date_ddmmyyyy=date_ddmmyyyy)
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_bulk_deals(self, tag_date: date | None = None, force: bool = False) -> Path:
        """Download latest NSE Bulk Deals CSV from archives."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        d = tag_date or date.today()
        out_path = RAW_DIR / f"bulk_{d.strftime('%Y%m%d')}.csv"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        resp = self.session.get(NSE_BULK_DEALS_URL, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_block_deals(self, tag_date: date | None = None, force: bool = False) -> Path:
        """Download latest NSE Block Deals CSV from archives."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        d = tag_date or date.today()
        out_path = RAW_DIR / f"block_{d.strftime('%Y%m%d')}.csv"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        resp = self.session.get(NSE_BLOCK_DEALS_URL, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_fiidii(self, tag_date: date | None = None, force: bool = False) -> Path:
        """Download latest NSE FII/DII daily cash flow JSON."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        d = tag_date or date.today()
        out_path = RAW_DIR / f"fiidii_{d.strftime('%Y%m%d')}.json"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        resp = self.session.get(NSE_FIIDII_API_URL, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_pit_disclosures(
        self,
        from_date: date,
        to_date: date,
        force: bool = False,
    ) -> Path:
        """Download NSE Insider Trading (PIT) disclosures JSON for a date range."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RAW_DIR / f"pit_{to_date.strftime('%Y%m%d')}.json"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_PIT_API_URL.format(
            from_dt=from_date.strftime("%d-%m-%Y"),
            to_dt=to_date.strftime("%d-%m-%Y"),
        )
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_sast_disclosures(
        self,
        from_date: date,
        to_date: date,
        force: bool = False,
    ) -> Path:
        """Download NSE SAST Reg 29 disclosures JSON for a date range."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RAW_DIR / f"sast_{to_date.strftime('%Y%m%d')}.json"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_SAST_API_URL.format(
            from_dt=from_date.strftime("%d-%m-%Y"),
            to_dt=to_date.strftime("%d-%m-%Y"),
        )
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_shareholding_pattern(self, symbol: str, force: bool = False) -> Path:
        """Download quarterly Shareholding Pattern JSON for a single symbol."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        clean_sym = symbol.strip().upper()
        out_path = RAW_DIR / f"shp_{clean_sym}.json"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_SHP_API_URL.format(symbol=quote(clean_sym))
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path

    def download_fo_bhavcopy(self, trade_date: date, force: bool = False) -> Path:
        """Download and extract UDiFF F&O Bhavcopy CSV for a given trade date."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        date_str = trade_date.strftime("%Y%m%d")
        out_path = RAW_DIR / f"fo_bhavcopy_{date_str}.csv"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_FO_BHAVCOPY_URL.format(date_str=date_str)
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV found inside F&O Bhavcopy zip for {trade_date}")
            out_path.write_bytes(zf.read(csv_names[0]))

        return out_path

    def download_option_chain(self, symbol: str, tag_date: date | None = None, force: bool = False) -> Path:
        """Download Option Chain JSON for a single F&O symbol (on-demand)."""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        clean_sym = symbol.strip().upper()
        d = tag_date or date.today()
        out_path = RAW_DIR / f"oc_{clean_sym}_{d.strftime('%Y%m%d')}.json"
        if out_path.exists() and not force:
            return out_path

        self._ensure_session()
        url = NSE_OPTION_CHAIN_URL.format(symbol=quote(clean_sym))
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
        return out_path
