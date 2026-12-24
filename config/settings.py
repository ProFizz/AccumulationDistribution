from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
DB_DIR = DATA_DIR / "db"

DUCKDB_PATH = DB_DIR / "nse_ad.duckdb"
NIFTY500_CSV = REFERENCE_DIR / "ind_nifty500list.csv"
TOTAL_MARKET_CSV = REFERENCE_DIR / "ind_niftytotalmarket_list.csv"
EOD_PARQUET_DIR = PROCESSED_DIR / "eod"
INDEX_PARQUET_DIR = PROCESSED_DIR / "indices"
DEALS_PARQUET_DIR = PROCESSED_DIR / "deals"
FIIDII_PARQUET_DIR = PROCESSED_DIR / "fiidii"
PIT_PARQUET_DIR = PROCESSED_DIR / "pit"
SAST_PARQUET_DIR = PROCESSED_DIR / "sast"
SHP_PARQUET_DIR = PROCESSED_DIR / "shp"
FO_PARQUET_DIR = PROCESSED_DIR / "fo"

# Universe & Timeframes
DEFAULT_SERIES = "EQ"
ALLOWED_SERIES = ("EQ", "BE")
ROLLING_WINDOWS = (5, 20, 50, 60)

# NSE endpoints
NSE_HOME_URL = "https://www.nseindia.com"
NSE_NIFTY500_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
NSE_TOTAL_MARKET_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv"
)
CAP_BUCKET_FILES = {
    "Large Cap": (
        REFERENCE_DIR / "ind_nifty100list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    ),
    "Mid Cap": (
        REFERENCE_DIR / "ind_niftymidcap150list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    ),
    "Small Cap": (
        REFERENCE_DIR / "ind_niftysmallcap250list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    ),
    "Micro Cap": (
        REFERENCE_DIR / "ind_niftymicrocap250_list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv",
    ),
}
NSE_INDEX_CLOSE_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_close_all_{date_ddmmyyyy}.csv"
)
NSE_BULK_DEALS_URL = "https://nsearchives.nseindia.com/content/equities/bulk.csv"
NSE_BLOCK_DEALS_URL = "https://nsearchives.nseindia.com/content/equities/block.csv"
NSE_FIIDII_API_URL = "https://www.nseindia.com/api/fiidiiTradeReact"
NSE_PIT_API_URL = (
    "https://www.nseindia.com/api/corporates-pit?index=equities&from_date={from_dt}&to_date={to_dt}"
)
NSE_SAST_API_URL = (
    "https://www.nseindia.com/api/corporate-sast-reg29?index=equities&from_date={from_dt}&to_date={to_dt}"
)
NSE_SHP_API_URL = (
    "https://www.nseindia.com/api/corporate-share-holdings-master?index=equities&symbol={symbol}"
)
NSE_FO_BHAVCOPY_URL = (
    "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{date_str}_F_0000.csv.zip"
)
NSE_OPTION_CHAIN_URL = "https://www.nseindia.com/api/option-chain-equities?symbol={symbol}"
NSE_BHAVCOPY_UDIFF_URL = (
    "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{date_str}_F_0000.csv.zip"
)
NSE_DELIVERY_URL = (
    "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{date_ddmmyyyy}.csv"
)

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
