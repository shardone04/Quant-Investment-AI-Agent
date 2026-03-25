"""
Quant Agent - Phase 2: Data Pipeline Configuration
"""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

# ─── Base Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VERSIONED_DIR = DATA_DIR / "versioned"
LOGS_DIR = BASE_DIR / "logs"

for d in [RAW_DIR, PROCESSED_DIR, VERSIONED_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─── API Keys (via .env) ──────────────────────────────────────────────────────
FRED_API_KEY: str = os.getenv("FRED_API_KEY", "your_fred_api_key_here")
NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "your_news_api_key_here")
ALPHA_VANTAGE_KEY: str = os.getenv("ALPHA_VANTAGE_KEY", "your_alpha_vantage_key_here")


# ─── Yahoo Finance Config ─────────────────────────────────────────────────────
@dataclass
class YFinanceConfig:
    default_tickers: List[str] = field(default_factory=lambda: [
        "SPY", "QQQ", "IWM",          # ETFs
        "AAPL", "MSFT", "GOOGL",       # Mega-cap tech
        "AMZN", "NVDA", "META",        # Growth
        "BRK-B", "JPM", "GS",          # Finance
        "GLD", "TLT", "^VIX",           # Macro proxies
    ])
    default_period: str = "2y"
    default_interval: str = "1d"
    financial_statements: bool = True
    options_data: bool = True
    request_delay: float = 0.5         # seconds between requests


# ─── FRED Config ─────────────────────────────────────────────────────────────
@dataclass
class FREDConfig:
    series_ids: dict = field(default_factory=lambda: {
        # Interest Rates
        "DFF": "Fed Funds Rate",
        "DGS10": "10Y Treasury Yield",
        "DGS2": "2Y Treasury Yield",
        "T10Y2Y": "10Y-2Y Yield Spread",
        "T10YIE": "10Y Breakeven Inflation",
        # Economic Activity
        "GDP": "Gross Domestic Product",
        "UNRATE": "Unemployment Rate",
        "CPIAUCSL": "CPI All Items",
        "CPILFESL": "Core CPI",
        "PCEPI": "PCE Price Index",
        "INDPRO": "Industrial Production",
        "PAYEMS": "Nonfarm Payrolls",
        # Credit & Liquidity
        "BAMLH0A0HYM2": "HY Credit Spread",
        "BAMLC0A0CM": "IG Credit Spread",
        "M2SL": "M2 Money Supply",
        "DEXUSEU": "EUR/USD Exchange Rate",
        # Sentiment / Leading
        "UMCSENT": "U Michigan Consumer Sentiment",
        "VIXCLS": "CBOE VIX",
    })
    observation_start: str = "2010-01-01"
    frequency: Optional[str] = None    # None = native frequency


# ─── News API Config ──────────────────────────────────────────────────────────
@dataclass
class NewsConfig:
    sources: List[str] = field(default_factory=lambda: [
        "bloomberg", "reuters", "the-wall-street-journal",
        "financial-times", "cnbc", "business-insider",
    ])
    keywords: List[str] = field(default_factory=lambda: [
        "Federal Reserve", "interest rates", "inflation",
        "recession", "earnings", "stock market",
        "S&P 500", "NASDAQ", "cryptocurrency",
    ])
    language: str = "en"
    page_size: int = 100
    lookback_days: int = 30
    sentiment_model: str = "vader"     # "vader" | "transformers"


# ─── Alternative Data Config ──────────────────────────────────────────────────
@dataclass
class AltDataConfig:
    fear_greed_url: str = "https://api.alternative.me/fng/?limit=365&format=json"
    put_call_sources: List[str] = field(default_factory=lambda: ["CBOE", "yfinance"])
    insider_trading: bool = True
    short_interest: bool = True


# ─── Storage Config ───────────────────────────────────────────────────────────
@dataclass
class StorageConfig:
    backend: str = "duckdb"            # "duckdb" | "parquet" | "sqlite"
    db_path: Path = DATA_DIR / "quant_data.duckdb"
    parquet_dir: Path = VERSIONED_DIR
    compression: str = "snappy"
    partition_by: List[str] = field(default_factory=lambda: ["year", "month"])
    version_strategy: str = "timestamp" # "timestamp" | "semver" | "hash"


# ─── Pipeline Config ──────────────────────────────────────────────────────────
@dataclass
class PipelineConfig:
    yfinance: YFinanceConfig = field(default_factory=YFinanceConfig)
    fred: FREDConfig = field(default_factory=FREDConfig)
    news: NewsConfig = field(default_factory=NewsConfig)
    altdata: AltDataConfig = field(default_factory=AltDataConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    # Scheduling
    schedule_interval_minutes: int = 60
    market_hours_only: bool = False

    # Quality
    max_missing_pct: float = 0.20      # reject if >20% missing
    outlier_std_threshold: float = 5.0


# ─── Singleton ────────────────────────────────────────────────────────────────
CONFIG = PipelineConfig()
