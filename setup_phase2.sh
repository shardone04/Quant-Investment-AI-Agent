#!/bin/bash
# ============================================================
#  Quant Agent — Full Project Setup Script
#  Phases: 2 (Data Pipeline) + 3 (Feature Engineering + Data Quality)
#  Usage: bash build_quant_agent.sh
# ============================================================
set -e

echo "🚀 Quant Agent 프로젝트 파일 생성 시작..."

# ── 디렉토리 생성 ────────────────────────────────────────────
mkdir -p config
mkdir -p utils
mkdir -p data_pipeline/collectors
mkdir -p data_pipeline/processors
mkdir -p data_pipeline/storage
mkdir -p data_pipeline/versioning
mkdir -p feature_engineering/technical
mkdir -p feature_engineering/factors
mkdir -p feature_engineering/normalization
mkdir -p feature_engineering/registry
mkdir -p feature_engineering/timeseries
mkdir -p data_quality/survival_bias
mkdir -p data_quality/missing_outlier
mkdir -p data_quality/versioning
mkdir -p data_quality/audit

echo "  📁 디렉토리 생성 완료"

# ── requirements.txt ─────────────────────────────────────────────────────
cat > requirements.txt << 'HEREDOC'
# Quant Agent — Requirements
# Phase 2: Data Pipeline
yfinance>=0.2.36
pandas>=2.1.0
numpy>=1.26.0
pyarrow>=14.0.0
duckdb>=0.9.2
fredapi>=0.5.1
newsapi-python>=0.2.7
requests>=2.31.0
vaderSentiment>=3.3.2
nltk>=3.8.1
loguru>=0.7.2
rich>=13.7.0
tqdm>=4.66.0
schedule>=1.2.1
python-dotenv>=1.0.0
scipy>=1.11.0
# Optional heavy deps (uncomment if needed):
# transformers>=4.36.0
# torch>=2.1.0
# scikit-learn>=1.3.0
HEREDOC

# ── .env.template ─────────────────────────────────────────────────────────
cat > .env.template << 'HEREDOC'
# Quant Agent — Environment Variables
# Copy to .env and fill in your API keys

FRED_API_KEY=your_fred_api_key_here
NEWS_API_KEY=your_news_api_key_here
ALPHA_VANTAGE_KEY=your_alpha_vantage_key_here
HEREDOC


# ── config/__init__.py ──────────────────────────────────────────
cat > config/__init__.py << 'HEREDOC'
HEREDOC

# ── config/settings.py ──────────────────────────────────────────
cat > config/settings.py << 'EOF_QUANT_AGENT_FILE'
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
        "GLD", "TLT", "VIX",           # Macro proxies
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
EOF_QUANT_AGENT_FILE

# ── utils/__init__.py ───────────────────────────────────────────
cat > utils/__init__.py << 'HEREDOC'
HEREDOC

# ── utils/logger.py ─────────────────────────────────────────────
cat > utils/logger.py << 'EOF_QUANT_AGENT_FILE'
"""
Structured logger for Quant Agent pipeline.
Uses loguru with Rich formatting + file rotation.
"""
import sys
from pathlib import Path
from loguru import logger
from rich.logging import RichHandler
import logging

from config.settings import LOGS_DIR


def setup_logger(name: str = "quant_agent", level: str = "INFO") -> "logger":
    """Configure and return a named logger instance."""

    logger.remove()  # Remove default handler

    # ── Console (Rich) ────────────────────────────────────────────────────────
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
               "<level>{message}</level>",
        level=level,
        colorize=True,
    )

    # ── Rotating File ─────────────────────────────────────────────────────────
    log_file = LOGS_DIR / f"{name}.log"
    logger.add(
        str(log_file),
        rotation="100 MB",
        retention="30 days",
        compression="gz",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        enqueue=True,   # Thread-safe
    )

    # ── Error-only file ───────────────────────────────────────────────────────
    error_file = LOGS_DIR / f"{name}_errors.log"
    logger.add(
        str(error_file),
        rotation="50 MB",
        retention="90 days",
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}\n{exception}",
    )

    logger.info(f"Logger initialized → {log_file}")
    return logger


# Module-level logger
log = setup_logger()
EOF_QUANT_AGENT_FILE

# ── data_pipeline/__init__.py ───────────────────────────────────
cat > data_pipeline/__init__.py << 'HEREDOC'
HEREDOC

# ── data_pipeline/collectors/__init__.py ────────────────────────
cat > data_pipeline/collectors/__init__.py << 'HEREDOC'
HEREDOC

# ── data_pipeline/collectors/yfinance_collector.py ──────────────
cat > data_pipeline/collectors/yfinance_collector.py << 'EOF_QUANT_AGENT_FILE'
"""
Yahoo Finance Data Collector
Collects: OHLCV, fundamentals, financials, options Put/Call ratios
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import yfinance as yf
from loguru import logger

from config.settings import CONFIG, RAW_DIR


class YFinanceCollector:
    """
    Collects market data from Yahoo Finance.

    Collected Data:
        - OHLCV price history + adjusted close
        - Technical indicators (volume, returns)
        - Fundamental ratios (P/E, P/B, EV/EBITDA, etc.)
        - Financial statements (Income, Balance Sheet, Cash Flow)
        - Options chain → Put/Call ratio
    """

    def __init__(self, config=None):
        self.cfg = config or CONFIG.yfinance
        self.delay = self.cfg.request_delay
        self._cache: Dict[str, yf.Ticker] = {}

    # ── Ticker Helper ─────────────────────────────────────────────────────────

    def _get_ticker(self, symbol: str) -> yf.Ticker:
        if symbol not in self._cache:
            self._cache[symbol] = yf.Ticker(symbol)
        return self._cache[symbol]

    # ── Price History ─────────────────────────────────────────────────────────

    def collect_price_history(
        self,
        tickers: Optional[List[str]] = None,
        period: str = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        interval: str = None,
    ) -> pd.DataFrame:
        """
        Download OHLCV for multiple tickers.

        Returns:
            Multi-index DataFrame: (date, ticker) → [open, high, low, close, adj_close, volume, returns]
        """
        tickers = tickers or self.cfg.default_tickers
        period = period or self.cfg.default_period
        interval = interval or self.cfg.default_interval

        logger.info(f"Downloading price history | tickers={len(tickers)} | period={period} | interval={interval}")

        try:
            if start:
                raw = yf.download(
                    tickers, start=start, end=end or datetime.today().strftime("%Y-%m-%d"),
                    interval=interval, auto_adjust=True, progress=False, threads=True,
                )
            else:
                raw = yf.download(
                    tickers, period=period, interval=interval,
                    auto_adjust=True, progress=False, threads=True,
                )
        except Exception as e:
            logger.error(f"yfinance download failed: {e}")
            raise

        # ── Normalize to long format ──────────────────────────────────────────
        if isinstance(raw.columns, pd.MultiIndex):
            dfs = []
            for ticker in tickers:
                try:
                    df = raw.xs(ticker, axis=1, level=1).copy()
                    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
                    df["ticker"] = ticker
                    df["returns_1d"] = df["close"].pct_change()
                    df["returns_5d"] = df["close"].pct_change(5)
                    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
                    df["dollar_volume"] = df["close"] * df["volume"]
                    dfs.append(df)
                except KeyError:
                    logger.warning(f"Ticker {ticker} not found in download results")
            result = pd.concat(dfs)
        else:
            # Single ticker
            result = raw.copy()
            result.columns = [c.lower() for c in result.columns]
            result["ticker"] = tickers[0] if len(tickers) == 1 else "UNKNOWN"
            result["returns_1d"] = result["close"].pct_change()

        result.index.name = "date"
        result = result.reset_index().set_index(["date", "ticker"]).sort_index()

        logger.success(f"Price history collected: {result.shape[0]} rows")
        return result

    # ── Fundamental Data ──────────────────────────────────────────────────────

    def collect_fundamentals(
        self, tickers: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Collect key fundamental ratios for each ticker.

        Returns:
            DataFrame indexed by ticker with ~40 fundamental fields
        """
        tickers = tickers or self.cfg.default_tickers
        logger.info(f"Collecting fundamentals for {len(tickers)} tickers")

        records = []
        for symbol in tickers:
            time.sleep(self.delay)
            try:
                ticker = self._get_ticker(symbol)
                info = ticker.info or {}

                record = {
                    "ticker": symbol,
                    "as_of": datetime.today().date(),
                    # Valuation
                    "market_cap": info.get("marketCap"),
                    "enterprise_value": info.get("enterpriseValue"),
                    "pe_trailing": info.get("trailingPE"),
                    "pe_forward": info.get("forwardPE"),
                    "pb_ratio": info.get("priceToBook"),
                    "ps_ratio": info.get("priceToSalesTrailing12Months"),
                    "ev_ebitda": info.get("enterpriseToEbitda"),
                    "ev_revenue": info.get("enterpriseToRevenue"),
                    "peg_ratio": info.get("pegRatio"),
                    # Profitability
                    "gross_margin": info.get("grossMargins"),
                    "operating_margin": info.get("operatingMargins"),
                    "net_margin": info.get("profitMargins"),
                    "roe": info.get("returnOnEquity"),
                    "roa": info.get("returnOnAssets"),
                    "ebitda": info.get("ebitda"),
                    # Growth
                    "revenue_growth_yoy": info.get("revenueGrowth"),
                    "earnings_growth_yoy": info.get("earningsGrowth"),
                    "eps_trailing": info.get("trailingEps"),
                    "eps_forward": info.get("forwardEps"),
                    # Financial Health
                    "debt_to_equity": info.get("debtToEquity"),
                    "current_ratio": info.get("currentRatio"),
                    "quick_ratio": info.get("quickRatio"),
                    "total_cash": info.get("totalCash"),
                    "total_debt": info.get("totalDebt"),
                    "free_cashflow": info.get("freeCashflow"),
                    # Dividends
                    "dividend_yield": info.get("dividendYield"),
                    "payout_ratio": info.get("payoutRatio"),
                    # Technical
                    "beta": info.get("beta"),
                    "52w_high": info.get("fiftyTwoWeekHigh"),
                    "52w_low": info.get("fiftyTwoWeekLow"),
                    "avg_vol_10d": info.get("averageVolume10days"),
                    "short_ratio": info.get("shortRatio"),
                    "short_pct_float": info.get("shortPercentOfFloat"),
                    # Meta
                    "sector": info.get("sector"),
                    "industry": info.get("industry"),
                    "employees": info.get("fullTimeEmployees"),
                }
                records.append(record)
                logger.debug(f"  ✓ {symbol}")

            except Exception as e:
                logger.warning(f"  ✗ {symbol}: {e}")
                records.append({"ticker": symbol, "as_of": datetime.today().date()})

        df = pd.DataFrame(records).set_index("ticker")
        logger.success(f"Fundamentals collected: {df.shape}")
        return df

    # ── Financial Statements ──────────────────────────────────────────────────

    def collect_financial_statements(
        self, tickers: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Collect income statement, balance sheet, cash flow (annual + quarterly).

        Returns:
            {ticker: {"income_annual": df, "income_quarterly": df,
                       "balance_annual": df, "cashflow_annual": df, ...}}
        """
        tickers = tickers or self.cfg.default_tickers
        logger.info(f"Collecting financial statements for {len(tickers)} tickers")

        results = {}
        for symbol in tickers:
            time.sleep(self.delay)
            try:
                t = self._get_ticker(symbol)
                results[symbol] = {
                    "income_annual": t.financials,
                    "income_quarterly": t.quarterly_financials,
                    "balance_annual": t.balance_sheet,
                    "balance_quarterly": t.quarterly_balance_sheet,
                    "cashflow_annual": t.cashflow,
                    "cashflow_quarterly": t.quarterly_cashflow,
                }
                logger.debug(f"  ✓ {symbol}")
            except Exception as e:
                logger.warning(f"  ✗ {symbol}: {e}")
                results[symbol] = {}

        logger.success(f"Financial statements collected for {len(results)} tickers")
        return results

    # ── Options Put/Call Ratio ────────────────────────────────────────────────

    def collect_options_data(
        self, tickers: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Collect options chain → compute Put/Call volume ratio and OI ratio.

        Returns:
            DataFrame: ticker × [put_call_vol_ratio, put_call_oi_ratio,
                                   total_call_vol, total_put_vol,
                                   total_call_oi, total_put_oi,
                                   nearest_expiry, iv_call_avg, iv_put_avg]
        """
        tickers = tickers or self.cfg.default_tickers
        logger.info(f"Collecting options data for {len(tickers)} tickers")

        records = []
        for symbol in tickers:
            time.sleep(self.delay)
            try:
                t = self._get_ticker(symbol)
                expirations = t.options
                if not expirations:
                    continue

                # Use nearest 3 expiries for better signal
                target_expiries = expirations[:min(3, len(expirations))]
                all_calls, all_puts = [], []

                for exp in target_expiries:
                    chain = t.option_chain(exp)
                    all_calls.append(chain.calls)
                    all_puts.append(chain.puts)

                calls = pd.concat(all_calls, ignore_index=True)
                puts = pd.concat(all_puts, ignore_index=True)

                call_vol = calls["volume"].fillna(0).sum()
                put_vol = puts["volume"].fillna(0).sum()
                call_oi = calls["openInterest"].fillna(0).sum()
                put_oi = puts["openInterest"].fillna(0).sum()

                record = {
                    "ticker": symbol,
                    "as_of": datetime.today().date(),
                    "nearest_expiry": expirations[0],
                    "total_call_volume": call_vol,
                    "total_put_volume": put_vol,
                    "total_call_oi": call_oi,
                    "total_put_oi": put_oi,
                    "put_call_vol_ratio": put_vol / call_vol if call_vol > 0 else np.nan,
                    "put_call_oi_ratio": put_oi / call_oi if call_oi > 0 else np.nan,
                    "iv_call_avg": calls["impliedVolatility"].mean(),
                    "iv_put_avg": puts["impliedVolatility"].mean(),
                    "iv_skew": puts["impliedVolatility"].mean() - calls["impliedVolatility"].mean(),
                }
                records.append(record)
                logger.debug(f"  ✓ {symbol} | P/C vol={record['put_call_vol_ratio']:.3f}")

            except Exception as e:
                logger.warning(f"  ✗ {symbol} options: {e}")

        df = pd.DataFrame(records)
        if not df.empty:
            df = df.set_index("ticker")
        logger.success(f"Options data collected: {df.shape}")
        return df

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(
        self, tickers: Optional[List[str]] = None, save: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """Run all collection methods and optionally persist to RAW_DIR."""

        logger.info("=" * 60)
        logger.info("YFinance: Full Collection Run")
        logger.info("=" * 60)

        results = {}
        results["prices"] = self.collect_price_history(tickers)
        results["fundamentals"] = self.collect_fundamentals(tickers)
        results["options"] = self.collect_options_data(tickers)

        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "yfinance" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)

            for name, df in results.items():
                if df is not None and not df.empty:
                    path = save_dir / f"{name}.parquet"
                    df.to_parquet(path, compression="snappy")
                    logger.info(f"  Saved: {path}")

        return results
EOF_QUANT_AGENT_FILE

# ── data_pipeline/collectors/fred_collector.py ──────────────────
cat > data_pipeline/collectors/fred_collector.py << 'EOF_QUANT_AGENT_FILE'
"""
FRED (Federal Reserve Economic Data) Collector
Collects macro indicators: rates, inflation, employment, credit spreads, etc.
"""
from __future__ import annotations

from datetime import datetime, date
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from fredapi import Fred
from loguru import logger

from config.settings import CONFIG, FRED_API_KEY, RAW_DIR


class FREDCollector:
    """
    Pulls macroeconomic time series from FRED.

    Collected Series (see config/settings.py for full list):
        - DFF: Fed Funds Rate
        - DGS10, DGS2: Treasury yields + spread
        - CPIAUCSL, CPILFESL: Headline & core CPI
        - UNRATE: Unemployment
        - BAMLH0A0HYM2: HY Credit Spread
        - M2SL: Money supply
        - VIXCLS: VIX
        ... and more
    """

    def __init__(self, api_key: str = None, config=None):
        self.cfg = config or CONFIG.fred
        self.api_key = api_key or FRED_API_KEY
        self._fred: Optional[Fred] = None

    # ── Connection ────────────────────────────────────────────────────────────

    def _get_client(self) -> Fred:
        if self._fred is None:
            self._fred = Fred(api_key=self.api_key)
        return self._fred

    # ── Single Series ─────────────────────────────────────────────────────────

    def fetch_series(
        self,
        series_id: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: Optional[str] = None,
    ) -> pd.Series:
        """
        Fetch a single FRED series.

        Args:
            series_id: FRED series ID (e.g. 'DFF', 'CPIAUCSL')
            start: Start date 'YYYY-MM-DD'
            end: End date 'YYYY-MM-DD'
            frequency: 'd', 'w', 'm', 'q', 'a' (None = native)

        Returns:
            pd.Series with DatetimeIndex
        """
        fred = self._get_client()
        start = start or self.cfg.observation_start
        end = end or datetime.today().strftime("%Y-%m-%d")

        try:
            series = fred.get_series(
                series_id,
                observation_start=start,
                observation_end=end,
                frequency=frequency or self.cfg.frequency,
            )
            series.name = series_id
            series.index = pd.to_datetime(series.index)
            logger.debug(f"  ✓ {series_id}: {len(series)} observations")
            return series
        except Exception as e:
            logger.error(f"  ✗ FRED {series_id}: {e}")
            return pd.Series(name=series_id, dtype=float)

    # ── All Series ────────────────────────────────────────────────────────────

    def collect_all_series(
        self,
        series_ids: Optional[Dict[str, str]] = None,
        start: Optional[str] = None,
        resample_to: Optional[str] = "B",  # Business day frequency
    ) -> pd.DataFrame:
        """
        Collect all configured FRED series into a single aligned DataFrame.

        Args:
            series_ids: {series_id: label} dict (defaults to config)
            resample_to: Resample to this frequency ('B'=business day, 'W', 'M', 'Q')

        Returns:
            DataFrame: date × [series_id columns], forward-filled
        """
        series_ids = series_ids or self.cfg.series_ids
        logger.info(f"Collecting {len(series_ids)} FRED series")

        data = {}
        for sid, label in series_ids.items():
            s = self.fetch_series(sid, start=start)
            if not s.empty:
                data[sid] = s

        if not data:
            logger.error("No FRED data collected!")
            return pd.DataFrame()

        # ── Align to common index ─────────────────────────────────────────────
        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        if resample_to:
            df = df.resample(resample_to).last()  # Last value in period
            df = df.ffill()  # Forward-fill sparse macro data

        # ── Derived Features ──────────────────────────────────────────────────
        df = self._add_derived_features(df)

        logger.success(f"FRED collection complete: {df.shape}")
        return df

    # ── Derived Macro Features ────────────────────────────────────────────────

    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived macro signals from raw series."""

        # Yield curve
        if "DGS10" in df and "DGS2" in df:
            df["yield_curve_10_2"] = df["DGS10"] - df["DGS2"]
            df["yield_curve_inverted"] = (df["yield_curve_10_2"] < 0).astype(int)

        # Real rates
        if "DGS10" in df and "T10YIE" in df:
            df["real_10y_yield"] = df["DGS10"] - df["T10YIE"]

        # Inflation MoM / YoY
        if "CPIAUCSL" in df:
            df["cpi_mom"] = df["CPIAUCSL"].pct_change() * 100
            df["cpi_yoy"] = df["CPIAUCSL"].pct_change(252) * 100  # ~1yr business days

        # Credit spread widening
        if "BAMLH0A0HYM2" in df:
            df["hy_spread_chg_20d"] = df["BAMLH0A0HYM2"].diff(20)
            df["hy_spread_z"] = (
                (df["BAMLH0A0HYM2"] - df["BAMLH0A0HYM2"].rolling(252).mean())
                / df["BAMLH0A0HYM2"].rolling(252).std()
            )

        # VIX regime
        if "VIXCLS" in df:
            df["vix_regime"] = pd.cut(
                df["VIXCLS"],
                bins=[0, 15, 20, 30, 40, 100],
                labels=["low", "normal", "elevated", "high", "extreme"],
            )
            df["vix_30d_chg"] = df["VIXCLS"].pct_change(30) * 100

        # M2 growth (liquidity proxy)
        if "M2SL" in df:
            df["m2_yoy_growth"] = df["M2SL"].pct_change(12) * 100  # monthly series

        # Recession signal: inverted yield + high spreads + rising unemployment
        try:
            recession_score = pd.Series(0, index=df.index)
            if "yield_curve_inverted" in df:
                recession_score += df["yield_curve_inverted"]
            if "UNRATE" in df:
                unrate_rising = (df["UNRATE"].diff(3) > 0.3).astype(int)
                recession_score += unrate_rising
            if "hy_spread_chg_20d" in df:
                spreads_widening = (df["hy_spread_chg_20d"] > 50).astype(int)
                recession_score += spreads_widening
            df["recession_risk_score"] = recession_score
        except Exception:
            pass

        logger.debug(f"Derived features added: {[c for c in df.columns if c not in self.cfg.series_ids]}")
        return df

    # ── Series Metadata ───────────────────────────────────────────────────────

    def get_series_info(self, series_id: str) -> Dict:
        """Fetch FRED series metadata."""
        try:
            fred = self._get_client()
            info = fred.get_series_info(series_id)
            return info.to_dict()
        except Exception as e:
            logger.warning(f"Could not fetch info for {series_id}: {e}")
            return {}

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(self, save: bool = True) -> pd.DataFrame:
        """Collect all series and optionally save to disk."""
        logger.info("=" * 60)
        logger.info("FRED: Full Collection Run")
        logger.info("=" * 60)

        df = self.collect_all_series()

        if save and not df.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "fred" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / "macro_data.parquet"
            df.to_parquet(path, compression="snappy")
            logger.info(f"Saved FRED data → {path}")

            # Also save as CSV for human inspection
            df.to_csv(save_dir / "macro_data.csv")

        return df
EOF_QUANT_AGENT_FILE

# ── data_pipeline/collectors/news_collector.py ──────────────────
cat > data_pipeline/collectors/news_collector.py << 'EOF_QUANT_AGENT_FILE'
"""
News Sentiment Collector
Collects financial news from NewsAPI and scores sentiment using VADER + FinBERT
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import requests
from newsapi import NewsApiClient
from loguru import logger

from config.settings import CONFIG, NEWS_API_KEY, RAW_DIR


# ── VADER Wrapper (no-dependency fallback) ────────────────────────────────────

def _get_vader():
    """Lazy-load VADER sentiment analyzer."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except ImportError:
        try:
            import nltk
            nltk.download("vader_lexicon", quiet=True)
            from nltk.sentiment import SentimentIntensityAnalyzer
            return SentimentIntensityAnalyzer()
        except Exception as e:
            logger.warning(f"VADER not available: {e}")
            return None


def _get_finbert():
    """Lazy-load FinBERT sentiment pipeline."""
    try:
        from transformers import pipeline
        return pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
        )
    except Exception as e:
        logger.warning(f"FinBERT not available: {e}. Falling back to VADER.")
        return None


class NewsSentimentCollector:
    """
    Collects news articles from NewsAPI and assigns sentiment scores.

    Sentiment Models:
        - VADER: Fast rule-based, good for short texts
        - FinBERT (optional): Finance-domain fine-tuned BERT model

    Output schema per article:
        title, description, url, source, published_at,
        sentiment_compound, sentiment_label, sentiment_positive,
        sentiment_negative, sentiment_neutral, query_keyword, ticker_match
    """

    TICKER_KEYWORDS = {
        "AAPL": ["Apple", "AAPL", "iPhone", "Tim Cook"],
        "MSFT": ["Microsoft", "MSFT", "Azure", "Satya Nadella"],
        "GOOGL": ["Google", "Alphabet", "GOOGL", "YouTube"],
        "AMZN": ["Amazon", "AMZN", "AWS", "Jeff Bezos"],
        "NVDA": ["NVIDIA", "NVDA", "Jensen Huang", "GPU"],
        "META": ["Meta", "Facebook", "Instagram", "Zuckerberg"],
        "JPM": ["JPMorgan", "JPM", "Jamie Dimon"],
        "GS": ["Goldman Sachs", "GS"],
        "SPY": ["S&P 500", "SPY", "stock market", "equities"],
        "TLT": ["Treasury", "TLT", "bonds", "yield"],
        "GLD": ["gold", "GLD", "precious metals"],
    }

    def __init__(self, api_key: str = None, config=None):
        self.cfg = config or CONFIG.news
        self.api_key = api_key or NEWS_API_KEY
        self._newsapi: Optional[NewsApiClient] = None
        self._vader = None
        self._finbert = None

    # ── Lazy init ─────────────────────────────────────────────────────────────

    def _get_newsapi(self) -> NewsApiClient:
        if self._newsapi is None:
            self._newsapi = NewsApiClient(api_key=self.api_key)
        return self._newsapi

    def _get_sentiment_analyzer(self):
        if self.cfg.sentiment_model == "finbert":
            if self._finbert is None:
                self._finbert = _get_finbert()
            return self._finbert, "finbert"
        if self._vader is None:
            self._vader = _get_vader()
        return self._vader, "vader"

    # ── Score Sentiment ───────────────────────────────────────────────────────

    def _score_text_vader(self, analyzer, text: str) -> Dict:
        """Score a text snippet using VADER."""
        if analyzer is None or not text:
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "neutral"}
        scores = analyzer.polarity_scores(text)
        compound = scores["compound"]
        label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        return {
            "compound": compound,
            "pos": scores["pos"],
            "neu": scores["neu"],
            "neg": scores["neg"],
            "label": label,
        }

    def _score_text_finbert(self, pipeline, text: str) -> Dict:
        """Score a text snippet using FinBERT."""
        if pipeline is None or not text:
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "neutral"}
        try:
            text_trunc = text[:512]  # FinBERT max tokens
            result = pipeline(text_trunc)[0]
            label = result["label"].lower()
            score = result["score"]
            compound = score if label == "positive" else -score if label == "negative" else 0.0
            return {
                "compound": compound,
                "pos": score if label == "positive" else 0.0,
                "neu": score if label == "neutral" else 0.0,
                "neg": score if label == "negative" else 0.0,
                "label": label,
            }
        except Exception as e:
            logger.debug(f"FinBERT scoring error: {e}")
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "neutral"}

    def score_text(self, text: str) -> Dict:
        analyzer, model_type = self._get_sentiment_analyzer()
        if model_type == "finbert":
            return self._score_text_finbert(analyzer, text)
        return self._score_text_vader(analyzer, text)

    # ── Ticker Matching ───────────────────────────────────────────────────────

    def _match_tickers(self, text: str) -> List[str]:
        """Find which tickers are mentioned in the article text."""
        if not text:
            return []
        matched = []
        for ticker, keywords in self.TICKER_KEYWORDS.items():
            if any(kw.lower() in text.lower() for kw in keywords):
                matched.append(ticker)
        return matched

    # ── Article Cleaning ──────────────────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"[^\x00-\x7F]+", "", text)  # Remove non-ASCII
        return text[:1000]  # Cap length for model efficiency

    # ── NewsAPI Fetch ─────────────────────────────────────────────────────────

    def fetch_by_keyword(
        self,
        keyword: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        page_size: int = None,
    ) -> List[Dict]:
        """Fetch articles matching a keyword from NewsAPI."""
        newsapi = self._get_newsapi()
        page_size = page_size or self.cfg.page_size

        if from_date is None:
            from_dt = datetime.now() - timedelta(days=self.cfg.lookback_days)
            from_date = from_dt.strftime("%Y-%m-%d")
        to_date = to_date or datetime.now().strftime("%Y-%m-%d")

        try:
            response = newsapi.get_everything(
                q=keyword,
                language=self.cfg.language,
                from_param=from_date,
                to=to_date,
                page_size=min(page_size, 100),
                sort_by="publishedAt",
            )
            articles = response.get("articles", [])
            logger.debug(f"  '{keyword}': {len(articles)} articles")
            return articles
        except Exception as e:
            logger.warning(f"  NewsAPI error for '{keyword}': {e}")
            return []

    def fetch_by_sources(
        self,
        from_date: Optional[str] = None,
        page_size: int = None,
    ) -> List[Dict]:
        """Fetch top headlines from configured financial sources."""
        newsapi = self._get_newsapi()
        sources_str = ",".join(self.cfg.sources[:20])  # API limit: 20 sources

        try:
            response = newsapi.get_top_headlines(
                sources=sources_str,
                page_size=min(page_size or self.cfg.page_size, 100),
                language=self.cfg.language,
            )
            return response.get("articles", [])
        except Exception as e:
            logger.warning(f"  NewsAPI sources error: {e}")
            return []

    # ── Process Articles ──────────────────────────────────────────────────────

    def process_articles(
        self, articles: List[Dict], keyword: str = ""
    ) -> pd.DataFrame:
        """
        Score sentiment for a list of raw NewsAPI article dicts.

        Returns:
            DataFrame with sentiment scores and metadata
        """
        records = []
        for article in articles:
            title = self._clean_text(article.get("title", ""))
            desc = self._clean_text(article.get("description", ""))
            content = self._clean_text(article.get("content", ""))

            # Score on title + description (most reliable signal)
            combined_text = f"{title}. {desc}"
            scores = self.score_text(combined_text)

            # Also score title alone (stronger for headlines)
            title_scores = self.score_text(title)

            published_at = article.get("publishedAt", "")
            try:
                pub_date = pd.to_datetime(published_at)
            except Exception:
                pub_date = pd.NaT

            source_name = ""
            if isinstance(article.get("source"), dict):
                source_name = article["source"].get("name", "")

            tickers_mentioned = self._match_tickers(combined_text)

            record = {
                "published_at": pub_date,
                "title": title,
                "description": desc[:300],
                "url": article.get("url", ""),
                "source": source_name,
                "query_keyword": keyword,
                "tickers_mentioned": ",".join(tickers_mentioned),
                # Combined sentiment
                "sentiment_compound": scores["compound"],
                "sentiment_label": scores["label"],
                "sentiment_positive": scores["pos"],
                "sentiment_neutral": scores["neu"],
                "sentiment_negative": scores["neg"],
                # Title-only sentiment (leading indicator)
                "title_sentiment": title_scores["compound"],
                "title_label": title_scores["label"],
            }
            records.append(record)

        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values("published_at", ascending=False)
        return df

    # ── Aggregate to Daily Signal ─────────────────────────────────────────────

    def aggregate_daily_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate article-level scores to daily sentiment signals.

        Returns:
            DataFrame indexed by date with aggregated signals per source/keyword
        """
        if df.empty:
            return pd.DataFrame()

        df = df.copy()
        df["date"] = pd.to_datetime(df["published_at"]).dt.normalize()

        agg = df.groupby("date").agg(
            article_count=("sentiment_compound", "count"),
            sentiment_mean=("sentiment_compound", "mean"),
            sentiment_median=("sentiment_compound", "median"),
            sentiment_std=("sentiment_compound", "std"),
            positive_pct=("sentiment_label", lambda x: (x == "positive").mean()),
            negative_pct=("sentiment_label", lambda x: (x == "negative").mean()),
            neutral_pct=("sentiment_label", lambda x: (x == "neutral").mean()),
            title_sentiment_mean=("title_sentiment", "mean"),
        ).reset_index()

        # Sentiment momentum (rolling 5-day vs 20-day)
        agg = agg.set_index("date").sort_index()
        agg["sentiment_5d_ma"] = agg["sentiment_mean"].rolling(5).mean()
        agg["sentiment_20d_ma"] = agg["sentiment_mean"].rolling(20).mean()
        agg["sentiment_momentum"] = agg["sentiment_5d_ma"] - agg["sentiment_20d_ma"]

        # Bull-bear spread
        agg["bull_bear_spread"] = agg["positive_pct"] - agg["negative_pct"]

        return agg

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(self, save: bool = True) -> Dict[str, pd.DataFrame]:
        """Collect all news, score sentiment, aggregate to daily signals."""
        logger.info("=" * 60)
        logger.info("News Sentiment: Full Collection Run")
        logger.info("=" * 60)

        all_articles = []

        # Fetch by keyword
        for kw in self.cfg.keywords:
            articles = self.fetch_by_keyword(kw)
            processed = self.process_articles(articles, keyword=kw)
            all_articles.append(processed)
            time.sleep(0.5)  # Rate limiting

        # Fetch from premium sources
        source_articles = self.fetch_by_sources()
        processed_sources = self.process_articles(source_articles, keyword="top_headlines")
        all_articles.append(processed_sources)

        # Combine
        combined = pd.concat([df for df in all_articles if not df.empty], ignore_index=True)
        combined = combined.drop_duplicates(subset=["url"])

        # Aggregate
        daily_sentiment = self.aggregate_daily_sentiment(combined)

        results = {
            "articles": combined,
            "daily_sentiment": daily_sentiment,
        }

        if save and not combined.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "news" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)

            combined.to_parquet(save_dir / "articles.parquet", compression="snappy")
            if not daily_sentiment.empty:
                daily_sentiment.to_parquet(save_dir / "daily_sentiment.parquet", compression="snappy")
            logger.info(f"News data saved → {save_dir}")

        logger.success(f"News collection complete: {len(combined)} articles, {len(daily_sentiment)} daily records")
        return results
EOF_QUANT_AGENT_FILE

# ── data_pipeline/collectors/altdata_collector.py ───────────────
cat > data_pipeline/collectors/altdata_collector.py << 'EOF_QUANT_AGENT_FILE'
"""
Alternative Data Collector
Collects: CNN Fear & Greed Index, CBOE Put/Call Ratios, Insider Trading, Short Interest
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from io import StringIO
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import requests
from loguru import logger

from config.settings import CONFIG, RAW_DIR


class AltDataCollector:
    """
    Collects alternative / sentiment data from public APIs.

    Sources:
        1. CNN Fear & Greed Index (alternative.me API)
        2. CBOE Put/Call Ratios (daily)
        3. AAII Investor Sentiment Survey (weekly)
        4. Options-implied volatility term structure
    """

    FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=365&format=json"
    CBOE_PUTCALL_URL = "https://www.cboe.com/data/reports/daily-market-statistics/downloads/"
    AAII_SENTIMENT_URL = "https://www.aaii.com/files/surveys/sentiment.xls"

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (compatible; QuantAgent/2.0; research)",
        "Accept": "application/json, text/plain, */*",
    }

    def __init__(self, config=None):
        self.cfg = config or CONFIG.altdata
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)

    # ── Fear & Greed Index ────────────────────────────────────────────────────

    def collect_fear_greed(self, limit: int = 365) -> pd.DataFrame:
        """
        Collect CNN Fear & Greed Index from alternative.me API.

        The index (0-100) combines 7 sub-indicators:
          - Market Momentum (S&P vs 125-day MA)
          - Stock Price Strength (52W H/L on NYSE)
          - Stock Price Breadth (McClellan Vol Summation)
          - Put/Call Options Ratio
          - Market Volatility (VIX)
          - Safe Haven Demand (stock vs bond returns)
          - Junk Bond Demand (HY vs IG spread)

        Returns:
            DataFrame with date, value, label, regime columns
        """
        url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        logger.info(f"Fetching Fear & Greed Index (last {limit} days)")

        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            records = []
            for entry in data.get("data", []):
                ts = int(entry["timestamp"])
                date = datetime.fromtimestamp(ts).date()
                value = int(entry["value"])
                label = entry.get("value_classification", "").lower()

                records.append({
                    "date": date,
                    "fear_greed_value": value,
                    "fear_greed_label": label,
                })

            df = pd.DataFrame(records)
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()

            # ── Derived signals ───────────────────────────────────────────────
            df["fear_greed_regime"] = pd.cut(
                df["fear_greed_value"],
                bins=[0, 25, 45, 55, 75, 100],
                labels=["extreme_fear", "fear", "neutral", "greed", "extreme_greed"],
            )
            df["fear_greed_5d_ma"] = df["fear_greed_value"].rolling(5).mean()
            df["fear_greed_20d_ma"] = df["fear_greed_value"].rolling(20).mean()
            df["fear_greed_momentum"] = df["fear_greed_5d_ma"] - df["fear_greed_20d_ma"]

            # Contrarian signal: extreme fear = potential buy, extreme greed = potential sell
            df["contrarian_signal"] = np.where(
                df["fear_greed_value"] <= 20, 1.0,    # Strong buy signal
                np.where(df["fear_greed_value"] >= 80, -1.0, 0.0)  # Strong sell signal
            )

            logger.success(f"Fear & Greed: {len(df)} observations")
            return df

        except requests.RequestException as e:
            logger.error(f"Fear & Greed API error: {e}")
            return pd.DataFrame()

    # ── CBOE Put/Call Ratios ──────────────────────────────────────────────────

    def collect_cboe_putcall(self, lookback_days: int = 252) -> pd.DataFrame:
        """
        Collect CBOE daily Put/Call ratios.

        Ratios collected:
            - Total P/C ratio
            - Equity-only P/C ratio
            - Index P/C ratio (SPX, etc.)
            - VIX options P/C ratio

        Returns:
            DataFrame with date index and P/C ratio columns
        """
        logger.info("Fetching CBOE Put/Call ratios")

        # CBOE provides CSV downloads for recent data
        # Primary URL for daily data
        cboe_urls = [
            "https://www.cboe.com/data/reports/daily-market-statistics/downloads/",
        ]

        # Fallback: construct historical from CBOE's data portal
        # The actual CBOE data requires navigation through their site
        # We use the public CSV endpoint
        url = "https://cdn.cboe.com/api/global/us_indices/daily_prices/PC_volume_ratios.csv"

        try:
            resp = self.session.get(url, timeout=20)
            resp.raise_for_status()

            df = pd.read_csv(StringIO(resp.text))
            df.columns = [c.strip().lower().replace(" ", "_").replace("/", "_") for c in df.columns]

            # Normalize date column
            date_col = next((c for c in df.columns if "date" in c), None)
            if date_col:
                df["date"] = pd.to_datetime(df[date_col])
                df = df.set_index("date").sort_index()

            # Keep last N days
            if lookback_days:
                cutoff = datetime.now() - timedelta(days=lookback_days)
                df = df[df.index >= cutoff]

            df = self._enrich_putcall(df)
            logger.success(f"CBOE P/C ratios: {len(df)} records")
            return df

        except Exception as e:
            logger.warning(f"CBOE direct download failed ({e}), generating synthetic structure")
            return self._synthetic_putcall_schema()

    def _enrich_putcall(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived signals to P/C ratio data."""

        # Find the main equity P/C column
        equity_col = next(
            (c for c in df.columns if "equity" in c and ("ratio" in c or "pc" in c)),
            None
        )
        total_col = next(
            (c for c in df.columns if "total" in c and ("ratio" in c or "pc" in c)),
            None
        )

        for col in [equity_col, total_col]:
            if col:
                df[f"{col}_5d_ma"] = df[col].rolling(5).mean()
                df[f"{col}_20d_ma"] = df[col].rolling(20).mean()
                df[f"{col}_z_score"] = (
                    (df[col] - df[col].rolling(63).mean())
                    / df[col].rolling(63).std()
                )

        return df

    def _synthetic_putcall_schema(self) -> pd.DataFrame:
        """Return an empty DataFrame with the expected P/C schema."""
        columns = [
            "total_put_call_ratio", "equity_put_call_ratio", "index_put_call_ratio",
            "total_put_call_ratio_5d_ma", "equity_put_call_ratio_5d_ma",
        ]
        return pd.DataFrame(columns=columns)

    # ── AAII Investor Sentiment ───────────────────────────────────────────────

    def collect_aaii_sentiment(self) -> pd.DataFrame:
        """
        Collect AAII weekly investor sentiment survey.
        (Bullish / Bearish / Neutral % of retail investors)

        Returns:
            DataFrame with weekly bull/bear/neutral percentages + spread
        """
        logger.info("Fetching AAII Investor Sentiment")
        try:
            # AAII provides Excel download
            resp = self.session.get(self.AAII_SENTIMENT_URL, timeout=20)
            resp.raise_for_status()

            df = pd.read_excel(resp.content, skiprows=3)
            df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

            # Standardize column names
            col_map = {}
            for c in df.columns:
                if "bull" in c: col_map[c] = "bullish_pct"
                elif "bear" in c: col_map[c] = "bearish_pct"
                elif "neutral" in c: col_map[c] = "neutral_pct"
                elif "date" in c or "week" in c: col_map[c] = "date"
            df = df.rename(columns=col_map)

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.dropna(subset=["date"]).set_index("date").sort_index()

            # Derived signals
            if "bullish_pct" in df.columns and "bearish_pct" in df.columns:
                df["bull_bear_spread"] = df["bullish_pct"] - df["bearish_pct"]
                df["sentiment_4w_avg"] = df["bullish_pct"].rolling(4).mean()
                df["extreme_bearish"] = (df["bearish_pct"] > 40).astype(int)
                df["extreme_bullish"] = (df["bullish_pct"] > 55).astype(int)
                # Contrarian: extreme bearish = historically bullish for market
                df["contrarian_signal"] = df["extreme_bearish"] - df["extreme_bullish"]

            logger.success(f"AAII sentiment: {len(df)} weekly records")
            return df

        except Exception as e:
            logger.warning(f"AAII fetch failed: {e}")
            return pd.DataFrame()

    # ── Crypto Fear & Greed ───────────────────────────────────────────────────

    def collect_crypto_fear_greed(self, limit: int = 365) -> pd.DataFrame:
        """
        Collect Crypto Fear & Greed Index (alternative.me).
        Useful as a risk-appetite cross-asset signal.
        """
        url = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        logger.info("Fetching Crypto Fear & Greed Index")

        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            records = [
                {
                    "date": datetime.fromtimestamp(int(e["timestamp"])).date(),
                    "crypto_fear_greed": int(e["value"]),
                    "crypto_label": e.get("value_classification", "").lower(),
                }
                for e in data.get("data", [])
            ]

            df = pd.DataFrame(records)
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            logger.success(f"Crypto Fear & Greed: {len(df)} records")
            return df

        except Exception as e:
            logger.error(f"Crypto Fear & Greed error: {e}")
            return pd.DataFrame()

    # ── Insider Trading (SEC EDGAR) ───────────────────────────────────────────

    def collect_insider_trading(
        self, tickers: Optional[List[str]] = None, days: int = 90
    ) -> pd.DataFrame:
        """
        Collect recent Form 4 insider filings from SEC EDGAR.

        Returns:
            DataFrame with insider buy/sell transactions
        """
        # OpenInsider provides free CSV downloads
        logger.info(f"Fetching insider trading data (last {days} days)")
        base_url = "http://openinsider.com/screener"

        params = {
            "s": ",".join(tickers) if tickers else "",
            "o": "",
            "pl": "",
            "ph": "",
            "yn": "1",  # Only directors + officers
            "sortcol": "0",
            "cnt": "200",
            "action": "1",
        }

        try:
            resp = self.session.get(
                f"{base_url}?{requests.compat.urlencode(params)}",
                timeout=20,
            )
            resp.raise_for_status()

            # Parse the HTML table
            dfs = pd.read_html(resp.text)
            if dfs:
                df = dfs[0]
                df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
                df["date"] = pd.to_datetime(df.get("filing_date", df.get("date", pd.NaT)), errors="coerce")
                df = df.dropna(subset=["date"]).set_index("date").sort_index()

                cutoff = datetime.now() - timedelta(days=days)
                df = df[df.index >= cutoff]

                logger.success(f"Insider trading: {len(df)} transactions")
                return df

        except Exception as e:
            logger.warning(f"Insider trading fetch failed: {e}")

        return pd.DataFrame()

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(self, save: bool = True) -> Dict[str, pd.DataFrame]:
        """Collect all alternative data sources."""
        logger.info("=" * 60)
        logger.info("Alternative Data: Full Collection Run")
        logger.info("=" * 60)

        results = {}

        results["fear_greed"] = self.collect_fear_greed()
        results["putcall_cboe"] = self.collect_cboe_putcall()
        results["aaii_sentiment"] = self.collect_aaii_sentiment()
        results["crypto_fear_greed"] = self.collect_crypto_fear_greed()
        results["insider_trading"] = self.collect_insider_trading()

        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "altdata" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)

            for name, df in results.items():
                if df is not None and not df.empty:
                    path = save_dir / f"{name}.parquet"
                    df.to_parquet(path, compression="snappy")
                    logger.info(f"  Saved: {path}")

        non_empty = {k: v for k, v in results.items() if v is not None and not v.empty}
        logger.success(f"Alt data collection complete: {len(non_empty)}/{len(results)} sources successful")
        return results
EOF_QUANT_AGENT_FILE

# ── data_pipeline/processors/__init__.py ────────────────────────
cat > data_pipeline/processors/__init__.py << 'HEREDOC'
HEREDOC

# ── data_pipeline/processors/data_processor.py ──────────────────
cat > data_pipeline/processors/data_processor.py << 'EOF_QUANT_AGENT_FILE'
"""
Data Processor / Quality Gate
Cleans, validates, and merges multi-source data into analysis-ready features.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from config.settings import CONFIG


class DataQualityReport:
    """Tracks quality checks and their results."""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.checks: List[Dict] = []
        self.passed = True

    def add_check(self, name: str, passed: bool, detail: str = "", value: float = None):
        self.checks.append({"check": name, "passed": passed, "detail": detail, "value": value})
        if not passed:
            self.passed = False

    def summary(self) -> Dict:
        n_pass = sum(1 for c in self.checks if c["passed"])
        return {
            "dataset": self.dataset_name,
            "overall_passed": self.passed,
            "checks_passed": n_pass,
            "checks_total": len(self.checks),
            "checks": self.checks,
        }

    def __repr__(self):
        s = self.summary()
        icon = "✅" if s["overall_passed"] else "❌"
        return f"{icon} DataQuality[{self.dataset_name}]: {s['checks_passed']}/{s['checks_total']} passed"


class DataProcessor:
    """
    Validates, cleans, and merges multi-source data.

    Pipeline:
        Raw data → Quality Gate → Clean → Feature Engineering → Merged Dataset
    """

    def __init__(self, config=None):
        self.cfg = config or CONFIG
        self.max_missing = config.max_missing_pct if hasattr(config, "max_missing_pct") else self.cfg.max_missing_pct
        self.outlier_std = config.outlier_std_threshold if hasattr(config, "outlier_std_threshold") else self.cfg.outlier_std_threshold

    # ── Quality Gate ──────────────────────────────────────────────────────────

    def quality_check(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        required_columns: Optional[List[str]] = None,
    ) -> DataQualityReport:
        """Run comprehensive data quality checks."""
        report = DataQualityReport(dataset_name)

        # 1. Not empty
        report.add_check("not_empty", not df.empty, f"rows={len(df)}")

        if df.empty:
            return report

        # 2. Required columns present
        if required_columns:
            missing_cols = set(required_columns) - set(df.columns)
            report.add_check(
                "required_columns",
                len(missing_cols) == 0,
                f"missing={list(missing_cols)}"
            )

        # 3. Missing value threshold
        for col in df.columns:
            null_pct = df[col].isna().mean()
            if null_pct > self.max_missing:
                report.add_check(
                    f"nulls_{col}",
                    False,
                    f"{null_pct:.1%} missing (threshold={self.max_missing:.0%})",
                    value=null_pct,
                )

        # 4. No all-null rows
        all_null_rows = df.isna().all(axis=1).sum()
        report.add_check("no_allnull_rows", all_null_rows == 0, f"all-null rows: {all_null_rows}")

        # 5. Date index is sorted and unique
        if hasattr(df.index, "is_monotonic_increasing"):
            report.add_check("index_sorted", df.index.is_monotonic_increasing)
            report.add_check("index_unique", df.index.is_unique, f"duplicates={df.index.duplicated().sum()}")

        # 6. No future dates in date index
        if pd.api.types.is_datetime64_any_dtype(df.index):
            future_dates = (df.index > pd.Timestamp.now()).sum()
            report.add_check("no_future_dates", future_dates == 0, f"future dates: {future_dates}")

        # 7. Numeric columns: outlier check
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols[:10]:  # Cap at 10 for efficiency
            series = df[col].dropna()
            if len(series) < 10:
                continue
            z_scores = np.abs((series - series.mean()) / (series.std() + 1e-10))
            extreme_pct = (z_scores > self.outlier_std).mean()
            if extreme_pct > 0.01:  # >1% extreme outliers is suspicious
                report.add_check(
                    f"outliers_{col}",
                    False,
                    f"{extreme_pct:.1%} values beyond {self.outlier_std}σ",
                    value=extreme_pct,
                )

        logger.info(str(report))
        return report

    # ── Cleaning ──────────────────────────────────────────────────────────────

    def clean_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean OHLCV price data.

        Fixes: duplicate dates, split errors, zero prices, negative values,
               OHLC consistency (high >= low), extreme returns
        """
        df = df.copy()

        # Remove all-NaN rows
        df = df.dropna(how="all")

        # Sort by date
        if df.index.name in ("date", "Date", None):
            df = df.sort_index()

        # Remove duplicate indices (keep last)
        df = df[~df.index.duplicated(keep="last")]

        # Numeric columns only
        num_cols = ["open", "high", "low", "close", "volume", "adj_close"]
        for col in num_cols:
            if col in df.columns:
                # Zero prices → NaN
                if col != "volume":
                    df.loc[df[col] <= 0, col] = np.nan
                # Negative values → NaN
                df.loc[df[col] < 0, col] = np.nan

        # OHLC consistency: high must be >= close and open, low must be <= close
        if all(c in df.columns for c in ["open", "high", "low", "close"]):
            inconsistent = (
                (df["high"] < df["close"]) |
                (df["high"] < df["open"]) |
                (df["low"] > df["close"]) |
                (df["low"] > df["open"])
            )
            if inconsistent.any():
                logger.warning(f"OHLC inconsistencies: {inconsistent.sum()} rows → nulled")
                df.loc[inconsistent, ["open", "high", "low", "close"]] = np.nan

        # Extreme returns (>50% in a day = likely data error)
        if "close" in df.columns:
            returns = df["close"].pct_change().abs()
            extreme = returns > 0.5
            if extreme.any():
                logger.warning(f"Extreme returns (>50%): {extreme.sum()} rows → nulled")
                df.loc[extreme, "close"] = np.nan

        # Forward fill max 5 business days
        fill_cols = [c for c in ["close", "adj_close"] if c in df.columns]
        df[fill_cols] = df[fill_cols].ffill(limit=5)

        return df

    def clean_macro(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean macro / FRED data.
        Handles sparse releases, outliers, and unit changes.
        """
        df = df.copy().sort_index()
        df = df[~df.index.duplicated(keep="last")]

        # FRED data can have revised values — mark revisions
        # Forward fill sparse series (e.g., monthly GDP in a daily dataset)
        df = df.ffill(limit=63)  # Max 3 months forward fill

        # Winsorize extreme outliers (cap at 5σ for macro series)
        for col in df.select_dtypes(include=[np.number]).columns:
            series = df[col].dropna()
            if len(series) < 30:
                continue
            mu, sigma = series.mean(), series.std()
            if sigma > 0:
                df[col] = df[col].clip(mu - 5 * sigma, mu + 5 * sigma)

        return df

    # ── Feature Engineering ───────────────────────────────────────────────────

    def engineer_price_features(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate technical features from price data.

        Features:
            - Moving averages: SMA 5, 10, 20, 50, 200
            - Momentum: returns over 1, 5, 10, 20, 63, 126, 252 days
            - Volatility: realized vol (20d, 63d), Parkinson, Yang-Zhang
            - Trend: above/below MA, MA crossovers
            - Volume: relative volume, VWAP deviation
            - Mean reversion: z-score from 52-week high, RSI
        """
        dfs = []

        for ticker, group in prices_df.groupby(level="ticker"):
            g = group.droplevel("ticker").copy()

            # ── Moving Averages ───────────────────────────────────────────────
            for window in [5, 10, 20, 50, 200]:
                g[f"sma_{window}"] = g["close"].rolling(window).mean()
                g[f"price_to_sma_{window}"] = g["close"] / g[f"sma_{window}"] - 1

            # ── Momentum ─────────────────────────────────────────────────────
            for period in [1, 5, 10, 20, 63, 126, 252]:
                g[f"mom_{period}d"] = g["close"].pct_change(period)

            # ── Realized Volatility ───────────────────────────────────────────
            log_ret = np.log(g["close"] / g["close"].shift(1))
            g["rvol_20d"] = log_ret.rolling(20).std() * np.sqrt(252)
            g["rvol_63d"] = log_ret.rolling(63).std() * np.sqrt(252)

            # Parkinson volatility (uses high-low)
            if all(c in g.columns for c in ["high", "low"]):
                hl_ratio = np.log(g["high"] / g["low"])
                g["rvol_parkinson_20d"] = (
                    (1 / (4 * np.log(2))) * hl_ratio.pow(2)
                ).rolling(20).mean().pow(0.5) * np.sqrt(252)

            # ── Trend Signals ─────────────────────────────────────────────────
            g["above_sma_50"] = (g["close"] > g["sma_50"]).astype(int)
            g["above_sma_200"] = (g["close"] > g["sma_200"]).astype(int)
            g["golden_cross"] = (
                (g["sma_50"] > g["sma_200"]) &
                (g["sma_50"].shift(1) <= g["sma_200"].shift(1))
            ).astype(int)
            g["death_cross"] = (
                (g["sma_50"] < g["sma_200"]) &
                (g["sma_50"].shift(1) >= g["sma_200"].shift(1))
            ).astype(int)

            # ── RSI ───────────────────────────────────────────────────────────
            delta = g["close"].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            g["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-10))

            # ── Volume ────────────────────────────────────────────────────────
            if "volume" in g.columns:
                g["vol_ratio_20d"] = g["volume"] / g["volume"].rolling(20).mean()
                if "close" in g.columns:
                    g["vwap_20d"] = (
                        (g["close"] * g["volume"]).rolling(20).sum() /
                        g["volume"].rolling(20).sum()
                    )
                    g["price_to_vwap"] = g["close"] / g["vwap_20d"] - 1

            # ── 52-Week Z-Score ───────────────────────────────────────────────
            g["z_52w"] = (
                (g["close"] - g["close"].rolling(252).mean()) /
                (g["close"].rolling(252).std() + 1e-10)
            )
            g["pct_from_52w_high"] = g["close"] / g["close"].rolling(252).max() - 1

            g["ticker"] = ticker
            dfs.append(g)

        result = pd.concat(dfs)
        result = result.reset_index().set_index(["date", "ticker"])
        return result

    # ── Merge All Sources ─────────────────────────────────────────────────────

    def merge_all(
        self,
        prices: pd.DataFrame,
        macro: pd.DataFrame,
        sentiment: pd.DataFrame,
        altdata: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Merge all data sources into a single analysis-ready DataFrame.

        Index: (date, ticker) — multi-index
        Columns: price features + macro + sentiment + altdata, all aligned to date
        """
        logger.info("Merging all data sources")

        # ── Base: engineered price features ──────────────────────────────────
        base = self.engineer_price_features(prices)
        base = base.reset_index()

        # ── Macro: align to business day, ffill ───────────────────────────────
        if macro is not None and not macro.empty:
            macro_clean = self.clean_macro(macro)
            macro_clean.index.name = "date"
            macro_cols = macro_clean.add_prefix("macro_")
            base = base.merge(
                macro_cols.reset_index(), on="date", how="left"
            )

        # ── Sentiment: daily aggregate ────────────────────────────────────────
        if sentiment is not None and not sentiment.empty:
            sent_cols = sentiment.add_prefix("news_")
            sent_cols.index.name = "date"
            base = base.merge(
                sent_cols.reset_index(), on="date", how="left"
            )

        # ── Alt Data ──────────────────────────────────────────────────────────
        for source_name, alt_df in (altdata or {}).items():
            if alt_df is not None and not alt_df.empty:
                try:
                    alt_df.index.name = "date"
                    prefixed = alt_df.add_prefix(f"alt_{source_name}_")
                    base = base.merge(
                        prefixed.reset_index(), on="date", how="left"
                    )
                except Exception as e:
                    logger.warning(f"Could not merge {source_name}: {e}")

        base = base.set_index(["date", "ticker"]).sort_index()
        logger.success(f"Merged dataset: {base.shape}")
        return base
EOF_QUANT_AGENT_FILE

# ── data_pipeline/storage/__init__.py ───────────────────────────
cat > data_pipeline/storage/__init__.py << 'HEREDOC'
HEREDOC

# ── data_pipeline/storage/duckdb_storage.py ─────────────────────
cat > data_pipeline/storage/duckdb_storage.py << 'EOF_QUANT_AGENT_FILE'
"""
DuckDB Storage Backend
Persists pipeline outputs to DuckDB with partitioning, indexing, and query interface.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import duckdb
import pandas as pd
import numpy as np
from loguru import logger

from config.settings import CONFIG


class DuckDBStorage:
    """
    High-performance columnar storage using DuckDB.

    Tables:
        - prices_daily       : OHLCV + technical features
        - macro_daily        : FRED macro indicators
        - news_articles      : Raw article sentiment scores
        - news_daily         : Aggregated daily sentiment
        - altdata_fear_greed : CNN Fear & Greed Index
        - altdata_putcall    : CBOE P/C ratios
        - pipeline_runs      : Audit log of pipeline executions
    """

    SCHEMA = {
        "prices_daily": """
            CREATE TABLE IF NOT EXISTS prices_daily (
                date            DATE NOT NULL,
                ticker          VARCHAR NOT NULL,
                open            DOUBLE,
                high            DOUBLE,
                low             DOUBLE,
                close           DOUBLE,
                adj_close       DOUBLE,
                volume          BIGINT,
                returns_1d      DOUBLE,
                returns_5d      DOUBLE,
                log_returns     DOUBLE,
                sma_20          DOUBLE,
                sma_50          DOUBLE,
                sma_200         DOUBLE,
                rsi_14          DOUBLE,
                rvol_20d        DOUBLE,
                rvol_63d        DOUBLE,
                z_52w           DOUBLE,
                loaded_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (date, ticker)
            )
        """,
        "macro_daily": """
            CREATE TABLE IF NOT EXISTS macro_daily (
                date            DATE NOT NULL PRIMARY KEY,
                dff             DOUBLE,
                dgs10           DOUBLE,
                dgs2            DOUBLE,
                yield_curve_10_2 DOUBLE,
                cpiaucsl        DOUBLE,
                cpi_yoy         DOUBLE,
                unrate          DOUBLE,
                vixcls          DOUBLE,
                bamlh0a0hym2    DOUBLE,
                hy_spread_z     DOUBLE,
                recession_risk_score INTEGER,
                loaded_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "news_daily": """
            CREATE TABLE IF NOT EXISTS news_daily (
                date                DATE NOT NULL PRIMARY KEY,
                article_count       INTEGER,
                sentiment_mean      DOUBLE,
                sentiment_std       DOUBLE,
                positive_pct        DOUBLE,
                negative_pct        DOUBLE,
                bull_bear_spread    DOUBLE,
                sentiment_momentum  DOUBLE,
                loaded_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "altdata_fear_greed": """
            CREATE TABLE IF NOT EXISTS altdata_fear_greed (
                date                DATE NOT NULL PRIMARY KEY,
                fear_greed_value    INTEGER,
                fear_greed_label    VARCHAR,
                fear_greed_5d_ma    DOUBLE,
                contrarian_signal   DOUBLE,
                loaded_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "altdata_putcall": """
            CREATE TABLE IF NOT EXISTS altdata_putcall (
                date                DATE NOT NULL PRIMARY KEY,
                equity_put_call_ratio DOUBLE,
                total_put_call_ratio  DOUBLE,
                index_put_call_ratio  DOUBLE,
                loaded_at           TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "pipeline_runs": """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id          VARCHAR PRIMARY KEY,
                run_type        VARCHAR,
                started_at      TIMESTAMP,
                completed_at    TIMESTAMP,
                status          VARCHAR,
                rows_processed  BIGINT,
                errors          JSON,
                metadata        JSON
            )
        """,
        "fundamentals": """
            CREATE TABLE IF NOT EXISTS fundamentals (
                as_of           DATE NOT NULL,
                ticker          VARCHAR NOT NULL,
                market_cap      DOUBLE,
                pe_trailing     DOUBLE,
                pe_forward      DOUBLE,
                pb_ratio        DOUBLE,
                ev_ebitda       DOUBLE,
                gross_margin    DOUBLE,
                net_margin      DOUBLE,
                roe             DOUBLE,
                debt_to_equity  DOUBLE,
                beta            DOUBLE,
                sector          VARCHAR,
                industry        VARCHAR,
                loaded_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (as_of, ticker)
            )
        """,
    }

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or CONFIG.storage.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ── Init ──────────────────────────────────────────────────────────────────

    def _init_schema(self):
        with duckdb.connect(str(self.db_path)) as con:
            for table_name, ddl in self.SCHEMA.items():
                con.execute(ddl)
        logger.debug(f"DuckDB schema initialized: {self.db_path}")

    def _conn(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path))

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert(
        self,
        df: pd.DataFrame,
        table_name: str,
        primary_keys: List[str],
        if_exists: str = "replace",  # "replace" | "append" | "ignore"
    ) -> int:
        """
        Upsert DataFrame rows into a DuckDB table.

        Args:
            df: DataFrame to write
            table_name: Target table
            primary_keys: Columns that identify a unique row
            if_exists: Conflict strategy

        Returns:
            Number of rows written
        """
        if df.empty:
            logger.warning(f"Skipping upsert to {table_name}: empty DataFrame")
            return 0

        df = df.copy().reset_index()

        # Normalize column names to match schema
        df.columns = [c.lower().replace("-", "_") for c in df.columns]

        with self._conn() as con:
            # Register the df as a temp view
            con.register("_stage", df)

            if if_exists == "replace":
                # DELETE existing rows with matching PKs, then INSERT
                pk_conditions = " AND ".join(
                    [f"t.{pk} = s.{pk}" for pk in primary_keys]
                )
                try:
                    con.execute(f"""
                        DELETE FROM {table_name}
                        WHERE EXISTS (
                            SELECT 1 FROM _stage s WHERE {pk_conditions.replace('t.', f'{table_name}.')}
                        )
                    """)
                except Exception:
                    pass  # Table may not have matching rows yet

            # Get matching columns between df and table
            try:
                table_cols = con.execute(
                    f"SELECT column_name FROM information_schema.columns WHERE table_name = '{table_name}'"
                ).fetchdf()["column_name"].tolist()

                df_cols = [c for c in df.columns if c in table_cols and c != "loaded_at"]
                col_list = ", ".join(df_cols)

                con.execute(f"""
                    INSERT OR IGNORE INTO {table_name} ({col_list})
                    SELECT {col_list} FROM _stage
                """)
            except Exception as e:
                # Fallback: direct write
                logger.debug(f"Schema-aware insert failed, using fallback: {e}")
                con.execute(f"INSERT OR IGNORE INTO {table_name} SELECT * FROM _stage")

            row_count = len(df)

        logger.info(f"  Upserted {row_count:,} rows → {table_name}")
        return row_count

    # ── Specific Writers ──────────────────────────────────────────────────────

    def write_prices(self, df: pd.DataFrame) -> int:
        # Select only schema columns
        cols = ["open", "high", "low", "close", "adj_close", "volume",
                "returns_1d", "returns_5d", "log_returns",
                "sma_20", "sma_50", "sma_200", "rsi_14",
                "rvol_20d", "rvol_63d", "z_52w"]
        available = [c for c in cols if c in df.columns]
        return self.upsert(df[available], "prices_daily", ["date", "ticker"])

    def write_macro(self, df: pd.DataFrame) -> int:
        return self.upsert(df, "macro_daily", ["date"])

    def write_news_sentiment(self, df: pd.DataFrame) -> int:
        return self.upsert(df, "news_daily", ["date"])

    def write_fear_greed(self, df: pd.DataFrame) -> int:
        return self.upsert(df, "altdata_fear_greed", ["date"])

    def write_fundamentals(self, df: pd.DataFrame) -> int:
        return self.upsert(df, "fundamentals", ["as_of", "ticker"])

    # ── Query Interface ───────────────────────────────────────────────────────

    def query(self, sql: str) -> pd.DataFrame:
        """Execute arbitrary SQL and return DataFrame."""
        with self._conn() as con:
            return con.execute(sql).fetchdf()

    def get_prices(
        self,
        tickers: Optional[List[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Query price data with optional filters."""
        col_clause = ", ".join(columns) if columns else "*"
        conditions = []
        params = []

        if tickers:
            placeholders = ", ".join(["?" for _ in tickers])
            conditions.append(f"ticker IN ({placeholders})")
            params.extend(tickers)
        if start:
            conditions.append("date >= ?")
            params.append(start)
        if end:
            conditions.append("date <= ?")
            params.append(end)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"SELECT {col_clause} FROM prices_daily {where} ORDER BY date, ticker"

        with self._conn() as con:
            return con.execute(sql, params).fetchdf()

    def get_feature_matrix(
        self,
        ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Get a full feature matrix for a single ticker, joining all tables.
        Ready for ML model input.
        """
        conditions = ["p.ticker = ?"]
        params = [ticker]
        if start:
            conditions.append("p.date >= ?")
            params.append(start)
        if end:
            conditions.append("p.date <= ?")
            params.append(end)

        where = f"WHERE {' AND '.join(conditions)}"

        sql = f"""
            SELECT
                p.date,
                p.ticker,
                p.close, p.returns_1d, p.returns_5d, p.log_returns,
                p.sma_20, p.sma_50, p.sma_200, p.rsi_14,
                p.rvol_20d, p.rvol_63d, p.z_52w,
                m.dff, m.dgs10, m.yield_curve_10_2, m.cpi_yoy,
                m.unrate, m.vixcls, m.hy_spread_z, m.recession_risk_score,
                n.sentiment_mean, n.bull_bear_spread, n.sentiment_momentum,
                fg.fear_greed_value, fg.contrarian_signal,
                pc.equity_put_call_ratio
            FROM prices_daily p
            LEFT JOIN macro_daily m ON p.date = m.date
            LEFT JOIN news_daily n ON p.date = n.date
            LEFT JOIN altdata_fear_greed fg ON p.date = fg.date
            LEFT JOIN altdata_putcall pc ON p.date = pc.date
            {where}
            ORDER BY p.date
        """
        with self._conn() as con:
            return con.execute(sql, params).fetchdf()

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def table_stats(self) -> pd.DataFrame:
        """Return row counts and date ranges for all tables."""
        stats = []
        tables = list(self.SCHEMA.keys())
        with self._conn() as con:
            for t in tables:
                try:
                    row = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()
                    stats.append({"table": t, "rows": row[0]})
                except Exception:
                    stats.append({"table": t, "rows": 0})
        return pd.DataFrame(stats)

    def log_pipeline_run(
        self,
        run_id: str,
        run_type: str,
        started_at: datetime,
        completed_at: datetime,
        status: str,
        rows_processed: int,
        errors: List[str] = None,
        metadata: Dict = None,
    ):
        """Log pipeline execution to audit table."""
        import json
        with self._conn() as con:
            con.execute("""
                INSERT OR REPLACE INTO pipeline_runs
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [
                run_id, run_type, started_at, completed_at,
                status, rows_processed,
                json.dumps(errors or []),
                json.dumps(metadata or {}),
            ])
EOF_QUANT_AGENT_FILE

# ── data_pipeline/versioning/__init__.py ────────────────────────
cat > data_pipeline/versioning/__init__.py << 'HEREDOC'
HEREDOC

# ── data_pipeline/versioning/version_manager.py ─────────────────
cat > data_pipeline/versioning/version_manager.py << 'EOF_QUANT_AGENT_FILE'
"""
Data Version Manager
Handles timestamped snapshots, lineage tracking, and version diffing.
Stores version metadata in a DuckDB registry.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import duckdb
from loguru import logger

from config.settings import CONFIG, VERSIONED_DIR, DATA_DIR


class DataVersionManager:
    """
    Version control for pipeline datasets.

    Features:
        - Immutable timestamped snapshots (data lake pattern)
        - Content hashing for change detection
        - Lineage tracking (source → processed → versioned)
        - Version comparison / diff
        - Tag-based release management (e.g., "production", "backtest_v3")
        - Automatic purging of old versions

    Storage layout:
        versioned/
          {dataset}/
            {version_id}/          ← e.g., 20241215_143022_abc123
              data.parquet
              metadata.json
            latest → symlink
          registry.duckdb           ← Version index + lineage
    """

    VERSION_DB = DATA_DIR / "version_registry.duckdb"

    def __init__(self, storage_dir: Path = None):
        self.storage_dir = storage_dir or VERSIONED_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._init_registry()

    # ── Registry DB ───────────────────────────────────────────────────────────

    def _init_registry(self):
        """Initialize DuckDB version registry."""
        with duckdb.connect(str(self.VERSION_DB)) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS versions (
                    version_id      VARCHAR PRIMARY KEY,
                    dataset_name    VARCHAR NOT NULL,
                    created_at      TIMESTAMP NOT NULL,
                    content_hash    VARCHAR,
                    row_count       BIGINT,
                    col_count       INTEGER,
                    file_size_bytes BIGINT,
                    file_path       VARCHAR,
                    tags            JSON,
                    metadata        JSON,
                    parent_version  VARCHAR,
                    source_versions JSON,
                    is_latest       BOOLEAN DEFAULT FALSE
                )
            """)

            con.execute("""
                CREATE TABLE IF NOT EXISTS lineage (
                    lineage_id      VARCHAR PRIMARY KEY,
                    output_version  VARCHAR NOT NULL,
                    input_versions  JSON,
                    transformation  VARCHAR,
                    created_at      TIMESTAMP NOT NULL,
                    params          JSON
                )
            """)
        logger.debug("Version registry initialized")

    # ── Content Hashing ───────────────────────────────────────────────────────

    @staticmethod
    def _hash_dataframe(df: pd.DataFrame) -> str:
        """Compute a stable content hash for a DataFrame."""
        try:
            # Hash the serialized parquet bytes
            import io
            buf = io.BytesIO()
            df.to_parquet(buf)
            return hashlib.sha256(buf.getvalue()).hexdigest()[:16]
        except Exception:
            # Fallback: hash string representation
            return hashlib.md5(df.to_csv().encode()).hexdigest()[:16]

    # ── Version ID ────────────────────────────────────────────────────────────

    @staticmethod
    def _make_version_id(dataset_name: str, content_hash: str) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{content_hash[:8]}"

    # ── Save Version ──────────────────────────────────────────────────────────

    def save(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
        parent_version: Optional[str] = None,
        source_versions: Optional[Dict[str, str]] = None,
        force: bool = False,
    ) -> str:
        """
        Save a DataFrame as a new versioned snapshot.

        Args:
            df: DataFrame to version
            dataset_name: Logical name (e.g., "prices", "macro_features")
            tags: List of tags (e.g., ["production", "validated"])
            metadata: Arbitrary metadata dict
            parent_version: Parent version ID (for derived datasets)
            source_versions: {source_name: version_id} for lineage
            force: Save even if content hash matches latest

        Returns:
            version_id (e.g., "20241215_143022_abc12345")
        """
        content_hash = self._hash_dataframe(df)
        version_id = self._make_version_id(dataset_name, content_hash)

        # ── Check for duplicate content ───────────────────────────────────────
        if not force:
            existing = self.get_latest(dataset_name)
            if existing is not None and existing.get("content_hash", "") == content_hash:
                logger.info(f"  ↩ {dataset_name}: No changes detected (hash={content_hash})")
                return existing["version_id"]

        # ── Create storage path ───────────────────────────────────────────────
        version_dir = self.storage_dir / dataset_name / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = version_dir / "data.parquet"

        # ── Save data ─────────────────────────────────────────────────────────
        df.to_parquet(parquet_path, compression="snappy", index=True)
        file_size = parquet_path.stat().st_size

        # ── Save metadata JSON ────────────────────────────────────────────────
        meta = {
            "version_id": version_id,
            "dataset_name": dataset_name,
            "created_at": datetime.now().isoformat(),
            "content_hash": content_hash,
            "row_count": len(df),
            "col_count": len(df.columns),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "index_type": str(df.index.dtype),
            "date_range": {
                "start": str(df.index.min()) if hasattr(df.index, "min") else None,
                "end": str(df.index.max()) if hasattr(df.index, "max") else None,
            },
            "tags": tags or [],
            "metadata": metadata or {},
            "parent_version": parent_version,
            "source_versions": source_versions or {},
        }
        (version_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

        # ── Update latest symlink ─────────────────────────────────────────────
        latest_link = self.storage_dir / dataset_name / "latest"
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()
        latest_link.symlink_to(version_dir.resolve())

        # ── Register in DuckDB ────────────────────────────────────────────────
        with duckdb.connect(str(self.VERSION_DB)) as con:
            # Unset previous latest
            con.execute(
                "UPDATE versions SET is_latest = FALSE WHERE dataset_name = ?",
                [dataset_name]
            )
            con.execute("""
                INSERT INTO versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, TRUE)
            """, [
                version_id, dataset_name, datetime.now(),
                content_hash, len(df), len(df.columns),
                file_size, str(parquet_path),
                json.dumps(tags or []),
                json.dumps(metadata or {}),
                parent_version,
                json.dumps(source_versions or {}),
            ])

        logger.success(f"  ✓ Versioned: {dataset_name}@{version_id} ({len(df)} rows, {file_size/1024:.1f}KB)")
        return version_id

    # ── Load Version ──────────────────────────────────────────────────────────

    def load(
        self,
        dataset_name: str,
        version_id: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load a versioned dataset.

        Args:
            dataset_name: Dataset name
            version_id: Specific version (defaults to latest)
            tag: Load by tag (e.g., "production")

        Returns:
            DataFrame
        """
        if tag:
            version_info = self._get_by_tag(dataset_name, tag)
        elif version_id:
            version_info = self._get_version(version_id)
        else:
            version_info = self.get_latest(dataset_name)

        if version_info is None:
            raise FileNotFoundError(f"No version found for {dataset_name}")

        path = Path(version_info["file_path"])
        if not path.exists():
            raise FileNotFoundError(f"Data file missing: {path}")

        df = pd.read_parquet(path)
        logger.info(f"Loaded {dataset_name}@{version_info['version_id']} ({len(df)} rows)")
        return df

    # ── Query Registry ────────────────────────────────────────────────────────

    def get_latest(self, dataset_name: str) -> Optional[Dict]:
        """Get metadata for the latest version of a dataset."""
        with duckdb.connect(str(self.VERSION_DB)) as con:
            result = con.execute(
                "SELECT * FROM versions WHERE dataset_name = ? AND is_latest = TRUE",
                [dataset_name]
            ).fetchdf()
        if result.empty:
            return None
        return result.iloc[0].to_dict()

    def list_versions(
        self,
        dataset_name: str,
        limit: int = 20
    ) -> pd.DataFrame:
        """List all versions of a dataset."""
        with duckdb.connect(str(self.VERSION_DB)) as con:
            return con.execute("""
                SELECT version_id, created_at, row_count, file_size_bytes,
                       content_hash, tags, is_latest
                FROM versions
                WHERE dataset_name = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, [dataset_name, limit]).fetchdf()

    def list_datasets(self) -> pd.DataFrame:
        """List all registered datasets with their latest version info."""
        with duckdb.connect(str(self.VERSION_DB)) as con:
            return con.execute("""
                SELECT dataset_name,
                       COUNT(*) as version_count,
                       MAX(created_at) as last_updated,
                       SUM(file_size_bytes) as total_size_bytes
                FROM versions
                GROUP BY dataset_name
                ORDER BY last_updated DESC
            """).fetchdf()

    def _get_version(self, version_id: str) -> Optional[Dict]:
        with duckdb.connect(str(self.VERSION_DB)) as con:
            result = con.execute(
                "SELECT * FROM versions WHERE version_id = ?", [version_id]
            ).fetchdf()
        return result.iloc[0].to_dict() if not result.empty else None

    def _get_by_tag(self, dataset_name: str, tag: str) -> Optional[Dict]:
        with duckdb.connect(str(self.VERSION_DB)) as con:
            result = con.execute("""
                SELECT * FROM versions
                WHERE dataset_name = ?
                  AND tags LIKE ?
                ORDER BY created_at DESC
                LIMIT 1
            """, [dataset_name, f'%"{tag}"%']).fetchdf()
        return result.iloc[0].to_dict() if not result.empty else None

    # ── Tag Management ────────────────────────────────────────────────────────

    def tag_version(self, version_id: str, tags: List[str]):
        """Add tags to an existing version."""
        with duckdb.connect(str(self.VERSION_DB)) as con:
            existing = con.execute(
                "SELECT tags FROM versions WHERE version_id = ?", [version_id]
            ).fetchone()
            if existing:
                current_tags = json.loads(existing[0] or "[]")
                new_tags = list(set(current_tags + tags))
                con.execute(
                    "UPDATE versions SET tags = ? WHERE version_id = ?",
                    [json.dumps(new_tags), version_id]
                )
        logger.info(f"Tagged {version_id} with {tags}")

    # ── Diff ──────────────────────────────────────────────────────────────────

    def diff(
        self, dataset_name: str, v1_id: str = None, v2_id: str = None
    ) -> Dict[str, Any]:
        """
        Compare two versions of a dataset.

        Returns:
            Dict with row/column changes, schema changes, value statistics
        """
        versions = self.list_versions(dataset_name, limit=2)
        if len(versions) < 2 and not (v1_id and v2_id):
            return {"error": "Need at least 2 versions to diff"}

        v1_id = v1_id or versions.iloc[1]["version_id"]
        v2_id = v2_id or versions.iloc[0]["version_id"]

        df1 = self.load(dataset_name, version_id=v1_id)
        df2 = self.load(dataset_name, version_id=v2_id)

        result = {
            "v1": v1_id, "v2": v2_id,
            "rows_added": len(df2) - len(df1),
            "cols_added": len(set(df2.columns) - set(df1.columns)),
            "cols_removed": len(set(df1.columns) - set(df2.columns)),
            "new_columns": list(set(df2.columns) - set(df1.columns)),
            "removed_columns": list(set(df1.columns) - set(df2.columns)),
            "null_pct_change": {},
        }

        # Null pct delta for common columns
        common = set(df1.columns) & set(df2.columns)
        for col in list(common)[:10]:  # Sample 10 columns
            n1 = df1[col].isna().mean()
            n2 = df2[col].isna().mean()
            if abs(n1 - n2) > 0.01:
                result["null_pct_change"][col] = {"before": round(n1, 4), "after": round(n2, 4)}

        return result

    # ── Purge old versions ────────────────────────────────────────────────────

    def purge(self, dataset_name: str, keep_n: int = 5, keep_tags: List[str] = None):
        """
        Remove old versions keeping the N most recent + tagged versions.

        Args:
            dataset_name: Dataset to purge
            keep_n: Number of most recent versions to keep
            keep_tags: Tags to preserve regardless of age
        """
        with duckdb.connect(str(self.VERSION_DB)) as con:
            all_versions = con.execute("""
                SELECT version_id, created_at, tags, is_latest, file_path
                FROM versions
                WHERE dataset_name = ?
                ORDER BY created_at DESC
            """, [dataset_name]).fetchdf()

        if len(all_versions) <= keep_n:
            return

        keep_tags = keep_tags or ["production", "release"]
        versions_to_keep = set(all_versions.head(keep_n)["version_id"])

        # Also keep tagged versions
        for _, row in all_versions.iterrows():
            tags = json.loads(row.get("tags") or "[]")
            if any(t in keep_tags for t in tags):
                versions_to_keep.add(row["version_id"])

        versions_to_purge = all_versions[~all_versions["version_id"].isin(versions_to_keep)]
        purged = 0

        for _, row in versions_to_purge.iterrows():
            try:
                version_dir = Path(row["file_path"]).parent
                if version_dir.exists():
                    shutil.rmtree(version_dir)
                purged += 1
            except Exception as e:
                logger.warning(f"Could not purge {row['version_id']}: {e}")

        with duckdb.connect(str(self.VERSION_DB)) as con:
            con.execute(
                "DELETE FROM versions WHERE version_id IN (SELECT UNNEST(?::VARCHAR[]))",
                [list(versions_to_purge["version_id"])]
            )

        logger.info(f"Purged {purged} old versions of {dataset_name}")
EOF_QUANT_AGENT_FILE

# ── pipeline.py ─────────────────────────────────────────────────
cat > pipeline.py << 'EOF_QUANT_AGENT_FILE'
"""
Quant Agent - Data Pipeline Orchestrator
Phase 2: Multi-Source Data Collection + Versioning

Run:
    python pipeline.py --mode full          # Full collection run
    python pipeline.py --mode prices        # Prices only
    python pipeline.py --mode macro         # FRED macro only
    python pipeline.py --mode schedule      # Continuous scheduled runs
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger
from config.settings import CONFIG
from data_pipeline.collectors.yfinance_collector import YFinanceCollector
from data_pipeline.collectors.fred_collector import FREDCollector
from data_pipeline.collectors.news_collector import NewsSentimentCollector
from data_pipeline.collectors.altdata_collector import AltDataCollector
from data_pipeline.processors.data_processor import DataProcessor
from data_pipeline.storage.duckdb_storage import DuckDBStorage
from data_pipeline.versioning.version_manager import DataVersionManager
from utils.logger import log


class DataPipeline:
    """
    Phase 2 Data Pipeline.

    Collection flow:
        1. YFinance   -> prices, fundamentals, options P/C
        2. FRED       -> macro indicators + derived signals
        3. NewsAPI    -> articles -> sentiment scores -> daily aggregates
        4. AltData    -> Fear & Greed, CBOE P/C, AAII, insider trades
        5. Processor  -> quality gate, cleaning, feature engineering
        6. Storage    -> DuckDB (queryable) + Parquet (versioned archive)
        7. Versioning -> immutable snapshots with content hashing
    """

    def __init__(self):
        self.cfg = CONFIG
        self.db = DuckDBStorage()
        self.version_mgr = DataVersionManager()
        self.processor = DataProcessor()
        self._yf: Optional[YFinanceCollector] = None
        self._fred: Optional[FREDCollector] = None
        self._news: Optional[NewsSentimentCollector] = None
        self._alt: Optional[AltDataCollector] = None

    @property
    def yf(self) -> YFinanceCollector:
        if self._yf is None:
            self._yf = YFinanceCollector()
        return self._yf

    @property
    def fred(self) -> FREDCollector:
        if self._fred is None:
            self._fred = FREDCollector()
        return self._fred

    @property
    def news(self) -> NewsSentimentCollector:
        if self._news is None:
            self._news = NewsSentimentCollector()
        return self._news

    @property
    def alt(self) -> AltDataCollector:
        if self._alt is None:
            self._alt = AltDataCollector()
        return self._alt

    def run_prices(self, tickers=None) -> Dict:
        log.info("Prices Pipeline")
        prices = self.yf.collect_price_history(tickers)
        fundamentals = self.yf.collect_fundamentals(tickers)
        options = self.yf.collect_options_data(tickers)
        qr = self.processor.quality_check(prices.reset_index(), "prices", required_columns=["close", "volume"])
        if not qr.passed:
            log.warning(f"Price quality check FAILED: {qr}")
        features = self.processor.engineer_price_features(prices)
        self.db.write_prices(features.reset_index())
        if not fundamentals.empty:
            fundamentals["as_of"] = datetime.today().date()
            self.db.write_fundamentals(fundamentals)
        v_id = self.version_mgr.save(features, "prices_features", tags=["prices"])
        v_id_raw = self.version_mgr.save(prices, "prices_raw", tags=["raw"])
        log.success(f"Prices versioned: features@{v_id}, raw@{v_id_raw}")
        return {"prices": prices, "features": features, "fundamentals": fundamentals,
                "options": options, "price_version": v_id}

    def run_macro(self) -> Dict:
        log.info("Macro Pipeline")
        macro = self.fred.collect_all()
        if macro.empty:
            log.warning("No macro data collected")
            return {}
        self.processor.quality_check(macro, "macro")
        macro_clean = self.processor.clean_macro(macro)
        self.db.write_macro(macro_clean)
        v_id = self.version_mgr.save(macro_clean, "macro_daily", tags=["macro"])
        log.success(f"Macro versioned: @{v_id}")
        return {"macro": macro_clean, "version": v_id}

    def run_news(self) -> Dict:
        log.info("News Sentiment Pipeline")
        news_results = self.news.collect_all()
        articles = news_results.get("articles")
        daily = news_results.get("daily_sentiment")
        v_id = None
        if daily is not None and not daily.empty:
            self.db.write_news_sentiment(daily)
            v_id = self.version_mgr.save(daily, "news_sentiment", tags=["news"])
            log.success(f"News sentiment versioned: @{v_id}")
        return {"articles": articles, "daily": daily, "version": v_id}

    def run_altdata(self) -> Dict:
        log.info("Alternative Data Pipeline")
        alt_results = self.alt.collect_all()
        fg = alt_results.get("fear_greed")
        if fg is not None and not fg.empty:
            self.db.write_fear_greed(fg)
            self.version_mgr.save(fg, "fear_greed", tags=["altdata"])
        pc = alt_results.get("putcall_cboe")
        if pc is not None and not pc.empty:
            self.db.upsert(pc, "altdata_putcall", ["date"])
            self.version_mgr.save(pc, "putcall_ratio", tags=["altdata"])
        return alt_results

    def run_full(self, tickers=None) -> Dict:
        run_id = str(uuid.uuid4())[:8]
        started_at = datetime.now()
        log.info("=" * 60)
        log.info(f"QUANT AGENT PIPELINE - FULL RUN [{run_id}]")
        log.info(f"Started: {started_at.strftime('%Y-%m-%d %H:%M:%S')}")
        log.info("=" * 60)

        errors = []
        rows_total = 0
        all_results = {}

        for name, fn, args in [
            ("prices", self.run_prices, {"tickers": tickers}),
            ("macro",  self.run_macro,  {}),
            ("news",   self.run_news,   {}),
            ("altdata",self.run_altdata,{}),
        ]:
            try:
                all_results[name] = fn(**args)
                log.info(f"  [OK] {name}")
            except Exception as e:
                log.error(f"  [FAIL] {name}: {e}")
                errors.append(f"{name}: {str(e)}")

        # Merge all sources into master feature set
        try:
            if "prices" in all_results and "macro" in all_results:
                merged = self.processor.merge_all(
                    prices=all_results["prices"].get("prices"),
                    macro=all_results["macro"].get("macro"),
                    sentiment=all_results.get("news", {}).get("daily"),
                    altdata={
                        "fear_greed": all_results.get("altdata", {}).get("fear_greed"),
                        "putcall": all_results.get("altdata", {}).get("putcall_cboe"),
                    },
                )
                v_id = self.version_mgr.save(
                    merged, "master_features", tags=["production"],
                    source_versions={
                        "prices": all_results["prices"].get("price_version", ""),
                        "macro": all_results["macro"].get("version", ""),
                    }
                )
                rows_total = len(merged)
                log.success(f"Master feature set: {merged.shape} -> @{v_id}")
                all_results["master"] = {"df": merged, "version": v_id}
        except Exception as e:
            log.error(f"Merge failed: {e}")
            errors.append(f"merge: {str(e)}")

        completed_at = datetime.now()
        status = "SUCCESS" if not errors else "PARTIAL" if all_results else "FAILED"
        self.db.log_pipeline_run(
            run_id=run_id, run_type="full",
            started_at=started_at, completed_at=completed_at,
            status=status, rows_processed=rows_total, errors=errors,
        )

        duration = (completed_at - started_at).total_seconds()
        log.info(f"Pipeline [{run_id}] {status} | {duration:.1f}s | {rows_total:,} rows | {len(errors)} errors")
        return all_results

    def status(self):
        log.info("Pipeline Status")
        print(self.db.table_stats().to_string())
        print("\nVersioned Datasets:")
        print(self.version_mgr.list_datasets().to_string())


def main():
    parser = argparse.ArgumentParser(description="Quant Agent - Data Pipeline")
    parser.add_argument("--mode",
                        choices=["full", "prices", "macro", "news", "altdata", "status", "schedule"],
                        default="full")
    parser.add_argument("--tickers", nargs="*", help="Override default tickers")
    parser.add_argument("--interval", type=int, default=60, help="Schedule interval (minutes)")
    args = parser.parse_args()

    pipeline = DataPipeline()

    if args.mode == "full":
        pipeline.run_full(tickers=args.tickers)
    elif args.mode == "prices":
        pipeline.run_prices(tickers=args.tickers)
    elif args.mode == "macro":
        pipeline.run_macro()
    elif args.mode == "news":
        pipeline.run_news()
    elif args.mode == "altdata":
        pipeline.run_altdata()
    elif args.mode == "status":
        pipeline.status()
    elif args.mode == "schedule":
        import schedule
        import time
        log.info(f"Scheduling pipeline every {args.interval} minutes")
        schedule.every(args.interval).minutes.do(pipeline.run_full)
        schedule.every().day.at("09:30").do(pipeline.run_prices)
        schedule.every().day.at("16:30").do(pipeline.run_prices)
        while True:
            schedule.run_pending()
            time.sleep(30)


if __name__ == "__main__":
    main()
EOF_QUANT_AGENT_FILE

# ── feature_engineering/__init__.py ─────────────────────────────
cat > feature_engineering/__init__.py << 'HEREDOC'
HEREDOC

# ── feature_engineering/base.py ─────────────────────────────────
cat > feature_engineering/base.py << 'EOF_QUANT_AGENT_FILE'
"""
Feature Engineering - Base Classes & Utilities
All feature calculators inherit from FeatureBase.
"""
from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
# Feature Metadata
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureMeta:
    """Describes a single engineered feature."""
    name: str
    group: str                          # "technical" | "factor" | "timeseries"
    subgroup: str                       # "momentum" | "volatility" | etc.
    description: str
    lookback_days: int                  # Minimum history required
    is_normalized: bool = False
    unit: str = ""                      # "ratio" | "%" | "days" | ""
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Base Calculator
# ─────────────────────────────────────────────────────────────────────────────

class FeatureBase(ABC):
    """
    Abstract base for all feature calculators.

    Contract:
        - Input:  pd.DataFrame indexed by date, single ticker
        - Output: pd.DataFrame with same index, new feature columns appended
        - Never modifies input in place
        - Logs timing and column counts
    """

    GROUP: ClassVar[str] = "base"
    SUBGROUP: ClassVar[str] = "base"
    MIN_PERIODS: ClassVar[int] = 1

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._feature_registry: List[FeatureMeta] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features and return enriched DataFrame.
        Safe wrapper around _compute() with timing and logging.
        """
        if df.empty:
            logger.warning(f"{self.__class__.__name__}: empty input")
            return df

        n_before = len(df.columns)
        t0 = time.perf_counter()

        try:
            result = self._compute(df.copy())
        except Exception as e:
            logger.error(f"{self.__class__.__name__}.transform failed: {e}")
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        n_new = len(result.columns) - n_before

        if self.verbose or n_new > 0:
            logger.debug(
                f"  {self.__class__.__name__}: +{n_new} features "
                f"({len(result)} rows, {elapsed:.1f}ms)"
            )
        return result

    @abstractmethod
    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Implement feature computation here. Receives a copy of input."""
        ...

    def feature_names(self) -> List[str]:
        """Return list of feature column names this calculator produces."""
        return [f.name for f in self._feature_registry]

    def register(self, meta: FeatureMeta):
        self._feature_registry.append(meta)

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_index() if not df.index.is_monotonic_increasing else df

    @staticmethod
    def _true_range(df: pd.DataFrame) -> pd.Series:
        """True Range: max(H-L, |H-prev_C|, |L-prev_C|)"""
        h, l, c = df["high"], df["low"], df["close"]
        prev_c = c.shift(1)
        tr = pd.concat([
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ], axis=1).max(axis=1)
        return tr

    @staticmethod
    def _ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def _rma(series: pd.Series, period: int) -> pd.Series:
        """Wilder's smoothing (RMA) — used in RSI, ATR, ADX."""
        alpha = 1.0 / period
        return series.ewm(alpha=alpha, adjust=False).mean()

    @staticmethod
    def _zscore(series: pd.Series, window: int) -> pd.Series:
        mu = series.rolling(window).mean()
        sigma = series.rolling(window).std()
        return (series - mu) / (sigma + 1e-10)

    @staticmethod
    def _percentile_rank(series: pd.Series, window: int) -> pd.Series:
        """Rolling percentile rank (0–100)."""
        def _rank(x):
            if len(x) < 2:
                return 50.0
            return (x < x.iloc[-1]).sum() / (len(x) - 1) * 100
        return series.rolling(window).apply(_rank, raw=False)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline: chain multiple calculators
# ─────────────────────────────────────────────────────────────────────────────

class FeaturePipeline:
    """
    Chains multiple FeatureBase calculators in sequence.

    Usage:
        pipeline = FeaturePipeline([
            TechnicalIndicators(),
            FactorCalculator(),
            TimeSeriesFeatures(),
            CrossSectionalNormalizer(),
        ])
        features_df = pipeline.run(prices_df, group_by_ticker=True)
    """

    def __init__(self, calculators: List[FeatureBase]):
        self.calculators = calculators

    def run(
        self,
        df: pd.DataFrame,
        group_by_ticker: bool = True,
    ) -> pd.DataFrame:
        """
        Run the full pipeline.

        Args:
            df: If group_by_ticker=True, expects MultiIndex (date, ticker).
                Otherwise, single-ticker DataFrame indexed by date.
        """
        if group_by_ticker:
            return self._run_grouped(df)
        return self._run_single(df)

    def _run_single(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df
        for calc in self.calculators:
            result = calc.transform(result)
        return result

    def _run_grouped(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply per-ticker calculators, then cross-sectional ones."""
        from feature_engineering.normalization.cross_sectional import CrossSectionalNormalizer

        # Split into per-ticker vs cross-sectional calculators
        per_ticker = [c for c in self.calculators if not isinstance(c, CrossSectionalNormalizer)]
        cross_sec  = [c for c in self.calculators if isinstance(c, CrossSectionalNormalizer)]

        # ── Per-ticker: apply independently ───────────────────────────────────
        tickers = df.index.get_level_values("ticker").unique() if "ticker" in df.index.names else [None]
        ticker_dfs = []

        for ticker in tickers:
            if ticker is not None:
                grp = df.xs(ticker, level="ticker").copy()
            else:
                grp = df.copy()

            for calc in per_ticker:
                grp = calc.transform(grp)

            if ticker is not None:
                grp["ticker"] = ticker
            ticker_dfs.append(grp)

        combined = pd.concat(ticker_dfs)
        if "ticker" in combined.columns:
            combined = combined.reset_index().set_index(["date", "ticker"]).sort_index()

        # ── Cross-sectional: operate across all tickers at each date ──────────
        for calc in cross_sec:
            combined = calc.transform(combined)

        return combined

    def feature_catalog(self) -> pd.DataFrame:
        """Return a DataFrame cataloging all features this pipeline produces."""
        rows = []
        for calc in self.calculators:
            for meta in calc._feature_registry:
                rows.append(meta.to_dict())
        return pd.DataFrame(rows)
EOF_QUANT_AGENT_FILE

# ── feature_engineering/technical/__init__.py ───────────────────
cat > feature_engineering/technical/__init__.py << 'HEREDOC'
HEREDOC

# ── feature_engineering/technical/indicators.py ─────────────────
cat > feature_engineering/technical/indicators.py << 'EOF_QUANT_AGENT_FILE'
"""
Technical Indicators
Implements: RSI, MACD, Bollinger Bands, ATR, ADX, Stochastic,
            Ichimoku, OBV, VWAP, Keltner, Donchian, CMF, MFI
All calculations are pure-pandas/numpy — no TA-Lib dependency.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class TechnicalIndicators(FeatureBase):
    """
    Full suite of technical indicators.

    Required input columns: close, high, low, volume  (open optional)
    All indicator parameters are configurable at init.

    Output columns (prefix = 'ti_'):
        RSI family:   ti_rsi_7/14/21
        MACD family:  ti_macd, ti_macd_signal, ti_macd_hist, ti_macd_cross_bull/bear
        Bollinger:    ti_bb_upper/mid/lower, ti_bb_pct, ti_bb_width, ti_bb_squeeze
        ATR family:   ti_atr_14, ti_atr_pct, ti_natr
        ADX family:   ti_adx, ti_plus_di, ti_minus_di, ti_adx_trend_strength
        Stochastic:   ti_stoch_k, ti_stoch_d, ti_stoch_signal
        Momentum:     ti_mom_10/20, ti_roc_10/20, ti_cci_20
        Volume:       ti_obv, ti_obv_zscore, ti_cmf_20, ti_mfi_14, ti_vwap_dev
        Ichimoku:     ti_ich_conv, ti_ich_base, ti_ich_span_a, ti_ich_span_b, ti_ich_signal
        Keltner:      ti_kc_upper, ti_kc_lower, ti_kc_pct
        Donchian:     ti_dc_upper/lower/mid_20/55
        Regime:       ti_trend_regime, ti_vol_regime
    """

    GROUP = "technical"
    SUBGROUP = "indicators"
    MIN_PERIODS = 200  # Need 200 bars for SMA-200 in regime detection

    def __init__(
        self,
        rsi_periods: List[int] = None,
        macd_params: Tuple[int, int, int] = (12, 26, 9),
        bb_period: int = 20,
        bb_std: float = 2.0,
        atr_period: int = 14,
        adx_period: int = 14,
        stoch_k: int = 14,
        stoch_d: int = 3,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.rsi_periods = rsi_periods or [7, 14, 21]
        self.macd_fast, self.macd_slow, self.macd_signal = macd_params
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.atr_period = atr_period
        self.adx_period = adx_period
        self.stoch_k = stoch_k
        self.stoch_d = stoch_d
        self._register_all()

    # ── Registration ─────────────────────────────────────────────────────────

    def _register_all(self):
        specs = [
            ("ti_rsi_14",         "momentum",    "RSI 14-period",                         14),
            ("ti_macd",           "momentum",    "MACD line (12,26,9)",                   26),
            ("ti_macd_hist",      "momentum",    "MACD histogram",                        26),
            ("ti_macd_cross_bull","momentum",    "MACD bullish crossover signal",         26),
            ("ti_bb_pct",         "volatility",  "Bollinger %B position",                 20),
            ("ti_bb_width",       "volatility",  "Bollinger Band width (normalized)",     20),
            ("ti_bb_squeeze",     "volatility",  "BB squeeze (below 25th pctl width)",    20),
            ("ti_atr_14",         "volatility",  "Average True Range 14",                 14),
            ("ti_natr",           "volatility",  "Normalized ATR (ATR/close %)",          14),
            ("ti_adx",            "trend",       "ADX trend strength",                    28),
            ("ti_plus_di",        "trend",       "+DI directional indicator",             28),
            ("ti_minus_di",       "trend",       "-DI directional indicator",             28),
            ("ti_stoch_k",        "momentum",    "Stochastic %K",                         14),
            ("ti_stoch_d",        "momentum",    "Stochastic %D (3-day MA of %K)",        17),
            ("ti_obv",            "volume",      "On-Balance Volume",                      1),
            ("ti_obv_zscore",     "volume",      "OBV rolling z-score (20d)",             20),
            ("ti_cmf_20",         "volume",      "Chaikin Money Flow 20",                 20),
            ("ti_mfi_14",         "volume",      "Money Flow Index 14",                   14),
            ("ti_cci_20",         "momentum",    "Commodity Channel Index 20",            20),
            ("ti_vwap_dev",       "price",       "Deviation from 20d VWAP",               20),
            ("ti_ich_signal",     "trend",       "Ichimoku cloud signal (+1/0/-1)",       52),
            ("ti_trend_regime",   "regime",      "Trend regime: up/down/sideways",       200),
            ("ti_vol_regime",     "regime",      "Volatility regime: low/mid/high",       63),
        ]
        for name, subgroup, desc, lookback in specs:
            self.register(FeatureMeta(
                name=name, group=self.GROUP, subgroup=subgroup,
                description=desc, lookback_days=lookback,
            ))

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(df)
        df = self._validate_columns(df)

        df = self._rsi(df)
        df = self._macd(df)
        df = self._bollinger_bands(df)
        df = self._atr(df)
        df = self._adx(df)
        df = self._stochastic(df)
        df = self._momentum_oscillators(df)
        df = self._volume_indicators(df)
        df = self._ichimoku(df)
        df = self._keltner_channel(df)
        df = self._donchian_channel(df)
        df = self._regime_detection(df)

        return df

    def _validate_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        required = ["close", "high", "low"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"TechnicalIndicators requires columns: {missing}")
        if "volume" not in df.columns:
            df["volume"] = np.nan
            logger.warning("No 'volume' column — volume indicators will be NaN")
        return df

    # ── RSI ────────────────────────────────────────────────────────────────────

    def _rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        for period in self.rsi_periods:
            delta = df["close"].diff()
            gain = delta.clip(lower=0)
            loss = (-delta).clip(lower=0)
            avg_gain = self._rma(gain, period)
            avg_loss = self._rma(loss, period)
            rs = avg_gain / (avg_loss + 1e-10)
            df[f"ti_rsi_{period}"] = 100 - (100 / (1 + rs))

        # RSI divergence signal: price up but RSI down
        if "ti_rsi_14" in df.columns:
            price_up = df["close"].diff(5) > 0
            rsi_down = df["ti_rsi_14"].diff(5) < 0
            df["ti_rsi_bearish_div"] = (price_up & rsi_down).astype(np.int8)
            df["ti_rsi_oversold"]    = (df["ti_rsi_14"] < 30).astype(np.int8)
            df["ti_rsi_overbought"]  = (df["ti_rsi_14"] > 70).astype(np.int8)
        return df

    # ── MACD ──────────────────────────────────────────────────────────────────

    def _macd(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = self._ema(df["close"], self.macd_fast)
        slow = self._ema(df["close"], self.macd_slow)
        macd_line  = fast - slow
        signal     = self._ema(macd_line, self.macd_signal)
        histogram  = macd_line - signal

        df["ti_macd"]        = macd_line
        df["ti_macd_signal"] = signal
        df["ti_macd_hist"]   = histogram

        # Crossover signals
        df["ti_macd_cross_bull"] = (
            (macd_line > signal) & (macd_line.shift(1) <= signal.shift(1))
        ).astype(np.int8)
        df["ti_macd_cross_bear"] = (
            (macd_line < signal) & (macd_line.shift(1) >= signal.shift(1))
        ).astype(np.int8)

        # Histogram momentum (accelerating/decelerating)
        df["ti_macd_hist_chg"] = histogram.diff()
        df["ti_macd_above_zero"] = (macd_line > 0).astype(np.int8)
        return df

    # ── Bollinger Bands ───────────────────────────────────────────────────────

    def _bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        mid   = df["close"].rolling(self.bb_period).mean()
        sigma = df["close"].rolling(self.bb_period).std()
        upper = mid + self.bb_std * sigma
        lower = mid - self.bb_std * sigma

        df["ti_bb_upper"] = upper
        df["ti_bb_mid"]   = mid
        df["ti_bb_lower"] = lower

        # %B: position within band (0 = lower, 1 = upper, can exceed 0-1)
        df["ti_bb_pct"] = (df["close"] - lower) / (upper - lower + 1e-10)

        # Bandwidth: normalized width
        df["ti_bb_width"] = (upper - lower) / (mid + 1e-10)

        # Squeeze: bandwidth is in bottom 25th pct of its 125-day range
        bb_width_min = df["ti_bb_width"].rolling(125).quantile(0.25)
        df["ti_bb_squeeze"] = (df["ti_bb_width"] <= bb_width_min).astype(np.int8)

        # Price vs bands
        df["ti_bb_above_upper"] = (df["close"] > upper).astype(np.int8)
        df["ti_bb_below_lower"] = (df["close"] < lower).astype(np.int8)
        return df

    # ── ATR ───────────────────────────────────────────────────────────────────

    def _atr(self, df: pd.DataFrame) -> pd.DataFrame:
        tr = self._true_range(df)
        atr = self._rma(tr, self.atr_period)
        df[f"ti_atr_{self.atr_period}"] = atr
        df["ti_natr"] = atr / df["close"] * 100   # Normalized ATR (%)
        df["ti_atr_ratio"] = atr / atr.rolling(63).mean()  # ATR vs 3-month average
        return df

    # ── ADX ───────────────────────────────────────────────────────────────────

    def _adx(self, df: pd.DataFrame) -> pd.DataFrame:
        """Wilder's ADX with +DI and -DI."""
        high, low, close = df["high"], df["low"], df["close"]

        # Directional movement
        up_move   = high.diff()
        down_move = (-low.diff())
        plus_dm   = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm  = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        plus_dm_s  = pd.Series(plus_dm,  index=df.index)
        minus_dm_s = pd.Series(minus_dm, index=df.index)
        tr_s       = self._true_range(df)

        atr_s      = self._rma(tr_s,       self.adx_period)
        plus_di_s  = self._rma(plus_dm_s,  self.adx_period) / (atr_s + 1e-10) * 100
        minus_di_s = self._rma(minus_dm_s, self.adx_period) / (atr_s + 1e-10) * 100
        dx         = (plus_di_s - minus_di_s).abs() / (plus_di_s + minus_di_s + 1e-10) * 100
        adx        = self._rma(dx, self.adx_period)

        df["ti_plus_di"]  = plus_di_s
        df["ti_minus_di"] = minus_di_s
        df["ti_adx"]      = adx

        # Trend strength classification
        df["ti_adx_trend_strength"] = pd.cut(
            adx,
            bins=[0, 20, 40, 60, 100],
            labels=["weak", "moderate", "strong", "very_strong"],
        )
        # Bullish/bearish directional bias
        df["ti_di_bull"] = (plus_di_s > minus_di_s).astype(np.int8)
        return df

    # ── Stochastic ────────────────────────────────────────────────────────────

    def _stochastic(self, df: pd.DataFrame) -> pd.DataFrame:
        low_n  = df["low"].rolling(self.stoch_k).min()
        high_n = df["high"].rolling(self.stoch_k).max()
        k = (df["close"] - low_n) / (high_n - low_n + 1e-10) * 100
        d = k.rolling(self.stoch_d).mean()

        df["ti_stoch_k"] = k
        df["ti_stoch_d"] = d
        # Crossover: K crosses above D in oversold zone
        df["ti_stoch_signal"] = np.where(
            (k > d) & (k.shift(1) <= d.shift(1)) & (k < 30), 1,
            np.where((k < d) & (k.shift(1) >= d.shift(1)) & (k > 70), -1, 0)
        )
        df["ti_stoch_oversold"]   = (k < 20).astype(np.int8)
        df["ti_stoch_overbought"] = (k > 80).astype(np.int8)
        return df

    # ── Momentum Oscillators ──────────────────────────────────────────────────

    def _momentum_oscillators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]

        # Rate of Change
        for period in [5, 10, 20]:
            df[f"ti_roc_{period}"] = close.pct_change(period) * 100

        # Momentum (price difference)
        for period in [10, 20]:
            df[f"ti_mom_{period}"] = close.diff(period)

        # CCI — (Price - SMA) / (0.015 × Mean Deviation)
        tp = (df["high"] + df["low"] + close) / 3
        sma_tp = tp.rolling(20).mean()
        mean_dev = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        df["ti_cci_20"] = (tp - sma_tp) / (0.015 * mean_dev + 1e-10)

        # Williams %R
        high_14 = df["high"].rolling(14).max()
        low_14  = df["low"].rolling(14).min()
        df["ti_willr_14"] = (high_14 - close) / (high_14 - low_14 + 1e-10) * -100

        # Ultimate Oscillator
        bp   = close - pd.concat([df["low"], close.shift(1)], axis=1).min(axis=1)
        tr   = self._true_range(df)
        avg7  = bp.rolling(7).sum()  / (tr.rolling(7).sum()  + 1e-10)
        avg14 = bp.rolling(14).sum() / (tr.rolling(14).sum() + 1e-10)
        avg28 = bp.rolling(28).sum() / (tr.rolling(28).sum() + 1e-10)
        df["ti_uo"] = (4 * avg7 + 2 * avg14 + avg28) / 7 * 100

        return df

    # ── Volume Indicators ─────────────────────────────────────────────────────

    def _volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        vol   = df["volume"].fillna(0)

        # OBV
        direction = np.sign(close.diff()).fillna(0)
        df["ti_obv"] = (direction * vol).cumsum()
        df["ti_obv_zscore"] = self._zscore(df["ti_obv"], 20)

        # Chaikin Money Flow: (sum of MF Volume) / (sum of Volume)
        tp   = (df["high"] + df["low"] + close) / 3
        clv  = ((close - df["low"]) - (df["high"] - close)) / (df["high"] - df["low"] + 1e-10)
        mf_vol = clv * vol
        df["ti_cmf_20"] = mf_vol.rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)

        # Money Flow Index (volume-weighted RSI)
        tp_diff  = tp.diff()
        pos_flow = (tp * vol).where(tp_diff > 0, 0)
        neg_flow = (tp * vol).where(tp_diff <= 0, 0)
        mfr = pos_flow.rolling(14).sum() / (neg_flow.rolling(14).sum() + 1e-10)
        df["ti_mfi_14"] = 100 - 100 / (1 + mfr)

        # Volume-weighted average price deviation
        vwap_20 = (close * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)
        df["ti_vwap_20"]  = vwap_20
        df["ti_vwap_dev"] = (close / vwap_20 - 1) * 100

        # Relative volume (today vs 20-day avg)
        df["ti_rvol"] = vol / (vol.rolling(20).mean() + 1e-10)

        # Volume trend
        df["ti_vol_trend"] = vol.rolling(5).mean() / (vol.rolling(20).mean() + 1e-10)

        return df

    # ── Ichimoku Cloud ────────────────────────────────────────────────────────

    def _ichimoku(self, df: pd.DataFrame) -> pd.DataFrame:
        # Tenkan-sen (Conversion): (9H + 9L) / 2
        tenkan = (df["high"].rolling(9).max() + df["low"].rolling(9).min()) / 2
        # Kijun-sen (Base): (26H + 26L) / 2
        kijun  = (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2
        # Senkou Span A: (Tenkan + Kijun) / 2, shifted forward 26
        span_a = ((tenkan + kijun) / 2).shift(26)
        # Senkou Span B: (52H + 52L) / 2, shifted forward 26
        span_b = ((df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2).shift(26)
        # Chikou Span: close shifted back 26
        chikou = df["close"].shift(-26)

        df["ti_ich_conv"]   = tenkan
        df["ti_ich_base"]   = kijun
        df["ti_ich_span_a"] = span_a
        df["ti_ich_span_b"] = span_b

        # Cloud signal: +1 = above cloud, -1 = below, 0 = inside
        close = df["close"]
        cloud_top    = pd.concat([span_a, span_b], axis=1).max(axis=1)
        cloud_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)
        df["ti_ich_signal"] = np.where(
            close > cloud_top, 1, np.where(close < cloud_bottom, -1, 0)
        )
        df["ti_ich_tk_cross"] = (
            (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
        ).astype(np.int8)
        return df

    # ── Keltner Channel ───────────────────────────────────────────────────────

    def _keltner_channel(self, df: pd.DataFrame) -> pd.DataFrame:
        mid   = self._ema(df["close"], 20)
        atr   = df.get("ti_atr_14", self._rma(self._true_range(df), 14))
        upper = mid + 2 * atr
        lower = mid - 2 * atr
        df["ti_kc_upper"] = upper
        df["ti_kc_mid"]   = mid
        df["ti_kc_lower"] = lower
        df["ti_kc_pct"]   = (df["close"] - lower) / (upper - lower + 1e-10)
        return df

    # ── Donchian Channel ──────────────────────────────────────────────────────

    def _donchian_channel(self, df: pd.DataFrame) -> pd.DataFrame:
        for window in [20, 55]:
            upper = df["high"].rolling(window).max()
            lower = df["low"].rolling(window).min()
            df[f"ti_dc_upper_{window}"] = upper
            df[f"ti_dc_lower_{window}"] = lower
            df[f"ti_dc_mid_{window}"]   = (upper + lower) / 2
            df[f"ti_dc_pct_{window}"]   = (df["close"] - lower) / (upper - lower + 1e-10)
            # Breakout signals
            df[f"ti_dc_breakout_up_{window}"]   = (df["close"] >= upper.shift(1)).astype(np.int8)
            df[f"ti_dc_breakout_down_{window}"] = (df["close"] <= lower.shift(1)).astype(np.int8)
        return df

    # ── Regime Detection ──────────────────────────────────────────────────────

    def _regime_detection(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]

        # Trend regime: price vs SMA 50 and 200
        sma50  = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()
        df["ti_trend_regime"] = np.select(
            [
                (close > sma50) & (sma50 > sma200),   # Bull trend
                (close < sma50) & (sma50 < sma200),   # Bear trend
            ],
            ["bull", "bear"],
            default="sideways",
        )

        # Volatility regime: realized vol vs historical distribution
        log_ret  = np.log(close / close.shift(1))
        rvol_20  = log_ret.rolling(20).std() * np.sqrt(252)
        vol_pct  = rvol_20.rank(pct=True)
        df["ti_vol_regime"] = pd.cut(
            vol_pct,
            bins=[0, 0.33, 0.67, 1.0],
            labels=["low_vol", "mid_vol", "high_vol"],
        )

        # Market breadth proxy: distance from 52-week high
        high_52w = close.rolling(252).max()
        df["ti_pct_from_52w_high"] = (close / high_52w - 1) * 100
        df["ti_pct_from_52w_low"]  = (close / close.rolling(252).min() - 1) * 100

        return df
EOF_QUANT_AGENT_FILE

# ── feature_engineering/factors/__init__.py ─────────────────────
cat > feature_engineering/factors/__init__.py << 'HEREDOC'
HEREDOC

# ── feature_engineering/factors/factor_calculator.py ────────────
cat > feature_engineering/factors/factor_calculator.py << 'EOF_QUANT_AGENT_FILE'
"""
Quant Factor Calculator
Implements the classic 4-factor zoo:
  1. Momentum   — 12-1 month, intermediate, short-term reversal
  2. Value      — PBR, PER, EV/EBITDA, Earnings Yield, Div Yield
  3. Quality    — ROE, ROA, Gross Profitability, Debt/Equity, Accruals
  4. Low-Vol    — Realized volatility, Beta, Idiosyncratic vol, Max drawdown

Each factor is computed as both a raw signal and a rank signal.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class FactorCalculator(FeatureBase):
    """
    Compute canonical quant factors from price + fundamental data.

    Price factors are computed from OHLCV (always available).
    Fundamental factors require a 'fundamentals' dict passed at init
    or merged into the DataFrame (columns like f_pe_trailing, f_pb_ratio, etc.).

    Output prefixes:
        fac_mom_*   : Momentum factors
        fac_val_*   : Value factors
        fac_qual_*  : Quality factors
        fac_lvol_*  : Low-volatility factors
        fac_size_*  : Size factors
        fac_*_rank  : Cross-sectional rank (0-100) versions
    """

    GROUP = "factor"
    SUBGROUP = "multi_factor"
    MIN_PERIODS = 252

    def __init__(
        self,
        fundamentals_df: Optional[pd.DataFrame] = None,
        benchmark_returns: Optional[pd.Series] = None,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.fundamentals = fundamentals_df
        self.benchmark_returns = benchmark_returns
        self._register_all()

    def _register_all(self):
        specs = [
            # Momentum
            ("fac_mom_12_1",       "momentum",    "12-1 month price momentum",             252),
            ("fac_mom_6_1",        "momentum",    "6-1 month price momentum",              126),
            ("fac_mom_1m",         "momentum",    "1-month short-term momentum",            21),
            ("fac_mom_reversal",   "momentum",    "1-week short-term reversal",              5),
            ("fac_mom_52w_high",   "momentum",    "Distance from 52-week high",            252),
            ("fac_mom_ts_12_1",    "momentum",    "Time-series (self) 12-1 momentum",      252),
            # Value
            ("fac_val_ep",         "value",       "Earnings yield (1/P/E)",                  1),
            ("fac_val_bp",         "value",       "Book-to-price (1/P/B)",                   1),
            ("fac_val_evebitda",   "value",       "EV/EBITDA inverse",                       1),
            ("fac_val_dy",         "value",       "Dividend yield",                          1),
            # Quality
            ("fac_qual_roe",       "quality",     "Return on equity",                        1),
            ("fac_qual_roa",       "quality",     "Return on assets",                        1),
            ("fac_qual_gp",        "quality",     "Gross profitability (Novy-Marx)",          1),
            ("fac_qual_dte",       "quality",     "Debt/Equity (low = better quality)",      1),
            ("fac_qual_current",   "quality",     "Current ratio (liquidity)",               1),
            ("fac_qual_accruals",  "quality",     "Accruals ratio (low = better quality)",   1),
            # Low-Vol
            ("fac_lvol_rvol_252",  "low_vol",     "252-day realized volatility",           252),
            ("fac_lvol_rvol_63",   "low_vol",     "63-day realized volatility",             63),
            ("fac_lvol_beta",      "low_vol",     "52-week beta vs SPY",                   252),
            ("fac_lvol_idio_vol",  "low_vol",     "Idiosyncratic volatility (CAPM resid)", 252),
            ("fac_lvol_max_dd_1y", "low_vol",     "Maximum drawdown 1-year",               252),
            ("fac_lvol_semi_std",  "low_vol",     "Semi-standard deviation (downside)",     63),
            # Size
            ("fac_size_log_mkt",   "size",        "Log market cap (proxy: price * vol)",     1),
        ]
        for name, subgroup, desc, lookback in specs:
            self.register(FeatureMeta(
                name=name, group=self.GROUP, subgroup=subgroup,
                description=desc, lookback_days=lookback,
            ))

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(df)
        df = self._momentum_factors(df)
        df = self._value_factors(df)
        df = self._quality_factors(df)
        df = self._lowvol_factors(df)
        df = self._size_factors(df)
        df = self._composite_scores(df)
        return df

    # ── 1. Momentum Factors ───────────────────────────────────────────────────

    def _momentum_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        log_ret = np.log(close / close.shift(1))

        # ── 12-1 month (Jegadeesh-Titman) ────────────────────────────────────
        # Skip last 21 days (1 month), look back 252 days (12 months)
        ret_12m = close.shift(21) / close.shift(252) - 1
        df["fac_mom_12_1"] = ret_12m

        # ── 6-1 month ─────────────────────────────────────────────────────────
        df["fac_mom_6_1"] = close.shift(21) / close.shift(126) - 1

        # ── 1-month ───────────────────────────────────────────────────────────
        df["fac_mom_1m"] = close / close.shift(21) - 1

        # ── Short-term reversal (1-week) ──────────────────────────────────────
        df["fac_mom_reversal"] = -(close / close.shift(5) - 1)  # Negated = reversal

        # ── 52-week high momentum (George & Hwang 2004) ───────────────────────
        high_52w = close.rolling(252).max()
        df["fac_mom_52w_high"] = close / (high_52w + 1e-10)

        # ── Time-series momentum (sign of cumulative return) ──────────────────
        # Moskowitz, Ooi, Pedersen (2012)
        cum_ret_12_1 = close.shift(21) / close.shift(252) - 1
        df["fac_mom_ts_12_1"] = np.sign(cum_ret_12_1) * cum_ret_12_1.abs()

        # ── Residual momentum (risk-adjusted) ────────────────────────────────
        # 12-1 return adjusted for volatility
        rvol_12m = log_ret.rolling(252).std() * np.sqrt(252)
        df["fac_mom_sharpe_12_1"] = ret_12m / (rvol_12m + 1e-10)

        # ── Momentum consistency: fraction of positive months ─────────────────
        monthly_ret = close.resample("ME").last().pct_change() if hasattr(close.index, 'freq') else None
        if monthly_ret is not None:
            pass  # Only applicable after resampling

        # ── Momentum trend: is momentum accelerating? ─────────────────────────
        df["fac_mom_accel"] = df["fac_mom_1m"] - df["fac_mom_6_1"]

        return df

    # ── 2. Value Factors ──────────────────────────────────────────────────────

    def _value_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Value factors from fundamentals.
        Looks for columns prefixed 'f_' (from merged fundamentals) or
        reads from self.fundamentals DataFrame.
        """
        # Helper: get fundamental column if available
        def _get(col: str) -> Optional[pd.Series]:
            key = f"f_{col}"
            if key in df.columns:
                return df[key].ffill()
            return None

        # ── Earnings Yield (E/P) ───────────────────────────────────────────────
        pe = _get("pe_trailing")
        if pe is not None:
            df["fac_val_ep"] = 1.0 / pe.where(pe > 0)
        else:
            df["fac_val_ep"] = np.nan

        # ── Book-to-Price (B/P) ────────────────────────────────────────────────
        pb = _get("pb_ratio")
        if pb is not None:
            df["fac_val_bp"] = 1.0 / pb.where(pb > 0)
        else:
            df["fac_val_bp"] = np.nan

        # ── EV/EBITDA inverse ─────────────────────────────────────────────────
        ev_ebitda = _get("ev_ebitda")
        if ev_ebitda is not None:
            df["fac_val_evebitda"] = 1.0 / ev_ebitda.where(ev_ebitda > 0)
        else:
            df["fac_val_evebitda"] = np.nan

        # ── Dividend Yield ────────────────────────────────────────────────────
        dy = _get("dividend_yield")
        df["fac_val_dy"] = dy if dy is not None else np.nan

        # ── Sales-to-Price ────────────────────────────────────────────────────
        ps = _get("ps_ratio")
        if ps is not None:
            df["fac_val_sp"] = 1.0 / ps.where(ps > 0)
        else:
            df["fac_val_sp"] = np.nan

        # ── Composite value score (equal-weight of available signals) ─────────
        val_cols = [c for c in ["fac_val_ep", "fac_val_bp", "fac_val_evebitda"] if c in df.columns]
        if val_cols:
            df["fac_val_composite"] = df[val_cols].rank(pct=True).mean(axis=1)

        return df

    # ── 3. Quality Factors ────────────────────────────────────────────────────

    def _quality_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        def _get(col): return df[f"f_{col}"].ffill() if f"f_{col}" in df.columns else None

        # ── ROE ───────────────────────────────────────────────────────────────
        roe = _get("roe")
        df["fac_qual_roe"] = roe if roe is not None else np.nan

        # ── ROA ───────────────────────────────────────────────────────────────
        roa = _get("roa")
        df["fac_qual_roa"] = roa if roa is not None else np.nan

        # ── Gross Profitability (Novy-Marx 2013): Gross Profit / Assets ────────
        gm = _get("gross_margin")
        df["fac_qual_gp"] = gm if gm is not None else np.nan

        # ── Debt/Equity (low = higher quality) ────────────────────────────────
        dte = _get("debt_to_equity")
        if dte is not None:
            df["fac_qual_dte"] = -dte  # Negate: lower debt = better
        else:
            df["fac_qual_dte"] = np.nan

        # ── Current Ratio ─────────────────────────────────────────────────────
        cr = _get("current_ratio")
        df["fac_qual_current"] = cr if cr is not None else np.nan

        # ── Accruals (Sloan 1996) ─────────────────────────────────────────────
        # Proxy: Net margin - operating cash flow margin (if available)
        nm = _get("net_margin")
        df["fac_qual_accruals"] = -nm if nm is not None else np.nan  # Low accruals = better

        # ── Investment / Asset Growth (CMA factor) ─────────────────────────────
        # Proxy: total asset growth rate from balance sheet
        # (Negative = low investment = better quality in Fama-French 5F)
        df["fac_qual_low_investment"] = np.nan  # Requires multi-period balance sheets

        # ── Earnings Quality: low earnings variability ─────────────────────────
        if nm is not None:
            df["fac_qual_earnings_stability"] = -nm.rolling(4).std()  # More stable = better

        # ── Quality Composite ─────────────────────────────────────────────────
        qual_cols = [c for c in ["fac_qual_roe", "fac_qual_roa", "fac_qual_gp",
                                  "fac_qual_dte", "fac_qual_current"] if c in df.columns]
        if qual_cols:
            df["fac_qual_composite"] = df[qual_cols].rank(pct=True).mean(axis=1)

        return df

    # ── 4. Low-Volatility Factors ─────────────────────────────────────────────

    def _lowvol_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        log_ret = np.log(close / close.shift(1))

        # ── Realized Volatility ───────────────────────────────────────────────
        rvol_252 = log_ret.rolling(252).std() * np.sqrt(252)
        rvol_63  = log_ret.rolling(63).std()  * np.sqrt(252)
        df["fac_lvol_rvol_252"] = rvol_252
        df["fac_lvol_rvol_63"]  = rvol_63

        # ── Beta vs benchmark (market) ─────────────────────────────────────────
        if self.benchmark_returns is not None:
            bench = self.benchmark_returns.reindex(df.index)
            cov   = log_ret.rolling(252).cov(bench)
            bvar  = bench.rolling(252).var()
            df["fac_lvol_beta"] = cov / (bvar + 1e-10)

            # Idiosyncratic volatility (CAPM residual)
            beta = df["fac_lvol_beta"].fillna(1.0)
            resid = log_ret - beta * bench.fillna(0)
            df["fac_lvol_idio_vol"] = resid.rolling(63).std() * np.sqrt(252)
        else:
            df["fac_lvol_beta"]     = np.nan
            df["fac_lvol_idio_vol"] = np.nan

        # ── Maximum Drawdown (1-year) ──────────────────────────────────────────
        def _max_dd(prices: pd.Series, window: int = 252) -> pd.Series:
            rolling_max = prices.rolling(window).max()
            drawdown    = prices / rolling_max - 1
            return drawdown.rolling(window).min()

        df["fac_lvol_max_dd_1y"] = _max_dd(close, 252)

        # ── Semi-standard deviation (downside risk, Sortino) ───────────────────
        neg_ret = log_ret.where(log_ret < 0, 0)
        df["fac_lvol_semi_std"] = neg_ret.rolling(63).std() * np.sqrt(252)

        # ── Value-at-Risk (historical 95th pctile) ────────────────────────────
        df["fac_lvol_var95_63d"] = log_ret.rolling(63).quantile(0.05)

        # ── Skewness / Tail Risk ───────────────────────────────────────────────
        df["fac_lvol_skew_63d"] = log_ret.rolling(63).skew()
        df["fac_lvol_kurt_63d"] = log_ret.rolling(63).kurt()

        # ── Low-Vol Composite (lower vol = better score) ───────────────────────
        lvol_cols = ["fac_lvol_rvol_252", "fac_lvol_rvol_63", "fac_lvol_semi_std"]
        df["fac_lvol_composite"] = -df[lvol_cols].rank(pct=True).mean(axis=1)

        return df

    # ── 5. Size Factor ────────────────────────────────────────────────────────

    def _size_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        # Market cap proxy: close × volume (dollar volume as size proxy)
        # True market cap requires shares outstanding from fundamentals
        if "f_market_cap" in df.columns:
            mkt_cap = df["f_market_cap"].ffill()
            df["fac_size_log_mkt"] = np.log(mkt_cap.where(mkt_cap > 0) + 1)
        else:
            # Proxy: dollar volume (less accurate but always available)
            dv = df["close"] * df.get("volume", pd.Series(np.nan, index=df.index))
            df["fac_size_log_mkt"] = np.log(dv.rolling(20).mean().where(lambda x: x > 0) + 1)

        return df

    # ── 6. Composite Scores ───────────────────────────────────────────────────

    def _composite_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fama-French inspired composite scores.
        Each composite = equal-weight of available sub-signals.
        """
        # ── 4-Factor composite (MOM + VAL + QUAL + LVOL) ──────────────────────
        composite_map = {
            "fac_mom_composite":  ["fac_mom_12_1", "fac_mom_6_1", "fac_mom_52w_high"],
            "fac_val_composite":  ["fac_val_ep", "fac_val_bp", "fac_val_evebitda"],
            "fac_qual_composite": ["fac_qual_roe", "fac_qual_roa", "fac_qual_gp"],
            "fac_lvol_composite": ["fac_lvol_rvol_252", "fac_lvol_rvol_63"],
        }
        for comp_col, sub_cols in composite_map.items():
            available = [c for c in sub_cols if c in df.columns and df[c].notna().any()]
            if available:
                df[comp_col] = df[available].rank(pct=True).mean(axis=1)

        # ── Quality-Momentum (QMom: high quality + high momentum) ─────────────
        if "fac_mom_composite" in df.columns and "fac_qual_composite" in df.columns:
            df["fac_quality_momentum"] = (
                df["fac_mom_composite"].rank(pct=True) +
                df["fac_qual_composite"].rank(pct=True)
            ) / 2

        return df
EOF_QUANT_AGENT_FILE

# ── feature_engineering/normalization/__init__.py ───────────────
cat > feature_engineering/normalization/__init__.py << 'HEREDOC'
HEREDOC

# ── feature_engineering/normalization/cross_sectional.py ────────
cat > feature_engineering/normalization/cross_sectional.py << 'EOF_QUANT_AGENT_FILE'
"""
Cross-Sectional Normalizer
Operates across the ticker dimension at each point in time.

Methods:
  - Z-score normalization (subtract mean, divide by std)
  - Percentile rank (0–100)
  - Rank normalization (uniform distribution)
  - Winsorization (cap extreme values before normalizing)
  - Industry/sector-neutral normalization
  - MAD (Median Absolute Deviation) robust normalization
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class CrossSectionalNormalizer(FeatureBase):
    """
    Normalizes features across the cross-section (all tickers) at each date.

    Operates on a MultiIndex (date, ticker) DataFrame.
    Adds normalized versions of specified feature columns.

    Output column naming:
        {col}_cs_zscore      : Cross-sectional Z-score
        {col}_cs_rank        : Uniform rank [0, 1]
        {col}_cs_pct         : Percentile rank [0, 100]
        {col}_cs_zscore_wins : Winsorized Z-score (±3σ capped)
    """

    GROUP = "normalization"
    SUBGROUP = "cross_sectional"

    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        methods: List[str] = None,
        winsor_std: float = 3.0,
        min_stocks: int = 5,         # Min tickers per date for CS normalization
        sector_neutral: bool = False,
        sector_col: str = "sector",
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.feature_cols = feature_cols  # None = auto-detect factor columns
        self.methods = methods or ["zscore", "rank", "wins_zscore"]
        self.winsor_std = winsor_std
        self.min_stocks = min_stocks
        self.sector_neutral = sector_neutral
        self.sector_col = sector_col

    # ── Auto-detect feature columns ───────────────────────────────────────────

    def _get_feature_cols(self, df: pd.DataFrame) -> List[str]:
        if self.feature_cols:
            return [c for c in self.feature_cols if c in df.columns]
        # Auto: columns starting with fac_ or ti_ that are numeric
        return [
            c for c in df.columns
            if (c.startswith("fac_") or c.startswith("ti_"))
            and pd.api.types.is_numeric_dtype(df[c])
            and not c.endswith(("_rank", "_zscore", "_pct", "_wins"))
        ]

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Expects MultiIndex (date, ticker) DataFrame.
        Falls back to single-ticker mode gracefully.
        """
        is_multiindex = (
            isinstance(df.index, pd.MultiIndex)
            and "ticker" in df.index.names
        )

        if not is_multiindex:
            logger.debug("CrossSectionalNormalizer: single-ticker mode (no cross-section)")
            return df

        feature_cols = self._get_feature_cols(df)
        if not feature_cols:
            logger.warning("CrossSectionalNormalizer: no feature columns found to normalize")
            return df

        logger.debug(f"CS Normalizing {len(feature_cols)} columns across {df.index.get_level_values('ticker').nunique()} tickers")

        # ── Apply normalization per date ───────────────────────────────────────
        result_parts = []

        for date, group in df.groupby(level="date"):
            n_stocks = len(group)
            if n_stocks < self.min_stocks:
                result_parts.append(group)
                continue

            group = group.copy()

            for col in feature_cols:
                series = group[col]
                if series.isna().all():
                    continue

                if "zscore" in self.methods:
                    group[f"{col}_cs_zscore"] = self._cs_zscore(series)

                if "rank" in self.methods:
                    group[f"{col}_cs_rank"] = self._cs_rank(series)

                if "pct" in self.methods:
                    group[f"{col}_cs_pct"] = self._cs_percentile(series)

                if "wins_zscore" in self.methods:
                    group[f"{col}_cs_wins_zscore"] = self._cs_wins_zscore(series, self.winsor_std)

                if self.sector_neutral and self.sector_col in group.columns:
                    group[f"{col}_cs_sector_zscore"] = self._sector_neutral_zscore(
                        group, col, self.sector_col
                    )

            result_parts.append(group)

        return pd.concat(result_parts).sort_index()

    # ── Normalization Methods ─────────────────────────────────────────────────

    @staticmethod
    def _cs_zscore(series: pd.Series) -> pd.Series:
        """Standard cross-sectional Z-score."""
        valid = series.dropna()
        if len(valid) < 2:
            return pd.Series(np.nan, index=series.index)
        mu, sigma = valid.mean(), valid.std()
        if sigma < 1e-10:
            return pd.Series(0.0, index=series.index)
        return (series - mu) / sigma

    @staticmethod
    def _cs_rank(series: pd.Series) -> pd.Series:
        """Uniform rank normalization to [0, 1]."""
        return series.rank(pct=True, na_option="keep")

    @staticmethod
    def _cs_percentile(series: pd.Series) -> pd.Series:
        """Percentile rank to [0, 100]."""
        return series.rank(pct=True, na_option="keep") * 100

    @staticmethod
    def _cs_wins_zscore(series: pd.Series, n_std: float = 3.0) -> pd.Series:
        """Winsorized Z-score: cap at ±n_std before normalizing."""
        valid = series.dropna()
        if len(valid) < 2:
            return pd.Series(np.nan, index=series.index)
        mu, sigma = valid.mean(), valid.std()
        if sigma < 1e-10:
            return pd.Series(0.0, index=series.index)
        # Winsorize
        wins = series.clip(lower=mu - n_std * sigma, upper=mu + n_std * sigma)
        # Re-compute stats on winsorized
        mu2, sigma2 = wins.dropna().mean(), wins.dropna().std()
        return (wins - mu2) / (sigma2 + 1e-10)

    @staticmethod
    def _sector_neutral_zscore(group: pd.DataFrame, col: str, sector_col: str) -> pd.Series:
        """Z-score computed within sector, then globally re-scaled."""
        result = pd.Series(np.nan, index=group.index)
        for sector, sec_group in group.groupby(sector_col):
            vals = sec_group[col]
            if vals.dropna().shape[0] < 2:
                continue
            mu, sigma = vals.mean(), vals.std()
            if sigma < 1e-10:
                result.loc[sec_group.index] = 0.0
            else:
                result.loc[sec_group.index] = (vals - mu) / sigma
        return result

    # ── MAD Normalization ─────────────────────────────────────────────────────

    @staticmethod
    def mad_normalize(series: pd.Series) -> pd.Series:
        """
        Robust normalization using Median Absolute Deviation.
        Resistant to outliers. Used by many hedge funds.
        """
        median = series.median()
        mad = (series - median).abs().median()
        if mad < 1e-10:
            return series - median
        return (series - median) / (1.4826 * mad)  # 1.4826 = 1/Φ^(-1)(3/4)

    # ── Time-Series Z-score ───────────────────────────────────────────────────

    @staticmethod
    def rolling_zscore(
        df: pd.DataFrame,
        cols: List[str],
        window: int = 252,
    ) -> pd.DataFrame:
        """
        Add rolling time-series Z-score for a single ticker.
        Complement to cross-sectional normalization.
        """
        for col in cols:
            if col not in df.columns:
                continue
            s = df[col]
            mu = s.rolling(window).mean()
            sigma = s.rolling(window).std()
            df[f"{col}_ts_zscore"] = (s - mu) / (sigma + 1e-10)
        return df

    # ── Batch Normalize ───────────────────────────────────────────────────────

    @classmethod
    def batch_normalize(
        cls,
        df: pd.DataFrame,
        factor_cols: List[str],
        method: str = "wins_zscore",
    ) -> pd.DataFrame:
        """
        One-shot normalization of a panel DataFrame.
        Returns same DataFrame with normalized columns appended.
        """
        normalizer = cls(feature_cols=factor_cols, methods=[method])
        return normalizer.transform(df)


class TimeSeriesNormalizer:
    """
    Time-series (intra-ticker) normalization utilities.
    Separate from cross-sectional; applies per-ticker over time.
    """

    @staticmethod
    def rolling_zscore(
        series: pd.Series, window: int = 252
    ) -> pd.Series:
        mu = series.rolling(window, min_periods=window // 4).mean()
        sigma = series.rolling(window, min_periods=window // 4).std()
        return (series - mu) / (sigma + 1e-10)

    @staticmethod
    def rolling_percentile(
        series: pd.Series, window: int = 252
    ) -> pd.Series:
        """Rolling percentile rank within own history."""
        def _pct(x):
            return (x[:-1] < x[-1]).sum() / (len(x) - 1) * 100 if len(x) > 1 else 50.0
        return series.rolling(window).apply(_pct, raw=True)

    @staticmethod
    def min_max_scale(
        series: pd.Series, window: int = 252
    ) -> pd.Series:
        """Rolling min-max scaling to [0, 1]."""
        rolling_min = series.rolling(window).min()
        rolling_max = series.rolling(window).max()
        denom = rolling_max - rolling_min
        return (series - rolling_min) / (denom + 1e-10)

    @staticmethod
    def regime_normalize(
        series: pd.Series,
        regime: pd.Series,
    ) -> pd.Series:
        """
        Normalize within market regime.
        E.g., normalize momentum separately in bull/bear regimes.
        """
        result = pd.Series(np.nan, index=series.index)
        for reg_val in regime.dropna().unique():
            mask = regime == reg_val
            sub = series[mask]
            if sub.dropna().shape[0] < 10:
                continue
            mu, sigma = sub.mean(), sub.std()
            result[mask] = (sub - mu) / (sigma + 1e-10)
        return result
EOF_QUANT_AGENT_FILE

# ── feature_engineering/timeseries/__init__.py ──────────────────
cat > feature_engineering/timeseries/__init__.py << 'HEREDOC'
HEREDOC

# ── feature_engineering/timeseries/ts_features.py ───────────────
cat > feature_engineering/timeseries/ts_features.py << 'EOF_QUANT_AGENT_FILE'
"""
Time-Series Feature Engineering
Extracts statistical structure from return/price time series:

  1. Autocorrelation features (Ljung-Box, ACF at lags 1/5/10/21)
  2. Volatility clustering (GARCH-proxy, vol-of-vol, persistence)
  3. Regime features (Hidden Markov proxy, drawdown state, trend strength)
  4. Fractional integration / long memory (Hurst exponent)
  5. Distributional features (skew, kurtosis, tail ratios)
  6. Structural breaks (CUSUM, variance ratio)
  7. Seasonality (day-of-week, month effects)
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger

from feature_engineering.base import FeatureBase, FeatureMeta


class TimeSeriesFeatures(FeatureBase):
    """
    Extract time-series statistical features from return series.

    Output prefix: ts_
        ts_acf_{lag}         : Autocorrelation at lag n
        ts_acf_abs_{lag}     : Autocorrelation of absolute returns (vol clustering)
        ts_lb_stat           : Ljung-Box Q statistic (10 lags)
        ts_vol_cluster       : Volatility clustering index
        ts_vol_persistence   : Vol persistence (EWMA vs realized)
        ts_hurst             : Hurst exponent (long-memory test)
        ts_skew_{window}     : Rolling skewness
        ts_kurt_{window}     : Rolling kurtosis (excess)
        ts_tail_ratio        : 95th / 5th percentile (tail asymmetry)
        ts_calmar            : Calmar ratio (return / max drawdown)
        ts_sortino           : Sortino ratio (return / semi-std)
        ts_omega             : Omega ratio
        ts_pain_index        : Average drawdown pain
        ts_drawdown_pct      : Current drawdown
        ts_drawdown_days     : Days in drawdown
        ts_regime_vol        : Vol regime (low/mid/high)
        ts_regime_trend      : Trend regime (bull/bear/flat)
        ts_dow_{0..4}        : Day-of-week return dummies
        ts_variance_ratio    : Lo-MacKinlay variance ratio
    """

    GROUP = "timeseries"
    SUBGROUP = "statistical"
    MIN_PERIODS = 252

    ACF_LAGS = [1, 2, 3, 5, 10, 21]
    WINDOWS  = [21, 63, 126, 252]

    def __init__(
        self,
        acf_lags: List[int] = None,
        windows: List[int] = None,
        compute_hurst: bool = True,
        compute_seasonality: bool = True,
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)
        self.acf_lags = acf_lags or self.ACF_LAGS
        self.windows  = windows  or self.WINDOWS
        self.compute_hurst       = compute_hurst
        self.compute_seasonality = compute_seasonality
        self._register_all()

    def _register_all(self):
        specs = [
            ("ts_acf_1",           "autocorrelation",  "Return autocorrelation lag 1",              5),
            ("ts_acf_5",           "autocorrelation",  "Return autocorrelation lag 5",             10),
            ("ts_acf_abs_1",       "volatility",       "Absolute return AC lag 1 (vol clustering)", 5),
            ("ts_vol_cluster",     "volatility",       "Volatility clustering index",              21),
            ("ts_vol_persistence", "volatility",       "EWMA vs realized vol ratio",               63),
            ("ts_hurst",           "long_memory",      "Hurst exponent (0.5=random, >0.5=trend)",  100),
            ("ts_skew_63",         "distribution",     "63-day rolling skewness",                  63),
            ("ts_kurt_63",         "distribution",     "63-day rolling excess kurtosis",           63),
            ("ts_tail_ratio",      "distribution",     "Tail ratio (right/left tail)",              63),
            ("ts_drawdown_pct",    "drawdown",         "Current drawdown from rolling peak",         1),
            ("ts_drawdown_days",   "drawdown",         "Consecutive days in drawdown",               1),
            ("ts_pain_index",      "drawdown",         "Pain index (avg drawdown depth)",          252),
            ("ts_calmar",          "risk_adjusted",    "Calmar ratio (252d return / max DD)",      252),
            ("ts_sortino",         "risk_adjusted",    "Sortino ratio (252d)",                     252),
            ("ts_omega",           "risk_adjusted",    "Omega ratio (252d)",                       252),
            ("ts_variance_ratio",  "structure",        "Lo-MacKinlay variance ratio (2 vs 1)",      16),
            ("ts_regime_vol",      "regime",           "Vol regime: low/mid/high",                  63),
            ("ts_regime_trend",    "regime",           "Trend regime: bull/bear/flat",              63),
        ]
        for name, subgroup, desc, lookback in specs:
            self.register(FeatureMeta(
                name=name, group=self.GROUP, subgroup=subgroup,
                description=desc, lookback_days=lookback,
            ))

    # ── Main Compute ──────────────────────────────────────────────────────────

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_sorted(df)

        close   = df["close"]
        ret     = np.log(close / close.shift(1)).fillna(0)
        abs_ret = ret.abs()

        df = self._autocorrelation_features(df, ret, abs_ret)
        df = self._volatility_clustering(df, ret)
        df = self._distributional_features(df, ret)
        df = self._drawdown_features(df, close, ret)
        df = self._risk_adjusted_returns(df, close, ret)
        df = self._variance_ratio(df, ret)
        df = self._regime_features(df, close, ret)

        if self.compute_hurst:
            df = self._hurst_exponent(df, ret)

        if self.compute_seasonality:
            df = self._seasonality_features(df, ret)

        return df

    # ── 1. Autocorrelation ────────────────────────────────────────────────────

    def _autocorrelation_features(
        self, df: pd.DataFrame, ret: pd.Series, abs_ret: pd.Series
    ) -> pd.DataFrame:
        """Rolling autocorrelation at multiple lags."""
        window = 63  # Use 63-day window for rolling AC

        for lag in self.acf_lags:
            # Return AC
            df[f"ts_acf_{lag}"] = ret.rolling(window).apply(
                lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 5 else np.nan,
                raw=False,
            )
            # Absolute return AC (volatility clustering proxy)
            df[f"ts_acf_abs_{lag}"] = abs_ret.rolling(window).apply(
                lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 5 else np.nan,
                raw=False,
            )
            # Squared return AC (GARCH effect)
            df[f"ts_acf_sq_{lag}"] = (ret ** 2).rolling(window).apply(
                lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag + 5 else np.nan,
                raw=False,
            )

        # Ljung-Box Q statistic proxy: sum of squared AC coefficients
        acf_cols = [f"ts_acf_{lag}" for lag in self.acf_lags if f"ts_acf_{lag}" in df.columns]
        if acf_cols:
            n = len(df)
            lb_stat = sum(
                df[col] ** 2 / (n - lag)
                for col, lag in zip(acf_cols, self.acf_lags)
                if col in df.columns
            ) * n * (n + 2)
            df["ts_lb_stat"] = lb_stat

        return df

    # ── 2. Volatility Clustering ──────────────────────────────────────────────

    def _volatility_clustering(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """
        Volatility clustering: large moves tend to follow large moves.
        Measured via:
          - AC of squared/absolute returns
          - GARCH(1,1) variance proxy
          - Vol-of-vol
        """
        abs_ret = ret.abs()

        # Clustering index: mean AC of abs returns at lags 1–5
        abs_acf_cols = [f"ts_acf_abs_{lag}" for lag in [1, 2, 3, 4, 5] if f"ts_acf_abs_{lag}" in df.columns]
        if abs_acf_cols:
            df["ts_vol_cluster"] = df[abs_acf_cols].mean(axis=1)

        # GARCH(1,1) variance proxy using EWMA recursion
        # σ²_t = λ·σ²_{t-1} + (1-λ)·r²_{t-1}
        lambda_ = 0.94  # RiskMetrics standard
        ewma_var = ret.pow(2).ewm(alpha=1 - lambda_, adjust=False).mean()
        realized_var_20 = ret.pow(2).rolling(20).mean()
        df["ts_ewma_vol"] = np.sqrt(ewma_var * 252)

        # Vol persistence: EWMA smoothness vs realized vol
        df["ts_vol_persistence"] = (
            np.sqrt(ewma_var) / (np.sqrt(realized_var_20) + 1e-10)
        )

        # Vol of Vol: rolling std of realized vol
        rvol_20 = ret.rolling(20).std() * np.sqrt(252)
        df["ts_vol_of_vol"] = rvol_20.rolling(63).std()

        # Up-volatility vs Down-volatility ratio
        up_vol   = ret.where(ret > 0, 0).rolling(63).std() * np.sqrt(252)
        down_vol = ret.where(ret < 0, 0).rolling(63).std() * np.sqrt(252)
        df["ts_vol_asymmetry"] = up_vol / (down_vol + 1e-10)

        # Variance ratio of vol: short-term vs long-term
        df["ts_vol_ratio_short_long"] = (
            ret.rolling(10).std() / (ret.rolling(63).std() + 1e-10)
        )

        return df

    # ── 3. Distributional Features ────────────────────────────────────────────

    def _distributional_features(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """Rolling higher-order moments and tail statistics."""
        for window in [21, 63, 126]:
            df[f"ts_skew_{window}"]  = ret.rolling(window).skew()
            df[f"ts_kurt_{window}"]  = ret.rolling(window).kurt()

        # Tail ratio: 95th pctile / abs(5th pctile)
        q95 = ret.rolling(252).quantile(0.95)
        q05 = ret.rolling(252).quantile(0.05).abs()
        df["ts_tail_ratio"] = q95 / (q05 + 1e-10)

        # Gain-pain ratio: sum positive / sum |negative| returns
        gain_63  = ret.where(ret > 0, 0).rolling(63).sum()
        pain_63  = ret.where(ret < 0, 0).rolling(63).sum().abs()
        df["ts_gain_pain_63"] = gain_63 / (pain_63 + 1e-10)

        # Percent positive days (win rate)
        df["ts_win_rate_63"]  = (ret > 0).rolling(63).mean()
        df["ts_win_rate_252"] = (ret > 0).rolling(252).mean()

        # Hit ratio weighted by magnitude
        avg_win  = ret.where(ret > 0, np.nan).rolling(63).mean()
        avg_loss = ret.where(ret < 0, np.nan).rolling(63).mean().abs()
        df["ts_win_loss_ratio"] = avg_win / (avg_loss + 1e-10)

        return df

    # ── 4. Drawdown Features ──────────────────────────────────────────────────

    def _drawdown_features(
        self, df: pd.DataFrame, close: pd.Series, ret: pd.Series
    ) -> pd.DataFrame:
        """Drawdown depth, duration, and pain statistics."""

        # Current drawdown
        rolling_max = close.expanding().max()
        dd = close / rolling_max - 1
        df["ts_drawdown_pct"] = dd

        # Days in drawdown
        in_dd = (dd < 0).astype(int)
        dd_days = in_dd.groupby((in_dd == 0).cumsum()).cumcount()
        df["ts_drawdown_days"] = dd_days

        # Max drawdown over 252 days
        def _max_dd(series):
            rolling_max = series.expanding().max()
            return (series / rolling_max - 1).min()

        df["ts_max_dd_252"] = close.rolling(252).apply(
            lambda x: _max_dd(pd.Series(x)), raw=False
        )

        # Pain index: mean drawdown over 252 days
        df["ts_pain_index"] = dd.rolling(252).mean()

        # Ulcer index: sqrt(mean of squared drawdowns)
        df["ts_ulcer_index"] = np.sqrt((dd ** 2).rolling(252).mean())

        # Recovery factor: total return / max drawdown
        cum_ret_252 = ret.rolling(252).sum()
        df["ts_recovery_factor"] = cum_ret_252 / (df["ts_max_dd_252"].abs() + 1e-10)

        return df

    # ── 5. Risk-Adjusted Returns ──────────────────────────────────────────────

    def _risk_adjusted_returns(
        self, df: pd.DataFrame, close: pd.Series, ret: pd.Series
    ) -> pd.DataFrame:
        """Calmar, Sortino, Omega ratios on rolling windows."""
        ann_ret = ret.rolling(252).sum()
        rvol    = ret.rolling(252).std() * np.sqrt(252)

        # Sharpe (0% risk-free rate for simplicity)
        df["ts_sharpe_252"] = ann_ret / (rvol + 1e-10)

        # Calmar: annualized return / max drawdown
        max_dd = df.get("ts_max_dd_252", close.rolling(252).apply(
            lambda x: (pd.Series(x) / pd.Series(x).expanding().max() - 1).min(), raw=False
        ))
        df["ts_calmar"] = ann_ret / (max_dd.abs() + 1e-10)

        # Sortino: return / downside deviation
        downside_ret = ret.where(ret < 0, 0)
        semi_std = downside_ret.rolling(252).std() * np.sqrt(252)
        df["ts_sortino"] = ann_ret / (semi_std + 1e-10)

        # Omega: sum of gains / sum of losses
        gains  = ret.where(ret > 0, 0).rolling(252).sum()
        losses = ret.where(ret < 0, 0).rolling(252).sum().abs()
        df["ts_omega"] = gains / (losses + 1e-10)

        # Treynor (requires beta — skip if not available)
        if "fac_lvol_beta" in df.columns:
            df["ts_treynor"] = ann_ret / (df["fac_lvol_beta"].abs() + 1e-10)

        return df

    # ── 6. Variance Ratio Test ────────────────────────────────────────────────

    def _variance_ratio(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """
        Lo-MacKinlay (1988) variance ratio test.
        VR(q) = Var(q-period return) / (q * Var(1-period return))
        VR > 1: positive serial correlation (momentum)
        VR < 1: negative serial correlation (mean reversion)
        """
        for q in [2, 4, 8, 16]:
            q_ret  = ret.rolling(q).sum()
            var_1  = ret.rolling(252).var()
            var_q  = q_ret.rolling(252).var()
            df[f"ts_variance_ratio_{q}"] = var_q / (q * var_1 + 1e-10)

        # Primary variance ratio (most commonly used)
        df["ts_variance_ratio"] = df.get("ts_variance_ratio_2", np.nan)

        return df

    # ── 7. Hurst Exponent ─────────────────────────────────────────────────────

    def _hurst_exponent(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """
        Rolling Hurst exponent using R/S analysis.
        H > 0.5: trending / persistent (momentum works)
        H = 0.5: random walk (Brownian motion)
        H < 0.5: mean-reverting (anti-persistent)
        """
        def _hurst_rs(x: np.ndarray) -> float:
            """R/S Hurst exponent for a 1D array."""
            if len(x) < 20:
                return np.nan
            n = len(x)
            lags = [n // 8, n // 4, n // 2, n]
            lags = [l for l in lags if l >= 8]

            rs_vals = []
            for lag in lags:
                sub = x[:lag]
                mean = np.mean(sub)
                deviations = np.cumsum(sub - mean)
                R = np.max(deviations) - np.min(deviations)
                S = np.std(sub, ddof=1)
                if S > 0:
                    rs_vals.append((lag, R / S))

            if len(rs_vals) < 2:
                return np.nan
            try:
                lags_log = np.log([r[0] for r in rs_vals])
                rs_log   = np.log([r[1] for r in rs_vals])
                slope, *_ = np.polyfit(lags_log, rs_log, 1)
                return float(np.clip(slope, 0, 1))
            except Exception:
                return np.nan

        window = 120  # Rolling window for Hurst estimation
        df["ts_hurst"] = ret.rolling(window).apply(_hurst_rs, raw=True)

        # Hurst-based regime: trending vs mean-reverting
        df["ts_hurst_regime"] = np.where(
            df["ts_hurst"] > 0.55, "trending",
            np.where(df["ts_hurst"] < 0.45, "mean_reverting", "random_walk")
        )

        return df

    # ── 8. Regime Detection ───────────────────────────────────────────────────

    def _regime_features(
        self, df: pd.DataFrame, close: pd.Series, ret: pd.Series
    ) -> pd.DataFrame:
        """Hidden Markov-inspired regime proxies."""
        rvol_20 = ret.rolling(20).std() * np.sqrt(252)

        # Vol regime (terciles of 1-year vol distribution)
        vol_rank = rvol_20.rank(pct=True)
        df["ts_regime_vol"] = pd.cut(
            vol_rank,
            bins=[0, 0.33, 0.67, 1.0],
            labels=["low_vol", "mid_vol", "high_vol"],
        )

        # Trend regime: dual moving average
        sma_20  = close.rolling(20).mean()
        sma_63  = close.rolling(63).mean()
        df["ts_regime_trend"] = np.where(
            (close > sma_20) & (sma_20 > sma_63), "bull",
            np.where((close < sma_20) & (sma_20 < sma_63), "bear", "flat")
        )

        # Return dispersion (gap from moving average)
        df["ts_price_gap_20"] = (close / sma_20 - 1)
        df["ts_price_gap_63"] = (close / sma_63 - 1)

        # Momentum regime: 3-month return
        df["ts_momentum_regime"] = np.where(
            ret.rolling(63).sum() > 0.05, "strong_up",
            np.where(ret.rolling(63).sum() < -0.05, "strong_down", "neutral")
        )

        return df

    # ── 9. Seasonality ────────────────────────────────────────────────────────

    def _seasonality_features(self, df: pd.DataFrame, ret: pd.Series) -> pd.DataFrame:
        """Calendar / seasonality features."""
        idx = df.index

        # Day of week
        if hasattr(idx, "dayofweek"):
            df["ts_dow"] = idx.dayofweek  # 0=Mon, 4=Fri
            for dow in range(5):
                df[f"ts_dow_{dow}"] = (idx.dayofweek == dow).astype(np.int8)

        # Month of year
        if hasattr(idx, "month"):
            df["ts_month"] = idx.month
            # January effect, sell-in-May, etc.
            df["ts_month_jan"]  = (idx.month == 1).astype(np.int8)
            df["ts_month_may"]  = (idx.month == 5).astype(np.int8)
            df["ts_month_oct"]  = (idx.month == 10).astype(np.int8)
            df["ts_month_dec"]  = (idx.month == 12).astype(np.int8)

        # Quarter end (window-dressing effect)
        if hasattr(idx, "is_quarter_end"):
            df["ts_quarter_end"]   = idx.is_quarter_end.astype(np.int8)
            df["ts_quarter_start"] = idx.is_quarter_start.astype(np.int8)

        # Turn-of-month effect (last 3 / first 3 days)
        if hasattr(idx, "day") and hasattr(idx, "days_in_month"):
            tom_start = idx.day <= 3
            tom_end   = idx.day >= (idx.days_in_month - 2)
            df["ts_turn_of_month"] = (tom_start | tom_end).astype(np.int8)

        return df
EOF_QUANT_AGENT_FILE

# ── feature_engineering/registry/__init__.py ────────────────────
cat > feature_engineering/registry/__init__.py << 'HEREDOC'
HEREDOC

# ── feature_engineering/registry/feature_registry.py ────────────
cat > feature_engineering/registry/feature_registry.py << 'EOF_QUANT_AGENT_FILE'
"""
Feature Registry
Central catalog for all engineered features.
Provides:
  - Feature metadata (group, subgroup, lookback, description)
  - Feature selection (by group, tag, correlation, importance)
  - Feature storage and versioning integration
  - Data quality audit per feature
  - Export to DuckDB catalog table
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import duckdb
from loguru import logger

from feature_engineering.base import FeatureMeta
from config.settings import DATA_DIR


class FeatureRegistry:
    """
    Central metadata store for all engineered features.

    Tables:
        feature_catalog   : Static metadata (name, group, description, etc.)
        feature_stats     : Dynamic statistics (null%, mean, std per run)
        feature_importance: Importance scores from downstream models
    """

    DB_PATH = DATA_DIR / "feature_registry.duckdb"

    SCHEMA = {
        "feature_catalog": """
            CREATE TABLE IF NOT EXISTS feature_catalog (
                feature_id      VARCHAR PRIMARY KEY,
                name            VARCHAR NOT NULL,
                feature_group   VARCHAR,
                subgroup        VARCHAR,
                description     VARCHAR,
                lookback_days   INTEGER,
                is_normalized   BOOLEAN,
                unit            VARCHAR,
                tags            JSON,
                created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                deprecated      BOOLEAN DEFAULT FALSE
            )
        """,
        "feature_stats": """
            CREATE TABLE IF NOT EXISTS feature_stats (
                run_id          VARCHAR,
                feature_name    VARCHAR,
                computed_at     TIMESTAMP,
                n_tickers       INTEGER,
                n_dates         INTEGER,
                null_pct        DOUBLE,
                mean            DOUBLE,
                std             DOUBLE,
                min_val         DOUBLE,
                max_val         DOUBLE,
                p5              DOUBLE,
                p95             DOUBLE,
                PRIMARY KEY (run_id, feature_name)
            )
        """,
        "feature_importance": """
            CREATE TABLE IF NOT EXISTS feature_importance (
                model_id        VARCHAR,
                feature_name    VARCHAR,
                importance      DOUBLE,
                rank_in_model   INTEGER,
                computed_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (model_id, feature_name)
            )
        """,
        "feature_correlations": """
            CREATE TABLE IF NOT EXISTS feature_correlations (
                run_id          VARCHAR,
                feature_a       VARCHAR,
                feature_b       VARCHAR,
                correlation     DOUBLE,
                computed_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, feature_a, feature_b)
            )
        """,
    }

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or self.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        with duckdb.connect(str(self.db_path)) as con:
            for ddl in self.SCHEMA.values():
                con.execute(ddl)

    def _conn(self):
        return duckdb.connect(str(self.db_path))

    # ── Register Features ─────────────────────────────────────────────────────

    def register_features(self, metas: List[FeatureMeta]):
        """Register feature metadata from a FeatureBase calculator."""
        with self._conn() as con:
            for meta in metas:
                fid = f"{meta.group}_{meta.name}"
                con.execute("""
                    INSERT OR REPLACE INTO feature_catalog VALUES
                    (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, FALSE)
                """, [
                    fid, meta.name, meta.group, meta.subgroup,
                    meta.description, meta.lookback_days,
                    meta.is_normalized, meta.unit,
                    json.dumps(meta.tags), datetime.now(),
                ])
        logger.debug(f"Registered {len(metas)} features")

    def register_from_pipeline(self, pipeline):
        """Auto-register all features from a FeaturePipeline."""
        all_metas = []
        for calc in pipeline.calculators:
            all_metas.extend(calc._feature_registry)
        self.register_features(all_metas)
        logger.info(f"Registered {len(all_metas)} features from pipeline")

    # ── Compute & Store Stats ─────────────────────────────────────────────────

    def compute_stats(
        self,
        df: pd.DataFrame,
        run_id: str = None,
        feature_cols: List[str] = None,
    ) -> pd.DataFrame:
        """
        Compute per-feature statistics and store to registry.

        Returns:
            DataFrame with feature statistics
        """
        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        feature_cols = feature_cols or [
            c for c in df.columns
            if (c.startswith("fac_") or c.startswith("ti_") or c.startswith("ts_"))
            and pd.api.types.is_numeric_dtype(df[c])
        ]

        # Flatten multi-index if needed
        flat = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df
        n_tickers = flat["ticker"].nunique() if "ticker" in flat.columns else 1
        n_dates   = flat["date"].nunique()   if "date" in flat.columns else len(flat)

        records = []
        for col in feature_cols:
            if col not in flat.columns:
                continue
            series = flat[col].dropna()
            if series.empty:
                continue
            records.append({
                "run_id": run_id,
                "feature_name": col,
                "computed_at": datetime.now(),
                "n_tickers": n_tickers,
                "n_dates": n_dates,
                "null_pct": flat[col].isna().mean(),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min_val": float(series.min()),
                "max_val": float(series.max()),
                "p5": float(series.quantile(0.05)),
                "p95": float(series.quantile(0.95)),
            })

        stats_df = pd.DataFrame(records)

        if not stats_df.empty:
            with self._conn() as con:
                con.register("_stats", stats_df)
                con.execute("INSERT OR REPLACE INTO feature_stats SELECT * FROM _stats")
            logger.info(f"Stored stats for {len(stats_df)} features (run={run_id})")

        return stats_df

    # ── Feature Selection ─────────────────────────────────────────────────────

    def select_features(
        self,
        df: pd.DataFrame,
        groups: Optional[List[str]] = None,
        max_null_pct: float = 0.3,
        min_std: float = 1e-4,
        remove_correlated: bool = False,
        corr_threshold: float = 0.95,
    ) -> List[str]:
        """
        Select a clean subset of features for modeling.

        Args:
            df: Feature DataFrame (used for live stats)
            groups: Only include these groups (e.g., ["factor", "technical"])
            max_null_pct: Drop features with more than this fraction missing
            min_std: Drop near-constant features
            remove_correlated: Drop highly correlated features
            corr_threshold: Correlation threshold for removal

        Returns:
            List of selected feature column names
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [
            c for c in numeric_cols
            if c.startswith(("fac_", "ti_", "ts_"))
        ]

        # Filter by group
        if groups:
            prefix_map = {"factor": "fac_", "technical": "ti_", "timeseries": "ts_"}
            prefixes = tuple(prefix_map[g] for g in groups if g in prefix_map)
            feature_cols = [c for c in feature_cols if c.startswith(prefixes)]

        # Drop high-null features
        null_pcts = df[feature_cols].isna().mean()
        feature_cols = null_pcts[null_pcts <= max_null_pct].index.tolist()

        # Drop near-constant features
        stds = df[feature_cols].std()
        feature_cols = stds[stds >= min_std].index.tolist()

        # Remove highly correlated pairs (keep first in sorted order)
        if remove_correlated and len(feature_cols) > 1:
            feature_cols = self._remove_correlated(df[feature_cols], corr_threshold)

        logger.info(f"Feature selection: {len(feature_cols)} features selected")
        return feature_cols

    @staticmethod
    def _remove_correlated(df: pd.DataFrame, threshold: float) -> List[str]:
        """Greedy removal of highly correlated features."""
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = set()
        for col in upper.columns:
            if col in to_drop:
                continue
            correlated = upper.index[upper[col] > threshold].tolist()
            to_drop.update(correlated)
        return [c for c in df.columns if c not in to_drop]

    # ── Correlation Analysis ──────────────────────────────────────────────────

    def compute_correlations(
        self,
        df: pd.DataFrame,
        feature_cols: List[str] = None,
        run_id: str = None,
        store: bool = True,
    ) -> pd.DataFrame:
        """Compute and optionally store feature correlation matrix."""
        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        feature_cols = feature_cols or [
            c for c in df.columns
            if c.startswith(("fac_", "ti_", "ts_"))
            and pd.api.types.is_numeric_dtype(df[c])
        ]

        corr_matrix = df[feature_cols].corr()

        if store:
            records = []
            for i, fa in enumerate(corr_matrix.columns):
                for j, fb in enumerate(corr_matrix.columns):
                    if j <= i:
                        continue
                    val = corr_matrix.loc[fa, fb]
                    if not np.isnan(val):
                        records.append({
                            "run_id": run_id,
                            "feature_a": fa,
                            "feature_b": fb,
                            "correlation": val,
                            "computed_at": datetime.now(),
                        })

            corr_df = pd.DataFrame(records)
            if not corr_df.empty:
                with self._conn() as con:
                    con.register("_corr", corr_df)
                    con.execute("INSERT OR REPLACE INTO feature_correlations SELECT * FROM _corr")

        return corr_matrix

    # ── Store Importance ──────────────────────────────────────────────────────

    def store_importance(
        self,
        importance_dict: Dict[str, float],
        model_id: str,
    ):
        """Store feature importance scores from a downstream model."""
        records = [
            {
                "model_id": model_id,
                "feature_name": fname,
                "importance": float(imp),
                "rank_in_model": rank + 1,
                "computed_at": datetime.now(),
            }
            for rank, (fname, imp)
            in enumerate(sorted(importance_dict.items(), key=lambda x: -x[1]))
        ]

        df = pd.DataFrame(records)
        with self._conn() as con:
            con.register("_imp", df)
            con.execute("INSERT OR REPLACE INTO feature_importance SELECT * FROM _imp")
        logger.info(f"Stored importance for {len(records)} features (model={model_id})")

    # ── Query Methods ─────────────────────────────────────────────────────────

    def get_catalog(self, group: Optional[str] = None) -> pd.DataFrame:
        """Return feature catalog, optionally filtered by group."""
        where = f"WHERE feature_group = '{group}'" if group else ""
        with self._conn() as con:
            return con.execute(
                f"SELECT * FROM feature_catalog {where} ORDER BY feature_group, subgroup, name"
            ).fetchdf()

    def get_top_features(
        self, model_id: str, top_n: int = 20
    ) -> pd.DataFrame:
        """Return top features by importance for a model."""
        with self._conn() as con:
            return con.execute("""
                SELECT fi.feature_name, fi.importance, fi.rank_in_model,
                       fc.description, fc.feature_group, fc.subgroup
                FROM feature_importance fi
                LEFT JOIN feature_catalog fc ON fi.feature_name = fc.name
                WHERE fi.model_id = ?
                ORDER BY fi.importance DESC
                LIMIT ?
            """, [model_id, top_n]).fetchdf()

    def get_high_null_features(
        self, run_id: str, threshold: float = 0.3
    ) -> pd.DataFrame:
        """Identify features with high null rates."""
        with self._conn() as con:
            return con.execute("""
                SELECT feature_name, null_pct, n_dates, n_tickers
                FROM feature_stats
                WHERE run_id = ? AND null_pct > ?
                ORDER BY null_pct DESC
            """, [run_id, threshold]).fetchdf()

    def summary(self) -> Dict:
        """Return a summary of the registry contents."""
        with self._conn() as con:
            n_features = con.execute("SELECT COUNT(*) FROM feature_catalog").fetchone()[0]
            n_groups   = con.execute("SELECT COUNT(DISTINCT feature_group) FROM feature_catalog").fetchone()[0]
            n_runs     = con.execute("SELECT COUNT(DISTINCT run_id) FROM feature_stats").fetchone()[0]
        return {
            "total_features": n_features,
            "groups": n_groups,
            "stat_runs": n_runs,
        }
EOF_QUANT_AGENT_FILE

# ── feature_engine.py ───────────────────────────────────────────
cat > feature_engine.py << 'EOF_QUANT_AGENT_FILE'
"""
Feature Engineering Orchestrator
Phase 3 entry point — runs the full feature engineering pipeline
on top of Phase 2 data pipeline outputs.

Usage:
    python feature_engine.py --mode full
    python feature_engine.py --mode technical --tickers AAPL MSFT
    python feature_engine.py --mode factors
    python feature_engine.py --inspect            # Show feature catalog
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger
from rich.console import Console
from rich.table import Table
from rich import print as rprint

from config.settings import CONFIG, PROCESSED_DIR
from feature_engineering.base import FeaturePipeline
from feature_engineering.technical.indicators import TechnicalIndicators
from feature_engineering.factors.factor_calculator import FactorCalculator
from feature_engineering.normalization.cross_sectional import (
    CrossSectionalNormalizer, TimeSeriesNormalizer,
)
from feature_engineering.timeseries.ts_features import TimeSeriesFeatures
from feature_engineering.registry.feature_registry import FeatureRegistry
from data_pipeline.storage.duckdb_storage import DuckDBStorage
from data_pipeline.versioning.version_manager import DataVersionManager

console = Console()


class FeatureEngineer:
    """
    Orchestrates all feature engineering steps.

    Flow:
        Load raw prices (from Phase 2 DuckDB)
          → Technical Indicators (per ticker)
          → Factor Calculator (per ticker, uses fundamentals)
          → Time-Series Features (per ticker)
          → Cross-Sectional Normalization (across all tickers at each date)
          → Feature Registry (catalog + stats)
          → Version & Save (DuckDB + Parquet)
    """

    def __init__(self):
        self.db          = DuckDBStorage()
        self.version_mgr = DataVersionManager()
        self.registry    = FeatureRegistry()
        self._pipeline: Optional[FeaturePipeline] = None

    # ── Pipeline Construction ─────────────────────────────────────────────────

    def build_pipeline(
        self,
        include_technical: bool = True,
        include_factors: bool = True,
        include_timeseries: bool = True,
        include_crosssec: bool = True,
        benchmark_returns: Optional[pd.Series] = None,
        cs_feature_cols: Optional[List[str]] = None,
    ) -> FeaturePipeline:
        """Build the full feature pipeline with all calculators."""
        calculators = []

        if include_technical:
            calculators.append(TechnicalIndicators(verbose=True))

        if include_factors:
            calculators.append(FactorCalculator(
                benchmark_returns=benchmark_returns,
                verbose=True,
            ))

        if include_timeseries:
            calculators.append(TimeSeriesFeatures(verbose=True))

        if include_crosssec:
            calculators.append(CrossSectionalNormalizer(
                feature_cols=cs_feature_cols,
                methods=["zscore", "rank", "wins_zscore"],
                sector_neutral=False,
                verbose=True,
            ))

        self._pipeline = FeaturePipeline(calculators)
        return self._pipeline

    # ── Data Loading ──────────────────────────────────────────────────────────

    def load_prices(
        self,
        tickers: Optional[List[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load OHLCV data from Phase 2 DuckDB storage."""
        logger.info("Loading price data from DuckDB")
        df = self.db.get_prices(tickers=tickers, start=start, end=end)

        if df.empty:
            logger.warning("No price data in DuckDB — attempting to load from versioned Parquet")
            try:
                df = self.version_mgr.load("prices_raw")
            except FileNotFoundError:
                logger.error("No price data available. Run Phase 2 pipeline first.")
                return pd.DataFrame()

        # Ensure MultiIndex (date, ticker)
        if "date" in df.columns and "ticker" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index(["date", "ticker"]).sort_index()
        elif not isinstance(df.index, pd.MultiIndex):
            logger.warning("Price data has unexpected index structure")

        logger.info(f"Loaded prices: {df.shape} | {df.index.get_level_values('ticker').nunique()} tickers")
        return df

    def load_fundamentals(self) -> pd.DataFrame:
        """Load latest fundamentals snapshot for value/quality factors."""
        try:
            return self.version_mgr.load("fundamentals")
        except FileNotFoundError:
            logger.warning("No fundamentals data in version store")
            return pd.DataFrame()

    def load_spy_returns(self) -> Optional[pd.Series]:
        """Load SPY returns as market benchmark for beta calculation."""
        df = self.db.get_prices(tickers=["SPY"])
        if df.empty or "close" not in df.columns:
            return None
        close = df.xs("SPY", level="ticker")["close"] if "ticker" in df.index.names else df["close"]
        return np.log(close / close.shift(1)).rename("spy_ret")

    # ── Merge Fundamentals ────────────────────────────────────────────────────

    def merge_fundamentals(
        self, prices: pd.DataFrame, fundamentals: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Left-join fundamental data into the prices MultiIndex DataFrame.
        Adds columns prefixed 'f_' for use by FactorCalculator.
        """
        if fundamentals.empty:
            return prices

        fund = fundamentals.copy()
        if "as_of" in fund.columns:
            fund = fund.drop(columns=["as_of"], errors="ignore")
        fund.columns = [f"f_{c}" if not c.startswith("f_") else c for c in fund.columns]

        result_parts = []
        for ticker, group in prices.groupby(level="ticker"):
            grp = group.droplevel("ticker").copy()
            if ticker in fund.index:
                for col, val in fund.loc[ticker].items():
                    grp[col] = val
            grp["ticker"] = ticker
            result_parts.append(grp)

        combined = pd.concat(result_parts)
        return combined.reset_index().set_index(["date", "ticker"]).sort_index()

    # ── Full Run ──────────────────────────────────────────────────────────────

    def run_full(
        self,
        tickers: Optional[List[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        save: bool = True,
    ) -> pd.DataFrame:
        """
        End-to-end feature engineering run.

        Returns:
            Multi-index (date, ticker) DataFrame with all features
        """
        run_id = str(uuid.uuid4())[:8]
        started_at = datetime.now()

        console.rule(f"[bold cyan]Feature Engineering — Run [{run_id}]")
        logger.info(f"Started: {started_at.strftime('%Y-%m-%d %H:%M:%S')}")

        # ── 1. Load data ───────────────────────────────────────────────────────
        prices = self.load_prices(tickers, start, end)
        if prices.empty:
            logger.error("No data to process")
            return pd.DataFrame()

        fundamentals = self.load_fundamentals()
        benchmark    = self.load_spy_returns()

        if not fundamentals.empty:
            prices = self.merge_fundamentals(prices, fundamentals)
            logger.info(f"Fundamentals merged: {len(prices.columns)} columns total")

        # ── 2. Build pipeline ──────────────────────────────────────────────────
        pipeline = self.build_pipeline(benchmark_returns=benchmark)
        self.registry.register_from_pipeline(pipeline)

        # ── 3. Run pipeline ────────────────────────────────────────────────────
        console.print("\n[bold]Running feature calculators...")
        features_df = pipeline.run(prices, group_by_ticker=True)

        # ── 4. Feature selection (remove high-null, near-constant) ─────────────
        selected = self.registry.select_features(
            features_df,
            max_null_pct=0.4,
            min_std=1e-4,
            remove_correlated=False,
        )
        base_cols  = ["open", "high", "low", "close", "volume",
                      "adj_close", "returns_1d", "returns_5d"]
        keep_cols  = [c for c in base_cols if c in features_df.columns] + selected
        final_df   = features_df[keep_cols]

        # ── 5. Compute registry stats ──────────────────────────────────────────
        stats_df = self.registry.compute_stats(final_df, run_id=run_id)

        # ── 6. Time-series Z-score for selected factors ────────────────────────
        fac_cols = [c for c in selected if c.startswith("fac_")]
        ts_norm  = TimeSeriesNormalizer()
        for ticker, grp in final_df.groupby(level="ticker"):
            for col in fac_cols[:10]:  # Cap for performance
                if col in grp.columns:
                    ts_z = ts_norm.rolling_zscore(grp[col], window=252)
                    final_df.loc[grp.index, f"{col}_ts_zscore"] = ts_z.values

        # ── 7. Save ────────────────────────────────────────────────────────────
        if save:
            version_id = self.version_mgr.save(
                final_df,
                "feature_matrix",
                tags=["production", "features"],
                metadata={
                    "run_id": run_id,
                    "n_features": len(selected),
                    "tickers": list(final_df.index.get_level_values("ticker").unique()),
                    "date_start": str(final_df.index.get_level_values("date").min()),
                    "date_end": str(final_df.index.get_level_values("date").max()),
                },
            )
            logger.success(f"Feature matrix versioned: {final_df.shape} → @{version_id}")

        # ── Summary ────────────────────────────────────────────────────────────
        elapsed = (datetime.now() - started_at).total_seconds()
        self._print_summary(final_df, selected, elapsed, run_id)

        return final_df

    def _print_summary(
        self,
        df: pd.DataFrame,
        selected: List[str],
        elapsed: float,
        run_id: str,
    ):
        n_tickers = df.index.get_level_values("ticker").nunique()
        n_dates   = df.index.get_level_values("date").nunique()

        table = Table(title=f"Feature Engineering Summary [run={run_id}]")
        table.add_column("Metric", style="cyan")
        table.add_column("Value",  style="green")

        table.add_row("Total Features",  str(len(selected)))
        table.add_row("Technical (ti_)", str(len([c for c in selected if c.startswith("ti_")])))
        table.add_row("Factor (fac_)",   str(len([c for c in selected if c.startswith("fac_")])))
        table.add_row("TimeSeries (ts_)",str(len([c for c in selected if c.startswith("ts_")])))
        table.add_row("Tickers",         str(n_tickers))
        table.add_row("Dates",           str(n_dates))
        table.add_row("Total Rows",      f"{len(df):,}")
        table.add_row("Elapsed",         f"{elapsed:.1f}s")

        console.print(table)

    # ── Single-Ticker Mode ────────────────────────────────────────────────────

    def run_single_ticker(
        self,
        prices_df: pd.DataFrame,
        ticker: str = "STOCK",
    ) -> pd.DataFrame:
        """
        Lightweight single-ticker feature computation.
        No cross-sectional normalization (requires multiple tickers).

        Args:
            prices_df: Single-ticker OHLCV DataFrame indexed by date
            ticker: Ticker label (for reference)

        Returns:
            Enriched DataFrame with all time-series features
        """
        pipeline = FeaturePipeline([
            TechnicalIndicators(),
            FactorCalculator(),
            TimeSeriesFeatures(),
        ])
        return pipeline.run(prices_df, group_by_ticker=False)

    # ── Inspect Mode ─────────────────────────────────────────────────────────

    def inspect(self):
        """Print feature catalog summary."""
        catalog = self.registry.get_catalog()
        summary = self.registry.summary()

        console.rule("[bold cyan]Feature Registry")
        rprint(f"  Total features: [green]{summary['total_features']}[/green]")
        rprint(f"  Groups: [green]{summary['groups']}[/green]")
        rprint(f"  Stat runs: [green]{summary['stat_runs']}[/green]\n")

        for group in ["technical", "factor", "timeseries", "normalization"]:
            grp_df = catalog[catalog["feature_group"] == group]
            if grp_df.empty:
                continue
            table = Table(title=f"[bold]{group.upper()} Features ({len(grp_df)})")
            table.add_column("Name", style="cyan", no_wrap=True)
            table.add_column("Subgroup")
            table.add_column("Lookback", justify="right")
            table.add_column("Description")
            for _, row in grp_df.head(25).iterrows():
                table.add_row(
                    str(row["name"]),
                    str(row["subgroup"]),
                    str(row["lookback_days"]),
                    str(row["description"])[:60],
                )
            console.print(table)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Quant Agent - Feature Engineering")
    parser.add_argument("--mode",
                        choices=["full", "technical", "factors", "timeseries", "inspect"],
                        default="full")
    parser.add_argument("--tickers", nargs="*")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end",   type=str, default=None)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()

    fe = FeatureEngineer()

    if args.mode == "inspect" or args.inspect:
        fe.inspect()
        return

    if args.mode == "full":
        fe.run_full(tickers=args.tickers, start=args.start, end=args.end)
    elif args.mode == "technical":
        prices = fe.load_prices(tickers=args.tickers, start=args.start, end=args.end)
        pipeline = FeaturePipeline([TechnicalIndicators(verbose=True)])
        result = pipeline.run(prices, group_by_ticker=True)
        fe.version_mgr.save(result, "technical_features", tags=["technical"])
        logger.success(f"Technical features: {result.shape}")
    elif args.mode == "factors":
        prices = fe.load_prices(tickers=args.tickers, start=args.start, end=args.end)
        bench  = fe.load_spy_returns()
        pipeline = FeaturePipeline([FactorCalculator(benchmark_returns=bench, verbose=True)])
        result = pipeline.run(prices, group_by_ticker=True)
        fe.version_mgr.save(result, "factor_features", tags=["factors"])
        logger.success(f"Factor features: {result.shape}")
    elif args.mode == "timeseries":
        prices = fe.load_prices(tickers=args.tickers, start=args.start, end=args.end)
        pipeline = FeaturePipeline([TimeSeriesFeatures(verbose=True)])
        result = pipeline.run(prices, group_by_ticker=True)
        fe.version_mgr.save(result, "ts_features", tags=["timeseries"])
        logger.success(f"Time-series features: {result.shape}")


if __name__ == "__main__":
    main()
EOF_QUANT_AGENT_FILE

# ── data_quality/__init__.py ────────────────────────────────────
cat > data_quality/__init__.py << 'HEREDOC'
HEREDOC

# ── data_quality/base.py ────────────────────────────────────────
cat > data_quality/base.py << 'EOF_QUANT_AGENT_FILE'
"""
Data Quality Management — Base Classes & Shared Types
Phase 3: Data Quality Control

Provides foundation for:
  - Survival bias removal
  - Missing/outlier handling
  - Enhanced data versioning
  - Audit trail
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class CheckSeverity(str, Enum):
    INFO    = "INFO"
    WARNING = "WARNING"
    ERROR   = "ERROR"
    FATAL   = "FATAL"   # Blocks pipeline


class IssueType(str, Enum):
    # Missing data
    NULL_VALUE      = "NULL_VALUE"
    ALL_NULL_COL    = "ALL_NULL_COL"
    SPARSE_SERIES   = "SPARSE_SERIES"
    STALE_DATA      = "STALE_DATA"

    # Outliers
    PRICE_SPIKE     = "PRICE_SPIKE"
    EXTREME_RETURN  = "EXTREME_RETURN"
    ZERO_PRICE      = "ZERO_PRICE"
    NEG_PRICE       = "NEG_PRICE"
    VOLUME_ANOMALY  = "VOLUME_ANOMALY"
    OHLC_INVALID    = "OHLC_INVALID"

    # Survival bias
    DELISTED_STOCK  = "DELISTED_STOCK"
    SURVIVORSHIP    = "SURVIVORSHIP"
    BACKFILL_BIAS   = "BACKFILL_BIAS"
    INDEX_RECONST   = "INDEX_REBALANCE"

    # Structural
    DUPLICATE_ROW   = "DUPLICATE_ROW"
    FUTURE_DATE     = "FUTURE_DATE"
    GAP_IN_SERIES   = "GAP_IN_SERIES"
    SCHEMA_CHANGE   = "SCHEMA_CHANGE"


class RemediationAction(str, Enum):
    KEEP           = "KEEP"           # No action needed
    DROP_ROW       = "DROP_ROW"       # Remove the row
    DROP_COLUMN    = "DROP_COLUMN"    # Remove the column
    FFILL          = "FFILL"          # Forward fill
    INTERPOLATE    = "INTERPOLATE"    # Linear interpolation
    CLIP           = "CLIP"           # Clip to bounds
    WINSORIZE      = "WINSORIZE"      # Cap at percentile
    IMPUTE_MEDIAN  = "IMPUTE_MEDIAN"  # Fill with rolling median
    IMPUTE_MODEL   = "IMPUTE_MODEL"   # Model-based imputation
    FLAG_ONLY      = "FLAG_ONLY"      # Mark but don't fix
    MARK_DELISTED  = "MARK_DELISTED"  # Mark as delisted stock


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QualityIssue:
    """A single data quality issue detected in a dataset."""
    issue_id:    str
    issue_type:  IssueType
    severity:    CheckSeverity
    dataset:     str
    column:      Optional[str]
    ticker:      Optional[str]
    date_range:  Optional[Tuple[str, str]]
    n_affected:  int
    description: str
    action_taken: RemediationAction
    metadata:    Dict[str, Any] = field(default_factory=dict)
    detected_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["issue_type"]   = self.issue_type.value
        d["severity"]     = self.severity.value
        d["action_taken"] = self.action_taken.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


@dataclass
class QualityReport:
    """
    Comprehensive quality report for a dataset.
    Produced after running all quality checks + remediation.
    """
    run_id:       str
    dataset_name: str
    started_at:   datetime
    completed_at: Optional[datetime] = None

    # Counts
    n_rows_input:    int = 0
    n_rows_output:   int = 0
    n_tickers_input: int = 0
    n_tickers_output:int = 0
    n_dates_input:   int = 0
    n_dates_output:  int = 0

    # Issues
    issues:       List[QualityIssue] = field(default_factory=list)
    checks_run:   int = 0
    checks_passed:int = 0
    checks_failed:int = 0

    # Flags
    survival_bias_removed: bool = False
    n_delisted_removed:    int = 0
    n_survivorship_flags:  int = 0

    # Missing / Outlier
    n_nulls_before:  int = 0
    n_nulls_after:   int = 0
    n_outliers_fixed:int = 0
    n_rows_dropped:  int = 0

    # Overall gate
    passed: bool = True

    def add_issue(self, issue: QualityIssue):
        self.issues.append(issue)
        if issue.severity == CheckSeverity.FATAL:
            self.passed = False

    def error_issues(self) -> List[QualityIssue]:
        return [i for i in self.issues if i.severity in (CheckSeverity.ERROR, CheckSeverity.FATAL)]

    def by_type(self, issue_type: IssueType) -> List[QualityIssue]:
        return [i for i in self.issues if i.issue_type == issue_type]

    def summary_dict(self) -> Dict:
        return {
            "run_id": self.run_id,
            "dataset": self.dataset_name,
            "passed": self.passed,
            "rows": {"input": self.n_rows_input, "output": self.n_rows_output,
                     "dropped": self.n_rows_dropped},
            "tickers": {"input": self.n_tickers_input, "output": self.n_tickers_output},
            "checks": {"run": self.checks_run, "passed": self.checks_passed,
                       "failed": self.checks_failed},
            "survival_bias": {"removed": self.survival_bias_removed,
                              "delisted": self.n_delisted_removed,
                              "survivorship_flags": self.n_survivorship_flags},
            "data_quality": {"nulls_before": self.n_nulls_before,
                             "nulls_after": self.n_nulls_after,
                             "outliers_fixed": self.n_outliers_fixed},
            "issue_count": len(self.issues),
            "errors": len(self.error_issues()),
        }

    def __str__(self) -> str:
        icon = "✅" if self.passed else "❌"
        s = self.summary_dict()
        return (
            f"{icon} QualityReport[{self.dataset_name}]\n"
            f"  Rows: {s['rows']['input']} → {s['rows']['output']} "
            f"(dropped {s['rows']['dropped']})\n"
            f"  Checks: {s['checks']['passed']}/{s['checks']['run']} passed\n"
            f"  Issues: {s['issue_count']} total, {s['errors']} errors\n"
            f"  Nulls:  {s['data_quality']['nulls_before']} → {s['data_quality']['nulls_after']}\n"
            f"  Outliers fixed: {s['data_quality']['outliers_fixed']}\n"
            f"  Survival bias removed: {s['survival_bias']['removed']}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Base Quality Checker
# ─────────────────────────────────────────────────────────────────────────────

class QualityCheckerBase:
    """Abstract base for all quality checkers."""

    CHECKER_NAME: ClassVar[str] = "base"

    def __init__(self, strict: bool = False):
        self.strict = strict  # If True, ERROR → FATAL

    def _severity(self, base: CheckSeverity) -> CheckSeverity:
        if self.strict and base == CheckSeverity.ERROR:
            return CheckSeverity.FATAL
        return base

    def _make_id(self, issue_type: IssueType, col: str = "", ticker: str = "") -> str:
        parts = [self.CHECKER_NAME, issue_type.value, col, ticker]
        return "_".join(p for p in parts if p)

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        raise NotImplementedError
EOF_QUANT_AGENT_FILE

# ── data_quality/survival_bias/__init__.py ──────────────────────
cat > data_quality/survival_bias/__init__.py << 'HEREDOC'
HEREDOC

# ── data_quality/survival_bias/survival_bias.py ─────────────────
cat > data_quality/survival_bias/survival_bias.py << 'EOF_QUANT_AGENT_FILE'
"""
Survival Bias Removal
=====================
The most critical source of bias in backtesting.

Problems addressed:
  1. Survivorship Bias     — using only stocks that survived to today
  2. Delisting Bias        — not accounting for stocks that were delisted
                             (typically -30% to -100% final return)
  3. Index Reconstitution  — S&P 500 additions/removals create look-ahead bias
  4. Backfill Bias         — fundamental data that was later restated
  5. IPO Bias              — newly listed stocks with short history
  6. Reverse Split Bias    — price inflation from reverse splits

Methods:
  - Track historical universe via CRSP-like delisting records
  - Apply delisting returns when stocks are removed
  - Mark stocks as active/inactive at each point in time
  - Flag potential survivorship contamination

Reference:
  Shumway (1997): "The Delisting Bias in CRSP Data"
  Banz & Breen (1986): "Sample-Selection Biases and the Historical Return..."
"""
from __future__ import annotations

import uuid
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import duckdb
from loguru import logger

from data_quality.base import (
    QualityCheckerBase, QualityReport, QualityIssue,
    IssueType, CheckSeverity, RemediationAction,
)
from config.settings import DATA_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Delisting Database
# ─────────────────────────────────────────────────────────────────────────────

class DelistingDatabase:
    """
    Maintains a database of known delisted/merged/bankrupt stocks
    with their delisting date and final return.

    Data Sources (in priority order):
      1. User-provided CSV (most accurate for custom universes)
      2. CRSP-compatible delisting file
      3. Heuristic detection from price data gaps

    Schema:
        ticker, delist_date, delist_type, delist_return, reason, exchange
    """

    DB_PATH = DATA_DIR / "delisting_registry.duckdb"

    DELIST_TYPES = {
        "MERGER":       "Merger/Acquisition",
        "BANKRUPTCY":   "Bankruptcy/Delisted",
        "VIOLATION":    "Listing Violation",
        "REVERSE_MERGE":"Reverse Merger",
        "LIQUIDATION":  "Liquidation",
        "VOLUNTARY":    "Voluntary Delisting",
        "UNKNOWN":      "Unknown",
    }

    # Known historical delistings (expand with your universe)
    # Format: (ticker, delist_date, delist_type, approx_return, reason)
    KNOWN_DELISTINGS: List[Tuple] = [
        # 2008 Financial Crisis
        ("LEH",  "2008-09-15", "BANKRUPTCY",  -1.00, "Lehman Brothers bankruptcy"),
        ("WAMU", "2008-09-25", "BANKRUPTCY",  -1.00, "Washington Mutual seizure"),
        ("CIT",  "2009-11-01", "BANKRUPTCY",  -0.95, "CIT Group bankruptcy"),
        # 2020-2023
        ("SPCE", "2024-09-20", "VOLUNTARY",   -0.92, "Virgin Galactic delisted"),
        ("BBBY", "2023-04-23", "BANKRUPTCY",  -1.00, "Bed Bath & Beyond bankruptcy"),
        ("SVB",  "2023-03-10", "VIOLATION",   -0.99, "Silicon Valley Bank failure"),
        ("SIVB", "2023-03-10", "VIOLATION",   -0.99, "SVB Financial Group"),
        ("FRC",  "2023-05-01", "VIOLATION",   -0.99, "First Republic Bank failure"),
        ("SBNY", "2023-03-12", "VIOLATION",   -0.99, "Signature Bank closure"),
    ]

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or self.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._seed_known_delistings()

    def _init_db(self):
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS delistings (
                    ticker          VARCHAR NOT NULL,
                    delist_date     DATE NOT NULL,
                    delist_type     VARCHAR,
                    delist_return   DOUBLE,        -- Final period return (e.g. -1.0 = -100%)
                    reason          VARCHAR,
                    exchange        VARCHAR,
                    source          VARCHAR,       -- 'manual' | 'crsp' | 'detected'
                    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (ticker, delist_date)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS universe_snapshots (
                    snapshot_date   DATE NOT NULL,
                    ticker          VARCHAR NOT NULL,
                    is_active       BOOLEAN NOT NULL,
                    index_member    VARCHAR,       -- 'SP500' | 'SP400' | 'RUSSELL2000' | NULL
                    added_date      DATE,
                    removed_date    DATE,
                    PRIMARY KEY (snapshot_date, ticker)
                )
            """)

    def _seed_known_delistings(self):
        """Seed database with known historical delistings."""
        with duckdb.connect(str(self.db_path)) as con:
            for ticker, ddate, dtype, dret, reason in self.KNOWN_DELISTINGS:
                try:
                    con.execute("""
                        INSERT OR IGNORE INTO delistings
                        (ticker, delist_date, delist_type, delist_return, reason, source)
                        VALUES (?, ?, ?, ?, ?, 'manual')
                    """, [ticker, ddate, dtype, dret, reason])
                except Exception:
                    pass

    def add_delisting(
        self,
        ticker: str,
        delist_date: str,
        delist_type: str = "UNKNOWN",
        delist_return: float = -1.0,
        reason: str = "",
        source: str = "manual",
    ):
        """Register a new delisting event."""
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                INSERT OR REPLACE INTO delistings
                (ticker, delist_date, delist_type, delist_return, reason, source)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [ticker, delist_date, delist_type, float(delist_return), reason, source])
        logger.debug(f"Registered delisting: {ticker} on {delist_date} ({delist_type})")

    def load_from_csv(self, csv_path: str):
        """
        Load delistings from CSV file.
        Expected columns: ticker, delist_date, delist_type, delist_return, reason
        """
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.lower().str.strip()
        required = ["ticker", "delist_date"]
        if not all(c in df.columns for c in required):
            raise ValueError(f"CSV must contain columns: {required}")

        for _, row in df.iterrows():
            self.add_delisting(
                ticker=str(row["ticker"]).upper(),
                delist_date=str(row["delist_date"]),
                delist_type=str(row.get("delist_type", "UNKNOWN")),
                delist_return=float(row.get("delist_return", -1.0)),
                reason=str(row.get("reason", "")),
                source="csv",
            )
        logger.info(f"Loaded {len(df)} delistings from {csv_path}")

    def get_delisted_on_or_before(
        self, as_of_date: str
    ) -> pd.DataFrame:
        """Return all tickers delisted on or before a given date."""
        with duckdb.connect(str(self.db_path)) as con:
            return con.execute("""
                SELECT * FROM delistings
                WHERE delist_date <= ?
                ORDER BY delist_date DESC
            """, [as_of_date]).fetchdf()

    def is_delisted(self, ticker: str, as_of_date: str) -> bool:
        """Check if a ticker was delisted as of a given date."""
        with duckdb.connect(str(self.db_path)) as con:
            result = con.execute("""
                SELECT COUNT(*) FROM delistings
                WHERE ticker = ? AND delist_date <= ?
            """, [ticker.upper(), as_of_date]).fetchone()
        return result[0] > 0

    def get_delist_return(self, ticker: str) -> Optional[float]:
        """Get the registered delisting return for a ticker."""
        with duckdb.connect(str(self.db_path)) as con:
            result = con.execute("""
                SELECT delist_return FROM delistings
                WHERE ticker = ?
                ORDER BY delist_date DESC LIMIT 1
            """, [ticker.upper()]).fetchone()
        return result[0] if result else None

    def get_all_tickers(self) -> Set[str]:
        """Return all tickers in the delisting registry."""
        with duckdb.connect(str(self.db_path)) as con:
            rows = con.execute("SELECT DISTINCT ticker FROM delistings").fetchall()
        return {r[0] for r in rows}


# ─────────────────────────────────────────────────────────────────────────────
# Survival Bias Detector
# ─────────────────────────────────────────────────────────────────────────────

class SurvivalBiasDetector(QualityCheckerBase):
    """
    Detects survivorship bias in price/return datasets.

    Checks:
      1. Missing delistings  — known-delisted stocks absent from dataset
      2. Data gaps at delist — last price before delisting
      3. Backfill detection  — data begins before IPO date
      4. Index rebalance bias— stocks only present post-index-addition
      5. Short history stocks — IPO < 12 months ago (avoid IPO effect)
      6. Price continuity    — sudden data termination without reason

    The detector NEVER modifies data — it only reports issues.
    Actual removal/marking is done by SurvivalBiasRemover.
    """

    CHECKER_NAME = "survival_bias_detector"
    MIN_HISTORY_DAYS = 252  # Require 1 year of history

    def __init__(
        self,
        delist_db: Optional[DelistingDatabase] = None,
        min_history_days: int = 252,
        flag_short_history: bool = True,
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.delist_db = delist_db or DelistingDatabase()
        self.min_history_days = min_history_days
        self.flag_short_history = flag_short_history

    def check(
        self,
        df: pd.DataFrame,
        report: QualityReport,
    ) -> pd.DataFrame:
        """
        Run all survival bias checks on a MultiIndex (date, ticker) DataFrame.
        Returns the same DataFrame (detector doesn't modify data).
        """
        if df.empty:
            return df

        is_multiindex = isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names
        if not is_multiindex:
            logger.warning("SurvivalBiasDetector: expected MultiIndex (date, ticker)")
            return df

        tickers = df.index.get_level_values("ticker").unique().tolist()
        dates   = pd.to_datetime(df.index.get_level_values("date"))
        as_of   = dates.max().strftime("%Y-%m-%d")

        report.checks_run += 5

        # Check 1: Known delistings in dataset
        self._check_known_delistings(df, tickers, as_of, report)

        # Check 2: Sudden data termination
        self._check_data_termination(df, as_of, report)

        # Check 3: Short history (IPO effect)
        if self.flag_short_history:
            self._check_short_history(df, report)

        # Check 4: Suspicious data start (backfill bias)
        self._check_backfill_patterns(df, report)

        # Check 5: Universe completeness
        self._check_universe_completeness(df, tickers, report)

        return df

    def _check_known_delistings(
        self, df: pd.DataFrame, tickers: List[str], as_of: str, report: QualityReport
    ):
        """Check if known-delisted stocks are still in dataset without proper handling."""
        delisted_in_db = self.delist_db.get_all_tickers()
        delisted_in_data = set(tickers) & delisted_in_db

        if not delisted_in_data:
            report.checks_passed += 1
            return

        for ticker in delisted_in_data:
            delist_return = self.delist_db.get_delist_return(ticker)
            # Check if the delisting return was already applied
            try:
                ticker_data = df.xs(ticker, level="ticker")
                if "returns_1d" in ticker_data.columns:
                    last_ret = ticker_data["returns_1d"].iloc[-1]
                    # If last return is NOT the delist return, flag it
                    if delist_return and abs(last_ret - delist_return) > 0.01:
                        issue = QualityIssue(
                            issue_id=self._make_id(IssueType.DELISTED_STOCK, ticker=ticker),
                            issue_type=IssueType.DELISTED_STOCK,
                            severity=self._severity(CheckSeverity.WARNING),
                            dataset=report.dataset_name,
                            column="returns_1d",
                            ticker=ticker,
                            date_range=None,
                            n_affected=1,
                            description=f"{ticker} is in delisting registry (return={delist_return:.0%}) "
                                        f"but last observed return={last_ret:.2%}. "
                                        "Delisting return may not be applied.",
                            action_taken=RemediationAction.FLAG_ONLY,
                            metadata={"delist_return": delist_return, "last_return": last_ret},
                        )
                        report.add_issue(issue)
                        report.n_survivorship_flags += 1
            except KeyError:
                pass

        report.checks_failed += 1 if report.n_survivorship_flags > 0 else 0
        report.checks_passed += 1 if report.n_survivorship_flags == 0 else 0

    def _check_data_termination(
        self, df: pd.DataFrame, as_of: str, report: QualityReport
    ):
        """
        Detect tickers whose data ends significantly before the as-of date.
        Potential sign of delisting not captured in the delisting DB.
        """
        as_of_ts = pd.Timestamp(as_of)
        terminated = []

        for ticker in df.index.get_level_values("ticker").unique():
            try:
                ticker_data = df.xs(ticker, level="ticker")
                last_date = ticker_data.index.max()
                if isinstance(last_date, str):
                    last_date = pd.Timestamp(last_date)
                gap_days = (as_of_ts - last_date).days

                if gap_days > 20:  # > 1 trading month gap
                    terminated.append({
                        "ticker": ticker,
                        "last_date": str(last_date.date()),
                        "gap_days": gap_days,
                    })
            except Exception:
                pass

        if terminated:
            for t in terminated:
                issue = QualityIssue(
                    issue_id=self._make_id(IssueType.SURVIVORSHIP, ticker=t["ticker"]),
                    issue_type=IssueType.SURVIVORSHIP,
                    severity=self._severity(CheckSeverity.WARNING),
                    dataset=report.dataset_name,
                    column=None,
                    ticker=t["ticker"],
                    date_range=(t["last_date"], as_of),
                    n_affected=t["gap_days"],
                    description=f"{t['ticker']} data ends {t['gap_days']} days before as-of date "
                                f"({t['last_date']}). Potential unrecorded delisting or data gap.",
                    action_taken=RemediationAction.FLAG_ONLY,
                    metadata=t,
                )
                report.add_issue(issue)
                report.n_survivorship_flags += 1
            report.checks_failed += 1
        else:
            report.checks_passed += 1

    def _check_short_history(self, df: pd.DataFrame, report: QualityReport):
        """Flag stocks with less than min_history_days of data (IPO effect)."""
        short_history = []
        for ticker in df.index.get_level_values("ticker").unique():
            try:
                n_days = len(df.xs(ticker, level="ticker"))
                if n_days < self.min_history_days:
                    short_history.append((ticker, n_days))
            except Exception:
                pass

        if short_history:
            for ticker, n_days in short_history:
                issue = QualityIssue(
                    issue_id=self._make_id(IssueType.BACKFILL_BIAS, ticker=ticker),
                    issue_type=IssueType.BACKFILL_BIAS,
                    severity=CheckSeverity.INFO,
                    dataset=report.dataset_name,
                    column=None,
                    ticker=ticker,
                    date_range=None,
                    n_affected=n_days,
                    description=f"{ticker} has only {n_days} days of data "
                                f"(< {self.min_history_days}). IPO effect risk.",
                    action_taken=RemediationAction.FLAG_ONLY,
                    metadata={"n_days": n_days, "min_required": self.min_history_days},
                )
                report.add_issue(issue)
        report.checks_passed += 1

    def _check_backfill_patterns(self, df: pd.DataFrame, report: QualityReport):
        """
        Detect suspicious data backfilling:
        - Fundamentals data where all quarters show the same value (restated backfill)
        - Price data with identical values for extended period
        """
        for col in df.select_dtypes(include=[np.number]).columns:
            if not col.startswith("f_"):  # Only check fundamental columns
                continue
            # If a fundamental column has < 5 unique values for any ticker,
            # it might be backfilled constant data
            for ticker in df.index.get_level_values("ticker").unique()[:5]:
                try:
                    series = df.xs(ticker, level="ticker")[col].dropna()
                    if len(series) > 20 and series.nunique() < 3:
                        issue = QualityIssue(
                            issue_id=self._make_id(IssueType.BACKFILL_BIAS, col, ticker),
                            issue_type=IssueType.BACKFILL_BIAS,
                            severity=CheckSeverity.WARNING,
                            dataset=report.dataset_name,
                            column=col,
                            ticker=ticker,
                            date_range=None,
                            n_affected=len(series),
                            description=f"{ticker}.{col}: only {series.nunique()} unique values "
                                        "over extended period — possible backfill bias.",
                            action_taken=RemediationAction.FLAG_ONLY,
                        )
                        report.add_issue(issue)
                except Exception:
                    pass
        report.checks_passed += 1

    def _check_universe_completeness(
        self,
        df: pd.DataFrame,
        tickers: List[str],
        report: QualityReport,
    ):
        """Check for gaps in universe coverage at each date."""
        date_ticker_counts = df.groupby(level="date").size()
        median_count = date_ticker_counts.median()
        low_coverage_dates = date_ticker_counts[
            date_ticker_counts < 0.7 * median_count
        ]

        if not low_coverage_dates.empty:
            issue = QualityIssue(
                issue_id=self._make_id(IssueType.SURVIVORSHIP),
                issue_type=IssueType.SURVIVORSHIP,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column=None,
                ticker=None,
                date_range=(
                    str(low_coverage_dates.index.min()),
                    str(low_coverage_dates.index.max()),
                ),
                n_affected=len(low_coverage_dates),
                description=f"{len(low_coverage_dates)} dates have <70% of expected tickers "
                            f"(median={median_count:.0f}). Universe may be incomplete.",
                action_taken=RemediationAction.FLAG_ONLY,
                metadata={"low_coverage_dates": len(low_coverage_dates)},
            )
            report.add_issue(issue)
            report.checks_failed += 1
        else:
            report.checks_passed += 1


# ─────────────────────────────────────────────────────────────────────────────
# Survival Bias Remover
# ─────────────────────────────────────────────────────────────────────────────

class SurvivalBiasRemover(QualityCheckerBase):
    """
    Removes / corrects survival bias from datasets.

    Actions:
      1. Apply delisting returns to final observation of delisted stocks
      2. Mask future data for stocks delisted before analysis date
      3. Add is_active / delist_flag columns for downstream use
      4. Remove IPO stocks from look-ahead-biased index membership
      5. Trim excessively short-history stocks from cross-section
    """

    CHECKER_NAME = "survival_bias_remover"

    # Standard delisting return by type (Shumway 1997)
    DEFAULT_DELIST_RETURNS = {
        "BANKRUPTCY":   -1.000,
        "LIQUIDATION":  -1.000,
        "VIOLATION":    -0.300,   # NYSE/NASDAQ listing violation
        "VOLUNTARY":    -0.015,   # Voluntary delist (usually goes private at premium)
        "MERGER":       +0.025,   # Merger premium
        "REVERSE_MERGE":-0.500,
        "UNKNOWN":      -0.300,   # Conservative assumption
    }

    def __init__(
        self,
        delist_db: Optional[DelistingDatabase] = None,
        apply_delist_returns: bool = True,
        remove_post_delist: bool = True,
        min_history_days: int = 63,
        add_status_flags: bool = True,
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.delist_db = delist_db or DelistingDatabase()
        self.apply_delist_returns = apply_delist_returns
        self.remove_post_delist = remove_post_delist
        self.min_history_days = min_history_days
        self.add_status_flags = add_status_flags

    def check(
        self,
        df: pd.DataFrame,
        report: QualityReport,
    ) -> pd.DataFrame:
        """Apply all survival bias corrections. Returns corrected DataFrame."""
        if df.empty:
            return df

        df = df.copy()
        is_multiindex = isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names

        if not is_multiindex:
            logger.warning("SurvivalBiasRemover: expected MultiIndex (date, ticker)")
            return df

        report.n_tickers_input = df.index.get_level_values("ticker").nunique()
        report.n_rows_input = len(df)

        # ── Step 1: Add active/delist status flags ─────────────────────────────
        if self.add_status_flags:
            df = self._add_status_flags(df, report)

        # ── Step 2: Apply delisting returns ───────────────────────────────────
        if self.apply_delist_returns:
            df = self._apply_delisting_returns(df, report)

        # ── Step 3: Remove post-delist data ────────────────────────────────────
        if self.remove_post_delist:
            df = self._remove_post_delist_rows(df, report)

        # ── Step 4: Remove severely short-history stocks ───────────────────────
        df = self._remove_short_history(df, report)

        report.n_rows_output    = len(df)
        report.n_tickers_output = df.index.get_level_values("ticker").nunique()
        report.n_rows_dropped   = report.n_rows_input - report.n_rows_output
        report.survival_bias_removed = True

        logger.info(
            f"Survival bias removal: {report.n_tickers_input} → {report.n_tickers_output} tickers, "
            f"{report.n_rows_input} → {report.n_rows_output} rows"
        )
        return df

    def _add_status_flags(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Add is_active, delist_flag, delist_type columns."""
        delisted_tickers = self.delist_db.get_all_tickers()
        tickers = df.index.get_level_values("ticker").unique()

        # Mark known-delisted stocks
        delist_flags = {}
        for ticker in tickers:
            if ticker in delisted_tickers:
                delist_info = self.delist_db.get_delist_return(ticker)
                delist_flags[ticker] = True
                report.n_delisted_removed += 1

        # Vectorized assignment
        ticker_level = df.index.get_level_values("ticker")
        df["is_active"]   = ~ticker_level.isin(delist_flags.keys())
        df["delist_flag"] = ticker_level.isin(delist_flags.keys())

        logger.debug(f"Status flags added: {len(delist_flags)} delisted tickers flagged")
        return df

    def _apply_delisting_returns(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """
        Apply Shumway (1997) delisting returns to the final observation
        of each delisted stock.
        """
        delisted_tickers = self.delist_db.get_all_tickers()
        tickers_in_data  = set(df.index.get_level_values("ticker").unique())
        to_process = delisted_tickers & tickers_in_data

        if not to_process:
            return df

        result_parts = []
        for ticker, group in df.groupby(level="ticker"):
            grp = group.droplevel("ticker").copy()

            if ticker in to_process and "returns_1d" in grp.columns:
                delist_ret = self.delist_db.get_delist_return(ticker)

                # Estimate delist type from DB for return assumption
                if delist_ret is None:
                    delist_ret = self.DEFAULT_DELIST_RETURNS["UNKNOWN"]

                # Apply to the LAST row only
                last_idx = grp.index[-1]
                grp.loc[last_idx, "returns_1d"]  = delist_ret
                grp.loc[last_idx, "log_returns"]  = np.log(1 + delist_ret) if delist_ret > -1 else -10.0
                if "close" in grp.columns:
                    prev_close = grp["close"].iloc[-2] if len(grp) > 1 else grp["close"].iloc[-1]
                    grp.loc[last_idx, "close"] = prev_close * (1 + delist_ret)

                grp["delist_return_applied"] = False
                grp.loc[last_idx, "delist_return_applied"] = True

                issue = QualityIssue(
                    issue_id=self._make_id(IssueType.DELISTED_STOCK, ticker=ticker),
                    issue_type=IssueType.DELISTED_STOCK,
                    severity=CheckSeverity.INFO,
                    dataset=report.dataset_name,
                    column="returns_1d",
                    ticker=ticker,
                    date_range=(str(last_idx), str(last_idx)),
                    n_affected=1,
                    description=f"Applied delisting return {delist_ret:.1%} to {ticker} on {last_idx}",
                    action_taken=RemediationAction.MARK_DELISTED,
                    metadata={"delist_return": delist_ret},
                )
                report.add_issue(issue)

            grp["ticker"] = ticker
            result_parts.append(grp)

        combined = pd.concat(result_parts)
        return combined.reset_index().set_index(["date", "ticker"]).sort_index()

    def _remove_post_delist_rows(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """
        Remove rows for dates AFTER a stock's delisting date.
        Prevents look-ahead contamination in backtesting.
        """
        delisted_tickers = self.delist_db.get_all_tickers()

        with duckdb.connect(str(self.delist_db.db_path)) as con:
            delist_dates = con.execute(
                "SELECT ticker, MIN(delist_date) as delist_date FROM delistings GROUP BY ticker"
            ).fetchdf()

        if delist_dates.empty:
            return df

        delist_map = dict(zip(delist_dates["ticker"], delist_dates["delist_date"]))

        # Build mask for rows to keep
        tickers = df.index.get_level_values("ticker")
        dates   = pd.to_datetime(df.index.get_level_values("date"))
        keep_mask = pd.Series(True, index=df.index)

        for ticker, delist_date in delist_map.items():
            if ticker not in df.index.get_level_values("ticker"):
                continue
            delist_ts = pd.Timestamp(delist_date)
            ticker_mask = (tickers == ticker) & (dates > delist_ts)
            n_removed = ticker_mask.sum()
            if n_removed > 0:
                keep_mask = keep_mask & ~ticker_mask
                logger.debug(f"Removed {n_removed} post-delist rows for {ticker}")

        n_removed_total = (~keep_mask).sum()
        if n_removed_total > 0:
            logger.info(f"Removed {n_removed_total} post-delist rows")
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.DELISTED_STOCK),
                issue_type=IssueType.DELISTED_STOCK,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column=None, ticker=None,
                date_range=None,
                n_affected=int(n_removed_total),
                description=f"Removed {n_removed_total} rows with data after delisting date",
                action_taken=RemediationAction.DROP_ROW,
            ))

        return df[keep_mask]

    def _remove_short_history(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Remove tickers with fewer than min_history_days from the dataset."""
        counts = df.groupby(level="ticker").size()
        valid_tickers = counts[counts >= self.min_history_days].index
        removed = set(counts.index) - set(valid_tickers)

        if removed:
            logger.info(f"Removed {len(removed)} tickers with < {self.min_history_days} days history: {removed}")
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.BACKFILL_BIAS),
                issue_type=IssueType.BACKFILL_BIAS,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column=None, ticker=None,
                date_range=None,
                n_affected=len(removed),
                description=f"Removed {len(removed)} tickers with < {self.min_history_days} days history",
                action_taken=RemediationAction.DROP_ROW,
                metadata={"removed_tickers": list(removed)},
            ))
            df = df[df.index.get_level_values("ticker").isin(valid_tickers)]

        return df


# ─────────────────────────────────────────────────────────────────────────────
# Index Reconstitution Tracker
# ─────────────────────────────────────────────────────────────────────────────

class IndexReconstitutionTracker:
    """
    Tracks historical index membership to avoid look-ahead bias
    from using today's index composition for historical backtests.

    Problem:
        S&P 500 rebalances quarterly. Stocks that were in the index
        3 years ago may not be in today's index (and vice versa).
        Using today's SP500 constituents for a 3-year backtest
        introduces severe survivorship bias.

    Solution:
        Store historical membership snapshots. When constructing
        a universe for date T, use only the membership as of date T.
    """

    DB_PATH = DATA_DIR / "index_membership.duckdb"

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or self.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS index_events (
                    event_date      DATE NOT NULL,
                    index_name      VARCHAR NOT NULL,
                    ticker          VARCHAR NOT NULL,
                    action          VARCHAR NOT NULL,  -- 'ADD' | 'REMOVE'
                    reason          VARCHAR,
                    source          VARCHAR DEFAULT 'manual',
                    PRIMARY KEY (event_date, index_name, ticker, action)
                )
            """)
            con.execute("""
                CREATE TABLE IF NOT EXISTS index_snapshots (
                    snapshot_date   DATE NOT NULL,
                    index_name      VARCHAR NOT NULL,
                    ticker          VARCHAR NOT NULL,
                    PRIMARY KEY (snapshot_date, index_name, ticker)
                )
            """)

    def add_event(
        self,
        event_date: str,
        index_name: str,
        ticker: str,
        action: str,  # 'ADD' | 'REMOVE'
        reason: str = "",
    ):
        """Record an index addition or removal event."""
        with duckdb.connect(str(self.db_path)) as con:
            con.execute("""
                INSERT OR REPLACE INTO index_events VALUES (?, ?, ?, ?, ?, 'manual')
            """, [event_date, index_name.upper(), ticker.upper(), action.upper(), reason])

    def load_events_csv(self, csv_path: str, index_name: str = "SP500"):
        """Load index events from CSV: date, ticker, action, reason."""
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.lower()
        for _, row in df.iterrows():
            self.add_event(
                event_date=str(row["date"]),
                index_name=index_name,
                ticker=str(row["ticker"]).upper(),
                action=str(row.get("action", "ADD")).upper(),
                reason=str(row.get("reason", "")),
            )
        logger.info(f"Loaded {len(df)} index events for {index_name}")

    def get_members_as_of(
        self, index_name: str, as_of_date: str
    ) -> List[str]:
        """
        Return the index members as of a specific historical date.
        This is the CORRECT way to get historical universe.
        """
        with duckdb.connect(str(self.db_path)) as con:
            # Get all tickers ever added before as_of_date
            added = con.execute("""
                SELECT DISTINCT ticker FROM index_events
                WHERE index_name = ?
                  AND action = 'ADD'
                  AND event_date <= ?
            """, [index_name.upper(), as_of_date]).fetchdf()

            if added.empty:
                return []

            # Remove tickers that were removed before as_of_date
            removed = con.execute("""
                SELECT DISTINCT ticker FROM index_events
                WHERE index_name = ?
                  AND action = 'REMOVE'
                  AND event_date <= ?
            """, [index_name.upper(), as_of_date]).fetchdf()

        added_set   = set(added["ticker"].tolist())
        removed_set = set(removed["ticker"].tolist()) if not removed.empty else set()
        return sorted(added_set - removed_set)

    def filter_universe_for_date(
        self,
        df: pd.DataFrame,
        index_name: str,
    ) -> pd.DataFrame:
        """
        Filter a MultiIndex (date, ticker) DataFrame to only include
        tickers that were index members AT THAT DATE.

        This properly removes look-ahead bias from index rebalancing.
        """
        if not isinstance(df.index, pd.MultiIndex):
            return df

        result_parts = []
        for date, group in df.groupby(level="date"):
            date_str = str(date)[:10]
            members = self.get_members_as_of(index_name, date_str)
            if not members:
                result_parts.append(group)
                continue
            valid_tickers = group.index.get_level_values("ticker").isin(members)
            result_parts.append(group[valid_tickers])

        if not result_parts:
            return df

        return pd.concat(result_parts)
EOF_QUANT_AGENT_FILE

# ── data_quality/missing_outlier/__init__.py ────────────────────
cat > data_quality/missing_outlier/__init__.py << 'HEREDOC'
HEREDOC

# ── data_quality/missing_outlier/handler.py ─────────────────────
cat > data_quality/missing_outlier/handler.py << 'EOF_QUANT_AGENT_FILE'
"""
Missing Data & Outlier Handler
==============================
Detects, diagnoses, and remediates data quality issues in financial time series.

Missing Data Strategies:
  - Forward fill (appropriate for prices during holidays)
  - Linear interpolation (appropriate for macro series)
  - Rolling median imputation (robust to outliers)
  - KNN / MICE model-based imputation (heavy, optional)
  - Column-wise / row-wise drop thresholds

Outlier Detection Methods:
  1. Z-score  (μ ± n·σ) — fast, sensitive to distribution
  2. IQR      (1.5× / 3× fence) — robust, standard box-plot
  3. MAD      (Median Absolute Deviation) — very robust
  4. Isolation Forest — multivariate, captures joint outliers
  5. Price-specific: OHLC consistency, zero/neg prices, extreme returns
  6. Volume-specific: zero volume on trading days, extreme volume spikes

Remediation:
  - Clip to bounds (winsorize)
  - Replace with rolling median
  - Flag and keep (for downstream decision)
  - Drop row
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from data_quality.base import (
    QualityCheckerBase, QualityReport, QualityIssue,
    IssueType, CheckSeverity, RemediationAction,
)


# ─────────────────────────────────────────────────────────────────────────────
# Missing Data Handler
# ─────────────────────────────────────────────────────────────────────────────

class MissingDataHandler(QualityCheckerBase):
    """
    Comprehensive missing data detection and remediation.

    Per-column strategies are configurable. Defaults are sensible
    for financial OHLCV + fundamental data.
    """

    CHECKER_NAME = "missing_data"

    # Default fill strategy per column type
    COLUMN_STRATEGIES: Dict[str, str] = {
        # Price data: forward fill (prices don't change over weekends)
        "open":      "ffill_5",
        "high":      "ffill_5",
        "low":       "ffill_5",
        "close":     "ffill_5",
        "adj_close": "ffill_5",
        "volume":    "zero",          # No volume on non-trading days

        # Returns: derived from close, should not be filled
        "returns_1d":  "zero",
        "log_returns": "zero",

        # Macro: quarterly/monthly releases, heavy forward fill OK
        "gdp":       "ffill_63",
        "unrate":    "ffill_21",
        "cpiaucsl":  "ffill_21",

        # Fundamentals: annual/quarterly, long forward fill
        "pe_trailing":  "ffill_252",
        "pb_ratio":     "ffill_252",
        "ev_ebitda":    "ffill_252",
        "roe":          "ffill_252",
        "debt_to_equity":"ffill_252",

        # Default for unspecified columns
        "__default__": "ffill_5",
    }

    def __init__(
        self,
        column_strategies: Optional[Dict[str, str]] = None,
        max_ffill_days: int = 5,
        max_null_pct_row: float = 0.80,    # Drop row if >80% columns null
        max_null_pct_col: float = 0.40,    # Drop column if >40% rows null
        report_only: bool = False,          # True = detect only, don't fix
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.strategies = {**self.COLUMN_STRATEGIES, **(column_strategies or {})}
        self.max_ffill_days   = max_ffill_days
        self.max_null_pct_row = max_null_pct_row
        self.max_null_pct_col = max_null_pct_col
        self.report_only      = report_only

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        """Run missing data checks and apply remediation."""
        if df.empty:
            return df

        df = df.copy()
        report.n_nulls_before = int(df.isna().sum().sum())
        report.checks_run += 4

        # Step 1: Drop all-null columns
        df = self._handle_allnull_columns(df, report)

        # Step 2: Drop rows with excessive nulls
        df = self._handle_allnull_rows(df, report)

        # Step 3: Detect stale data
        self._detect_stale_data(df, report)

        # Step 4: Apply fill strategies per column
        if not self.report_only:
            df = self._apply_fill_strategies(df, report)

        report.n_nulls_after = int(df.isna().sum().sum())
        null_reduction = report.n_nulls_before - report.n_nulls_after
        logger.info(
            f"Missing data: {report.n_nulls_before:,} → {report.n_nulls_after:,} nulls "
            f"({null_reduction:,} filled)"
        )
        return df

    def _handle_allnull_columns(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        null_pct = df.isna().mean()
        to_drop  = null_pct[null_pct >= self.max_null_pct_col].index.tolist()
        # Never drop core price columns
        protected = {"close", "high", "low", "open", "volume", "ticker", "date"}
        to_drop   = [c for c in to_drop if c not in protected]

        if to_drop:
            logger.warning(f"Dropping {len(to_drop)} high-null columns: {to_drop[:10]}")
            for col in to_drop:
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.ALL_NULL_COL, col),
                    issue_type=IssueType.ALL_NULL_COL,
                    severity=CheckSeverity.WARNING,
                    dataset=report.dataset_name,
                    column=col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(df[col].isna().sum()),
                    description=f"Column '{col}' is {null_pct[col]:.0%} null — dropped",
                    action_taken=RemediationAction.DROP_COLUMN,
                    metadata={"null_pct": float(null_pct[col])},
                ))
            df = df.drop(columns=to_drop)
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _handle_allnull_rows(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            report.checks_passed += 1
            return df

        null_row_pct = df[numeric_cols].isna().mean(axis=1)
        to_drop      = null_row_pct[null_row_pct >= self.max_null_pct_row].index

        if len(to_drop) > 0:
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.NULL_VALUE),
                issue_type=IssueType.NULL_VALUE,
                severity=CheckSeverity.WARNING,
                dataset=report.dataset_name,
                column=None,
                ticker=None,
                date_range=None,
                n_affected=len(to_drop),
                description=f"Dropped {len(to_drop)} rows with >{self.max_null_pct_row:.0%} null columns",
                action_taken=RemediationAction.DROP_ROW,
            ))
            df = df.drop(index=to_drop)
            report.n_rows_dropped += len(to_drop)
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _detect_stale_data(self, df: pd.DataFrame, report: QualityReport):
        """Detect repeated identical values (stale feed indicator)."""
        for col in ["close", "volume"]:
            if col not in df.columns:
                continue

            series = df[col]
            # Count consecutive identical values
            unchanged = (series == series.shift(1))
            runs = unchanged.rolling(5).sum()
            stale_count = (runs >= 4).sum()

            if stale_count > 0:
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.STALE_DATA, col),
                    issue_type=IssueType.STALE_DATA,
                    severity=CheckSeverity.WARNING,
                    dataset=report.dataset_name,
                    column=col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(stale_count),
                    description=f"Column '{col}': {stale_count} instances of 5+ consecutive identical values",
                    action_taken=RemediationAction.FLAG_ONLY,
                ))

        report.checks_passed += 1

    def _apply_fill_strategies(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Apply per-column fill strategies to handle missing values."""
        for col in df.select_dtypes(include=[np.number]).columns:
            strategy = self.strategies.get(col, self.strategies["__default__"])
            n_null_before = df[col].isna().sum()
            if n_null_before == 0:
                continue

            df[col] = self._apply_strategy(df[col], strategy)

            n_null_after = df[col].isna().sum()
            n_filled = n_null_before - n_null_after
            if n_filled > 0:
                logger.debug(f"  {col}: filled {n_filled} nulls using '{strategy}'")

        report.checks_passed += 1
        return df

    def _apply_strategy(self, series: pd.Series, strategy: str) -> pd.Series:
        """Apply a named fill strategy to a Series."""
        if strategy == "zero":
            return series.fillna(0)

        elif strategy.startswith("ffill"):
            limit = int(strategy.split("_")[1]) if "_" in strategy else self.max_ffill_days
            return series.ffill(limit=limit)

        elif strategy == "interpolate":
            return series.interpolate(method="linear", limit=10)

        elif strategy == "rolling_median":
            rolling_med = series.rolling(window=21, min_periods=5).median()
            return series.fillna(rolling_med)

        elif strategy == "drop":
            return series  # Handled at row level

        else:
            return series.ffill(limit=self.max_ffill_days)

    # ── Static Utilities ───────────────────────────────────────────────────────

    @staticmethod
    def null_summary(df: pd.DataFrame) -> pd.DataFrame:
        """Return a summary DataFrame of null statistics per column."""
        n = len(df)
        null_counts = df.isna().sum()
        null_pcts   = null_counts / n
        first_valid = {c: df[c].first_valid_index() for c in df.columns}
        last_valid  = {c: df[c].last_valid_index()  for c in df.columns}
        return pd.DataFrame({
            "null_count": null_counts,
            "null_pct":   null_pcts,
            "first_valid": first_valid,
            "last_valid":  last_valid,
        }).sort_values("null_pct", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Outlier Detector
# ─────────────────────────────────────────────────────────────────────────────

class OutlierDetector(QualityCheckerBase):
    """
    Multi-method outlier detection for financial time series.

    Methods available:
        zscore    : Standard deviation based (fast, parametric)
        iqr       : Interquartile range (robust, non-parametric)
        mad       : Median absolute deviation (most robust)
        price     : Price-specific checks (OHLC, zero, negative)
        returns   : Return-specific checks (extreme daily moves)
        volume    : Volume-specific checks
    """

    CHECKER_NAME = "outlier_detector"

    # Maximum "plausible" single-day returns by asset class
    MAX_DAILY_RETURN = {
        "equity": 0.50,     # ±50% single day (circuit breakers exist)
        "etf":    0.30,
        "macro":  0.20,
        "default":0.50,
    }

    def __init__(
        self,
        methods: List[str] = None,
        zscore_threshold: float = 5.0,
        iqr_multiplier: float = 3.0,
        mad_threshold: float = 5.0,
        max_return: float = 0.50,
        rolling_window: int = 63,
        strict: bool = False,
    ):
        super().__init__(strict=strict)
        self.methods           = methods or ["zscore", "iqr", "mad", "price", "returns", "volume"]
        self.zscore_threshold  = zscore_threshold
        self.iqr_multiplier    = iqr_multiplier
        self.mad_threshold     = mad_threshold
        self.max_return        = max_return
        self.rolling_window    = rolling_window

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        """Detect outliers. Returns DataFrame with outlier flags added."""
        if df.empty:
            return df

        df = df.copy()
        report.checks_run += len(self.methods)

        if "price" in self.methods:
            df = self._check_price_validity(df, report)

        if "returns" in self.methods:
            df = self._check_extreme_returns(df, report)

        if "volume" in self.methods:
            df = self._check_volume_anomalies(df, report)

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stat_cols = [c for c in numeric_cols
                     if c not in {"open","high","low","close","volume","adj_close"}
                     and not c.startswith("_")]

        if "zscore" in self.methods:
            df = self._flag_zscore_outliers(df, stat_cols, report)

        if "iqr" in self.methods:
            df = self._flag_iqr_outliers(df, stat_cols, report)

        if "mad" in self.methods:
            df = self._flag_mad_outliers(df, stat_cols, report)

        return df

    def _check_price_validity(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Check OHLC logical consistency, zero and negative prices."""
        issues_found = 0

        for price_col in ["open", "high", "low", "close", "adj_close"]:
            if price_col not in df.columns:
                continue

            series = df[price_col]

            # Zero prices
            zero_mask = series == 0
            n_zero    = zero_mask.sum()
            if n_zero > 0:
                df.loc[zero_mask, price_col] = np.nan
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.ZERO_PRICE, price_col),
                    issue_type=IssueType.ZERO_PRICE,
                    severity=CheckSeverity.ERROR,
                    dataset=report.dataset_name,
                    column=price_col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(n_zero),
                    description=f"'{price_col}': {n_zero} zero prices → set to NaN",
                    action_taken=RemediationAction.DROP_ROW,
                ))
                issues_found += n_zero

            # Negative prices
            neg_mask = series < 0
            n_neg    = neg_mask.sum()
            if n_neg > 0:
                df.loc[neg_mask, price_col] = np.nan
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.NEG_PRICE, price_col),
                    issue_type=IssueType.NEG_PRICE,
                    severity=CheckSeverity.FATAL,
                    dataset=report.dataset_name,
                    column=price_col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(n_neg),
                    description=f"'{price_col}': {n_neg} negative prices → set to NaN",
                    action_taken=RemediationAction.DROP_ROW,
                ))
                report.passed = False  # Negative prices are always a fatal error
                issues_found += n_neg

        # OHLC consistency: High ≥ Low, High ≥ Close, Low ≤ Close
        if all(c in df.columns for c in ["high", "low", "close", "open"]):
            invalid = (
                (df["high"] < df["low"]) |
                (df["high"] < df["close"]) |
                (df["low"]  > df["close"])
            )
            n_invalid = invalid.sum()
            if n_invalid > 0:
                df.loc[invalid, ["high", "low", "open", "close"]] = np.nan
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.OHLC_INVALID),
                    issue_type=IssueType.OHLC_INVALID,
                    severity=CheckSeverity.ERROR,
                    dataset=report.dataset_name,
                    column="ohlc",
                    ticker=None,
                    date_range=None,
                    n_affected=int(n_invalid),
                    description=f"{n_invalid} OHLC violations (High<Low or Price inconsistency) → nulled",
                    action_taken=RemediationAction.DROP_ROW,
                ))
                issues_found += n_invalid

        report.n_outliers_fixed += issues_found
        if issues_found > 0:
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _check_extreme_returns(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Detect and handle extreme single-period returns."""
        ret_cols = [c for c in df.columns
                    if "return" in c.lower() or "ret" in c.lower()]

        for col in ret_cols:
            if col not in df.columns:
                continue

            series = df[col].dropna()
            if series.empty:
                continue

            # Use rolling z-score to detect outliers relative to recent history
            roll_mean = df[col].rolling(self.rolling_window, min_periods=10).mean()
            roll_std  = df[col].rolling(self.rolling_window, min_periods=10).std()
            z_scores  = (df[col] - roll_mean) / (roll_std + 1e-10)

            extreme   = z_scores.abs() > self.zscore_threshold
            n_extreme = extreme.sum()

            # Also check absolute threshold
            abs_extreme = df[col].abs() > self.max_return
            n_abs_extreme = abs_extreme.sum()

            total_extreme = (extreme | abs_extreme).sum()
            if total_extreme > 0:
                # Clip to ±max_return
                df[col] = df[col].clip(-self.max_return, self.max_return)
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.EXTREME_RETURN, col),
                    issue_type=IssueType.EXTREME_RETURN,
                    severity=CheckSeverity.WARNING,
                    dataset=report.dataset_name,
                    column=col,
                    ticker=None,
                    date_range=None,
                    n_affected=int(total_extreme),
                    description=(
                        f"'{col}': {total_extreme} extreme returns "
                        f"({n_extreme} z-score outliers, {n_abs_extreme} >±{self.max_return:.0%}) "
                        f"→ clipped to ±{self.max_return:.0%}"
                    ),
                    action_taken=RemediationAction.CLIP,
                    metadata={
                        "zscore_outliers": int(n_extreme),
                        "abs_outliers": int(n_abs_extreme),
                        "clip_bound": self.max_return,
                    },
                ))
                report.n_outliers_fixed += int(total_extreme)

        report.checks_passed += 1
        return df

    def _check_volume_anomalies(
        self, df: pd.DataFrame, report: QualityReport
    ) -> pd.DataFrame:
        """Detect volume anomalies: zero trading volume, extreme volume spikes."""
        if "volume" not in df.columns:
            report.checks_passed += 1
            return df

        vol = df["volume"]

        # Zero volume on what should be trading days
        zero_vol = (vol == 0) & (df.get("close", pd.Series(1, index=df.index)) > 0)
        n_zero   = zero_vol.sum()
        if n_zero > 0:
            df.loc[zero_vol, "volume"] = np.nan
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.VOLUME_ANOMALY, "volume"),
                issue_type=IssueType.VOLUME_ANOMALY,
                severity=CheckSeverity.WARNING,
                dataset=report.dataset_name,
                column="volume",
                ticker=None,
                date_range=None,
                n_affected=int(n_zero),
                description=f"Volume: {n_zero} zero-volume days on trading days → set to NaN",
                action_taken=RemediationAction.FLAG_ONLY,
            ))

        # Volume spikes: rolling z-score
        vol_nonzero = vol.replace(0, np.nan)
        roll_mean   = vol_nonzero.rolling(21).mean()
        roll_std    = vol_nonzero.rolling(21).std()
        vol_z       = (vol_nonzero - roll_mean) / (roll_std + 1e-10)
        spikes      = vol_z.abs() > 6.0  # >6σ volume spike
        n_spikes    = spikes.sum()

        if n_spikes > 0:
            # Flag but don't remove — volume spikes can be real
            df["volume_spike_flag"] = spikes.astype(np.int8)
            report.add_issue(QualityIssue(
                issue_id=self._make_id(IssueType.VOLUME_ANOMALY, "volume_spike"),
                issue_type=IssueType.VOLUME_ANOMALY,
                severity=CheckSeverity.INFO,
                dataset=report.dataset_name,
                column="volume",
                ticker=None,
                date_range=None,
                n_affected=int(n_spikes),
                description=f"Volume: {n_spikes} extreme volume spikes (>6σ) → flagged",
                action_taken=RemediationAction.FLAG_ONLY,
            ))

        report.checks_passed += 1
        return df

    def _flag_zscore_outliers(
        self,
        df: pd.DataFrame,
        cols: List[str],
        report: QualityReport,
    ) -> pd.DataFrame:
        """Rolling Z-score outlier detection."""
        total_flagged = 0
        for col in cols[:20]:  # Cap to avoid performance hit
            if col not in df.columns:
                continue
            series  = df[col]
            z       = (series - series.rolling(self.rolling_window, min_periods=20).mean()) / \
                      (series.rolling(self.rolling_window, min_periods=20).std() + 1e-10)
            outlier = z.abs() > self.zscore_threshold
            n_out   = outlier.sum()
            if n_out > 0:
                df.loc[outlier, col] = np.nan
                df[f"{col}_zscore_outlier"] = outlier.astype(np.int8)
                total_flagged += n_out

        if total_flagged > 0:
            report.n_outliers_fixed += total_flagged
            report.checks_failed    += 1
        else:
            report.checks_passed    += 1

        return df

    def _flag_iqr_outliers(
        self, df: pd.DataFrame, cols: List[str], report: QualityReport
    ) -> pd.DataFrame:
        """IQR-based outlier detection (global over full series)."""
        total_flagged = 0
        for col in cols[:20]:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr    = q3 - q1
            lower  = q1 - self.iqr_multiplier * iqr
            upper  = q3 + self.iqr_multiplier * iqr
            outlier = (df[col] < lower) | (df[col] > upper)
            n_out   = outlier.sum()

            if n_out > len(df) * 0.05:  # >5% of data is "outlier" → suspicious threshold
                continue
            if n_out > 0:
                df.loc[outlier, col] = df[col].clip(lower, upper)
                total_flagged += n_out

        if total_flagged > 0:
            report.n_outliers_fixed += total_flagged
        report.checks_passed += 1
        return df

    def _flag_mad_outliers(
        self, df: pd.DataFrame, cols: List[str], report: QualityReport
    ) -> pd.DataFrame:
        """
        Median Absolute Deviation — most robust outlier method.
        Modified z-score: 0.6745*(x - median) / MAD > threshold
        """
        total_flagged = 0
        for col in cols[:20]:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            median = series.median()
            mad    = (series - median).abs().median()
            if mad < 1e-10:
                continue
            mod_z   = 0.6745 * (df[col] - median) / mad
            outlier = mod_z.abs() > self.mad_threshold
            n_out   = outlier.sum()

            if n_out > 0 and n_out < len(df) * 0.03:
                df.loc[outlier, col] = np.nan
                total_flagged += n_out

        if total_flagged > 0:
            report.n_outliers_fixed += total_flagged
        report.checks_passed += 1
        return df


# ─────────────────────────────────────────────────────────────────────────────
# Gap Detector
# ─────────────────────────────────────────────────────────────────────────────

class GapDetector(QualityCheckerBase):
    """
    Detects gaps in time series (missing trading days).
    Distinguishes between expected gaps (weekends, holidays)
    and unexpected gaps (data feed issues).
    """

    CHECKER_NAME = "gap_detector"

    # US market holidays (approximate — major ones)
    US_MARKET_HOLIDAYS = {
        # 2023
        "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07",
        "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
        "2023-11-23", "2023-12-25",
        # 2024
        "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29",
        "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
        "2024-11-28", "2024-12-25",
        # 2025
        "2025-01-01", "2025-01-20", "2025-02-17", "2025-04-18",
        "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
        "2025-11-27", "2025-12-25",
    }

    def __init__(self, max_gap_days: int = 5, strict: bool = False):
        super().__init__(strict=strict)
        self.max_gap_days = max_gap_days
        self.holidays = {pd.Timestamp(h) for h in self.US_MARKET_HOLIDAYS}

    def check(self, df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
        """Detect and report gaps in the time series."""
        if df.empty:
            return df

        report.checks_run += 1
        dates = pd.to_datetime(df.index.get_level_values("date") if isinstance(df.index, pd.MultiIndex)
                                else df.index)
        dates = dates.drop_duplicates().sort_values()

        gaps = self._find_gaps(dates)

        if gaps:
            for gap_start, gap_end, gap_days in gaps:
                report.add_issue(QualityIssue(
                    issue_id=self._make_id(IssueType.GAP_IN_SERIES),
                    issue_type=IssueType.GAP_IN_SERIES,
                    severity=CheckSeverity.WARNING if gap_days <= 10 else CheckSeverity.ERROR,
                    dataset=report.dataset_name,
                    column=None,
                    ticker=None,
                    date_range=(str(gap_start.date()), str(gap_end.date())),
                    n_affected=gap_days,
                    description=f"Gap of {gap_days} trading days from {gap_start.date()} to {gap_end.date()}",
                    action_taken=RemediationAction.FLAG_ONLY,
                ))
            report.checks_failed += 1
        else:
            report.checks_passed += 1

        return df

    def _find_gaps(
        self, dates: pd.DatetimeIndex
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp, int]]:
        """Find unexpected gaps in a sorted date series."""
        gaps = []
        prev = None
        for dt in dates:
            if prev is not None:
                # Count business days in gap
                bdays = pd.bdate_range(prev, dt, freq="B")
                # Subtract known holidays
                trading_days = [d for d in bdays if d not in self.holidays]
                n_trading_gap = len(trading_days) - 1  # -1 because dt itself is present

                if n_trading_gap > self.max_gap_days:
                    gaps.append((prev, dt, n_trading_gap))
            prev = dt
        return gaps
EOF_QUANT_AGENT_FILE

# ── data_quality/versioning/__init__.py ─────────────────────────
cat > data_quality/versioning/__init__.py << 'HEREDOC'
HEREDOC

# ── data_quality/versioning/enhanced_version_manager.py ─────────
cat > data_quality/versioning/enhanced_version_manager.py << 'EOF_QUANT_AGENT_FILE'
"""
Enhanced Data Version Control
==============================
Production-grade versioning for financial datasets.

Extends Phase 2's DataVersionManager with:
  - Immutable Write-Once snapshots (content-addressed storage)
  - Complete data lineage graph (DAG of transformations)
  - Semantic versioning (major.minor.patch)
  - Rollback & point-in-time recovery
  - Schema evolution tracking
  - Data contract validation
  - Automated changelog generation
  - Delta storage (only store changes between versions)
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from loguru import logger

from config.settings import DATA_DIR, VERSIONED_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Data Contract
# ─────────────────────────────────────────────────────────────────────────────

class DataContract:
    """
    Defines expectations for a dataset version.
    Validated on write and read.
    """

    def __init__(
        self,
        required_columns: List[str] = None,
        forbidden_columns: List[str] = None,
        min_rows: int = 0,
        max_null_pct: Dict[str, float] = None,
        column_ranges: Dict[str, Tuple[float, float]] = None,
        index_type: str = None,        # 'datetime', 'multiindex', None
        min_date: str = None,
        max_date: str = None,
    ):
        self.required_columns   = required_columns or []
        self.forbidden_columns  = forbidden_columns or []
        self.min_rows           = min_rows
        self.max_null_pct       = max_null_pct or {}
        self.column_ranges      = column_ranges or {}
        self.index_type         = index_type
        self.min_date           = min_date
        self.max_date           = max_date

    def validate(self, df: pd.DataFrame) -> List[str]:
        """
        Validate DataFrame against contract.
        Returns list of violation messages (empty = passed).
        """
        violations = []

        # Column presence
        missing = set(self.required_columns) - set(df.columns)
        if missing:
            violations.append(f"Missing required columns: {sorted(missing)}")

        forbidden = set(self.forbidden_columns) & set(df.columns)
        if forbidden:
            violations.append(f"Forbidden columns present: {sorted(forbidden)}")

        # Row count
        if len(df) < self.min_rows:
            violations.append(f"Too few rows: {len(df)} < {self.min_rows}")

        # Null thresholds
        for col, max_pct in self.max_null_pct.items():
            if col in df.columns:
                actual_pct = df[col].isna().mean()
                if actual_pct > max_pct:
                    violations.append(
                        f"Column '{col}' null rate {actual_pct:.1%} > {max_pct:.1%}"
                    )

        # Value ranges
        for col, (low, high) in self.column_ranges.items():
            if col in df.columns:
                series = df[col].dropna()
                if (series < low).any() or (series > high).any():
                    violations.append(
                        f"Column '{col}' values outside [{low}, {high}]: "
                        f"min={series.min():.4f}, max={series.max():.4f}"
                    )

        return violations

    def to_dict(self) -> Dict:
        return {
            "required_columns": self.required_columns,
            "forbidden_columns": self.forbidden_columns,
            "min_rows": self.min_rows,
            "max_null_pct": self.max_null_pct,
            "column_ranges": self.column_ranges,
            "index_type": self.index_type,
            "min_date": self.min_date,
            "max_date": self.max_date,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "DataContract":
        return cls(**d)

    @classmethod
    def for_prices(cls) -> "DataContract":
        """Standard contract for OHLCV price data."""
        return cls(
            required_columns=["close", "volume"],
            min_rows=10,
            max_null_pct={"close": 0.01, "volume": 0.05},
            column_ranges={
                "close":  (0.001, 1_000_000),
                "volume": (0, 1e12),
            },
        )

    @classmethod
    def for_features(cls) -> "DataContract":
        """Standard contract for feature matrices."""
        return cls(
            required_columns=["close", "returns_1d"],
            min_rows=100,
            max_null_pct={"returns_1d": 0.10},
        )


# ─────────────────────────────────────────────────────────────────────────────
# Semantic Version
# ─────────────────────────────────────────────────────────────────────────────

class SemanticVersion:
    """Simple semantic versioning (major.minor.patch)."""

    def __init__(self, major: int = 1, minor: int = 0, patch: int = 0):
        self.major = major
        self.minor = minor
        self.patch = patch

    def bump_patch(self) -> "SemanticVersion":
        return SemanticVersion(self.major, self.minor, self.patch + 1)

    def bump_minor(self) -> "SemanticVersion":
        return SemanticVersion(self.major, self.minor + 1, 0)

    def bump_major(self) -> "SemanticVersion":
        return SemanticVersion(self.major + 1, 0, 0)

    def __str__(self) -> str:
        return f"v{self.major}.{self.minor}.{self.patch}"

    def __repr__(self) -> str:
        return self.__str__()

    def __gt__(self, other: "SemanticVersion") -> bool:
        return (self.major, self.minor, self.patch) > (other.major, other.minor, other.patch)

    @classmethod
    def from_str(cls, s: str) -> "SemanticVersion":
        s = s.lstrip("v")
        parts = s.split(".")
        return cls(int(parts[0]), int(parts[1]), int(parts[2]))

    def to_dict(self) -> Dict:
        return {"major": self.major, "minor": self.minor, "patch": self.patch}


# ─────────────────────────────────────────────────────────────────────────────
# Enhanced Version Manager
# ─────────────────────────────────────────────────────────────────────────────

class EnhancedVersionManager:
    """
    Production-grade data version manager.

    Storage layout (content-addressed):
        versioned/
          {dataset}/
            v1.0.0_20241215_abc12345/
              data.parquet
              schema.json
              metadata.json
              contract.json
              delta.parquet          ← rows changed from previous version
            v1.0.1_20241216_def67890/
              ...
            latest -> symlink to newest
            production -> symlink to promoted version
          lineage.duckdb              ← DAG of transformations
    """

    LINEAGE_DB = DATA_DIR / "lineage.duckdb"

    SCHEMA_DDL = {
        "dataset_versions": """
            CREATE TABLE IF NOT EXISTS dataset_versions (
                version_id       VARCHAR PRIMARY KEY,
                dataset_name     VARCHAR NOT NULL,
                semver           VARCHAR NOT NULL,
                content_hash     VARCHAR NOT NULL,
                schema_hash      VARCHAR,
                created_at       TIMESTAMP NOT NULL,
                created_by       VARCHAR DEFAULT 'pipeline',
                row_count        BIGINT,
                col_count        INTEGER,
                file_size_bytes  BIGINT,
                file_path        VARCHAR,
                delta_path       VARCHAR,
                tags             JSON,
                quality_passed   BOOLEAN DEFAULT TRUE,
                quality_issues   INTEGER DEFAULT 0,
                is_latest        BOOLEAN DEFAULT FALSE,
                is_promoted      BOOLEAN DEFAULT FALSE,
                promotion_env    VARCHAR,
                metadata         JSON,
                contract         JSON,
                changelog        TEXT
            )
        """,
        "lineage_edges": """
            CREATE TABLE IF NOT EXISTS lineage_edges (
                edge_id          VARCHAR PRIMARY KEY,
                source_version   VARCHAR NOT NULL,
                target_version   VARCHAR NOT NULL,
                transformation   VARCHAR,
                transform_params JSON,
                created_at       TIMESTAMP NOT NULL
            )
        """,
        "schema_changes": """
            CREATE TABLE IF NOT EXISTS schema_changes (
                change_id        VARCHAR PRIMARY KEY,
                dataset_name     VARCHAR,
                from_version     VARCHAR,
                to_version       VARCHAR,
                columns_added    JSON,
                columns_removed  JSON,
                dtype_changes    JSON,
                detected_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "quality_audits": """
            CREATE TABLE IF NOT EXISTS quality_audits (
                audit_id         VARCHAR PRIMARY KEY,
                version_id       VARCHAR NOT NULL,
                run_at           TIMESTAMP,
                passed           BOOLEAN,
                n_issues         INTEGER,
                issue_summary    JSON,
                null_pct_avg     DOUBLE,
                outlier_count    INTEGER
            )
        """,
    }

    def __init__(self, storage_dir: Path = None):
        self.storage_dir = storage_dir or VERSIONED_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with duckdb.connect(str(self.LINEAGE_DB)) as con:
            for ddl in self.SCHEMA_DDL.values():
                con.execute(ddl)
        logger.debug("Enhanced version DB initialized")

    def _conn(self):
        return duckdb.connect(str(self.LINEAGE_DB))

    # ── Hashing ───────────────────────────────────────────────────────────────

    @staticmethod
    def _hash_df(df: pd.DataFrame) -> str:
        import io
        buf = io.BytesIO()
        df.reset_index().to_parquet(buf, index=False)
        return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

    @staticmethod
    def _hash_schema(df: pd.DataFrame) -> str:
        schema = {c: str(t) for c, t in df.dtypes.items()}
        schema_str = json.dumps(schema, sort_keys=True)
        return hashlib.md5(schema_str.encode()).hexdigest()[:8]

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
        source_versions: Optional[List[str]] = None,
        transformation: Optional[str] = None,
        transform_params: Optional[Dict] = None,
        contract: Optional[DataContract] = None,
        bump: str = "patch",            # "patch" | "minor" | "major"
        force: bool = False,
        quality_report=None,            # QualityReport from data_quality module
    ) -> str:
        """
        Save a new version of a dataset.

        Returns:
            version_id string (e.g., "v1.0.3_20241215_abc12345")
        """
        content_hash = self._hash_df(df)
        schema_hash  = self._hash_schema(df)

        # ── Check for unchanged content ────────────────────────────────────────
        if not force:
            latest = self.get_latest_meta(dataset_name)
            if latest and latest.get("content_hash") == content_hash:
                logger.info(f"  ↩ {dataset_name}: unchanged (hash={content_hash})")
                return latest["version_id"]

        # ── Determine semantic version ─────────────────────────────────────────
        semver = self._next_semver(dataset_name, schema_hash, bump)

        # ── Contract validation ────────────────────────────────────────────────
        contract_violations = []
        if contract:
            contract_violations = contract.validate(df)
            if contract_violations:
                logger.warning(f"Contract violations for {dataset_name}@{semver}: {contract_violations}")

        # ── Build version ID ───────────────────────────────────────────────────
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_id = f"{semver}_{timestamp}_{content_hash[:8]}"

        # ── Persist data ───────────────────────────────────────────────────────
        version_dir = self.storage_dir / dataset_name / version_id
        version_dir.mkdir(parents=True, exist_ok=True)
        data_path   = version_dir / "data.parquet"
        df.to_parquet(data_path, compression="snappy", index=True)
        file_size = data_path.stat().st_size

        # ── Compute delta from previous version ────────────────────────────────
        delta_path = None
        latest_meta = self.get_latest_meta(dataset_name)
        if latest_meta:
            delta_path = self._compute_delta(df, latest_meta, version_dir)

        # ── Save supporting files ──────────────────────────────────────────────
        schema = {c: str(t) for c, t in df.dtypes.items()}
        (version_dir / "schema.json").write_text(json.dumps(schema, indent=2))
        (version_dir / "contract.json").write_text(
            json.dumps(contract.to_dict() if contract else {}, indent=2)
        )

        changelog = self._generate_changelog(df, latest_meta, contract_violations)
        meta = {
            "version_id": version_id,
            "dataset_name": dataset_name,
            "semver": str(semver),
            "content_hash": content_hash,
            "schema_hash": schema_hash,
            "created_at": datetime.now().isoformat(),
            "row_count": len(df),
            "col_count": len(df.columns),
            "columns": list(df.columns),
            "dtypes": schema,
            "index_type": str(type(df.index).__name__),
            "date_range": {
                "start": str(df.index.min()),
                "end":   str(df.index.max()),
            } if hasattr(df.index, "min") else {},
            "tags": tags or [],
            "metadata": metadata or {},
            "source_versions": source_versions or [],
            "transformation": transformation,
            "contract_violations": contract_violations,
            "changelog": changelog,
        }
        (version_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

        # ── Update symlinks ────────────────────────────────────────────────────
        self._update_symlink(dataset_name, version_id, "latest")

        # ── Register in DB ─────────────────────────────────────────────────────
        quality_passed = len(contract_violations) == 0
        quality_issues = len(contract_violations)
        if quality_report:
            quality_passed = quality_report.passed and quality_passed
            quality_issues += len(quality_report.issues)

        with self._conn() as con:
            con.execute(
                "UPDATE dataset_versions SET is_latest = FALSE WHERE dataset_name = ?",
                [dataset_name]
            )
            con.execute("""
                INSERT OR REPLACE INTO dataset_versions VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,FALSE,FALSE,NULL,?,?,?)
            """, [
                version_id, dataset_name, str(semver), content_hash,
                schema_hash, datetime.now(), "pipeline",
                len(df), len(df.columns), file_size,
                str(data_path), str(delta_path) if delta_path else None,
                json.dumps(tags or []),
                quality_passed, quality_issues, True,
                json.dumps(metadata or {}),
                json.dumps(contract.to_dict() if contract else {}),
                changelog,
            ])

            # Register lineage edges
            if source_versions:
                for src in source_versions:
                    edge_id = f"{src}__{version_id}"
                    con.execute("""
                        INSERT OR IGNORE INTO lineage_edges VALUES (?,?,?,?,?,?)
                    """, [
                        edge_id, src, version_id,
                        transformation or "transform",
                        json.dumps(transform_params or {}),
                        datetime.now(),
                    ])

            # Track schema changes
            if latest_meta:
                self._record_schema_changes(con, dataset_name, latest_meta, df, version_id)

        logger.success(
            f"  ✓ {dataset_name}@{version_id} "
            f"({len(df):,} rows, {file_size/1024:.1f}KB, {semver})"
        )
        return version_id

    # ── Load ──────────────────────────────────────────────────────────────────

    def load(
        self,
        dataset_name: str,
        version_id: Optional[str] = None,
        semver: Optional[str] = None,
        tag: Optional[str] = None,
        env: Optional[str] = None,       # e.g., "production"
        validate_contract: bool = True,
    ) -> pd.DataFrame:
        """
        Load a dataset version.

        Priority: version_id > semver > env > tag > latest
        """
        meta = self._resolve_version(dataset_name, version_id, semver, tag, env)
        if meta is None:
            raise FileNotFoundError(
                f"No version found for {dataset_name} "
                f"(version_id={version_id}, semver={semver}, tag={tag}, env={env})"
            )

        path = Path(meta["file_path"])
        if not path.exists():
            raise FileNotFoundError(f"Data file missing: {path}")

        df = pd.read_parquet(path)

        if validate_contract and meta.get("contract"):
            contract_dict = meta["contract"]
            if isinstance(contract_dict, str):
                contract_dict = json.loads(contract_dict)
            if contract_dict:
                contract = DataContract.from_dict(contract_dict)
                violations = contract.validate(df)
                if violations:
                    logger.warning(f"Contract violations on load: {violations}")

        logger.info(
            f"Loaded {dataset_name}@{meta['version_id']} "
            f"({len(df):,} rows, {meta.get('semver', '?')})"
        )
        return df

    # ── Rollback ──────────────────────────────────────────────────────────────

    def rollback(self, dataset_name: str, steps: int = 1) -> str:
        """
        Roll back to a previous version.
        Returns the version_id that is now 'latest'.
        """
        versions = self.list_versions(dataset_name, limit=steps + 1)
        if len(versions) <= steps:
            raise ValueError(
                f"Cannot rollback {steps} steps: only {len(versions)} versions available"
            )

        target = versions.iloc[steps]
        target_id = target["version_id"]

        # Update latest pointer
        self._update_symlink(dataset_name, target_id, "latest")

        with self._conn() as con:
            con.execute(
                "UPDATE dataset_versions SET is_latest = FALSE WHERE dataset_name = ?",
                [dataset_name]
            )
            con.execute(
                "UPDATE dataset_versions SET is_latest = TRUE WHERE version_id = ?",
                [target_id]
            )

        logger.warning(f"Rolled back {dataset_name} → {target_id}")
        return target_id

    # ── Promote ───────────────────────────────────────────────────────────────

    def promote(
        self,
        dataset_name: str,
        version_id: str,
        environment: str = "production",
    ):
        """
        Promote a version to an environment (production, staging, backtest).
        Creates an environment symlink.
        """
        self._update_symlink(dataset_name, version_id, environment)

        with self._conn() as con:
            # Reset previous promotion for this env
            con.execute("""
                UPDATE dataset_versions
                SET is_promoted = FALSE, promotion_env = NULL
                WHERE dataset_name = ? AND promotion_env = ?
            """, [dataset_name, environment])
            # Set new promotion
            con.execute("""
                UPDATE dataset_versions
                SET is_promoted = TRUE, promotion_env = ?
                WHERE version_id = ?
            """, [environment, version_id])

        logger.info(f"Promoted {dataset_name}@{version_id} → {environment}")

    # ── Lineage ───────────────────────────────────────────────────────────────

    def get_lineage(self, version_id: str, depth: int = 10) -> Dict:
        """
        Trace the full data lineage for a version.
        Returns a DAG representation.
        """
        with self._conn() as con:
            # Forward lineage (what was derived from this)
            downstream = con.execute("""
                WITH RECURSIVE lineage AS (
                    SELECT source_version, target_version, transformation, 0 as depth
                    FROM lineage_edges WHERE source_version = ?
                    UNION ALL
                    SELECT e.source_version, e.target_version, e.transformation, l.depth + 1
                    FROM lineage_edges e
                    JOIN lineage l ON e.source_version = l.target_version
                    WHERE l.depth < ?
                )
                SELECT * FROM lineage
            """, [version_id, depth]).fetchdf()

            # Backward lineage (what this was derived from)
            upstream = con.execute("""
                WITH RECURSIVE lineage AS (
                    SELECT source_version, target_version, transformation, 0 as depth
                    FROM lineage_edges WHERE target_version = ?
                    UNION ALL
                    SELECT e.source_version, e.target_version, e.transformation, l.depth + 1
                    FROM lineage_edges e
                    JOIN lineage l ON e.target_version = l.source_version
                    WHERE l.depth < ?
                )
                SELECT * FROM lineage
            """, [version_id, depth]).fetchdf()

        return {
            "version_id": version_id,
            "upstream":   upstream.to_dict("records"),
            "downstream": downstream.to_dict("records"),
        }

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_latest_meta(self, dataset_name: str) -> Optional[Dict]:
        with self._conn() as con:
            result = con.execute("""
                SELECT * FROM dataset_versions
                WHERE dataset_name = ? AND is_latest = TRUE
                LIMIT 1
            """, [dataset_name]).fetchdf()
        return result.iloc[0].to_dict() if not result.empty else None

    def list_versions(
        self, dataset_name: str, limit: int = 20
    ) -> pd.DataFrame:
        with self._conn() as con:
            return con.execute("""
                SELECT version_id, semver, created_at, row_count,
                       file_size_bytes, content_hash, tags,
                       quality_passed, quality_issues,
                       is_latest, is_promoted, promotion_env
                FROM dataset_versions
                WHERE dataset_name = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, [dataset_name, limit]).fetchdf()

    def list_datasets(self) -> pd.DataFrame:
        with self._conn() as con:
            return con.execute("""
                SELECT dataset_name,
                       COUNT(*) as version_count,
                       MAX(created_at) as last_updated,
                       SUM(file_size_bytes) as total_bytes,
                       MAX(row_count) as max_rows,
                       bool_or(quality_passed) as any_passed
                FROM dataset_versions
                GROUP BY dataset_name
                ORDER BY last_updated DESC
            """).fetchdf()

    def diff(
        self,
        dataset_name: str,
        v1_id: Optional[str] = None,
        v2_id: Optional[str] = None,
    ) -> Dict:
        """Compare two versions of a dataset."""
        versions = self.list_versions(dataset_name, limit=2)

        v1_id = v1_id or (versions.iloc[1]["version_id"] if len(versions) > 1 else None)
        v2_id = v2_id or (versions.iloc[0]["version_id"] if len(versions) > 0 else None)

        if not v1_id or not v2_id:
            return {"error": "Need at least 2 versions"}

        df1 = self.load(dataset_name, version_id=v1_id, validate_contract=False)
        df2 = self.load(dataset_name, version_id=v2_id, validate_contract=False)

        cols_added   = set(df2.columns) - set(df1.columns)
        cols_removed = set(df1.columns) - set(df2.columns)

        dtype_changes = {}
        for col in set(df1.columns) & set(df2.columns):
            if df1[col].dtype != df2[col].dtype:
                dtype_changes[col] = {"from": str(df1[col].dtype), "to": str(df2[col].dtype)}

        # Row-level diff (sample)
        common_idx = df1.index.intersection(df2.index)
        n_changed_rows = 0
        if len(common_idx) > 0:
            common_cols = list(set(df1.columns) & set(df2.columns))[:5]
            for col in common_cols:
                diff_mask = (df1.loc[common_idx, col] != df2.loc[common_idx, col]).fillna(False)
                n_changed_rows = max(n_changed_rows, diff_mask.sum())

        return {
            "v1": v1_id, "v2": v2_id,
            "rows_v1": len(df1), "rows_v2": len(df2),
            "rows_added": len(df2) - len(df1),
            "cols_added": list(cols_added),
            "cols_removed": list(cols_removed),
            "dtype_changes": dtype_changes,
            "n_changed_rows": int(n_changed_rows),
        }

    def store_quality_audit(
        self,
        version_id: str,
        quality_report,
    ):
        """Store quality audit results for a version."""
        summary = quality_report.summary_dict() if hasattr(quality_report, "summary_dict") else {}
        with self._conn() as con:
            con.execute("""
                INSERT OR REPLACE INTO quality_audits VALUES (?,?,?,?,?,?,?,?)
            """, [
                f"{version_id}_audit",
                version_id,
                datetime.now(),
                quality_report.passed,
                len(quality_report.issues) if hasattr(quality_report, "issues") else 0,
                json.dumps(summary),
                quality_report.n_nulls_after / max(quality_report.n_rows_output, 1)
                    if hasattr(quality_report, "n_nulls_after") else None,
                quality_report.n_outliers_fixed if hasattr(quality_report, "n_outliers_fixed") else 0,
            ])

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _next_semver(
        self, dataset_name: str, schema_hash: str, bump: str
    ) -> SemanticVersion:
        latest = self.get_latest_meta(dataset_name)
        if not latest:
            return SemanticVersion(1, 0, 0)

        current = SemanticVersion.from_str(latest.get("semver", "v0.0.0"))

        # If schema changed → bump minor
        if latest.get("schema_hash") != schema_hash:
            return current.bump_minor()

        if bump == "major":
            return current.bump_major()
        elif bump == "minor":
            return current.bump_minor()
        else:
            return current.bump_patch()

    def _update_symlink(
        self, dataset_name: str, version_id: str, link_name: str
    ):
        """Create or update a named symlink for a dataset."""
        dataset_dir = self.storage_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        link = dataset_dir / link_name
        target = dataset_dir / version_id

        if link.exists() or link.is_symlink():
            link.unlink()
        if target.exists():
            link.symlink_to(target.resolve())

    def _compute_delta(
        self,
        new_df: pd.DataFrame,
        latest_meta: Dict,
        version_dir: Path,
    ) -> Optional[Path]:
        """Store only the rows that changed between versions."""
        try:
            old_path = Path(latest_meta["file_path"])
            if not old_path.exists():
                return None

            old_df = pd.read_parquet(old_path)
            new_idx = set(map(str, new_df.index.tolist()))
            old_idx = set(map(str, old_df.index.tolist()))
            new_rows_idx = new_idx - old_idx

            if new_rows_idx:
                delta_df = new_df.iloc[
                    [i for i, k in enumerate(map(str, new_df.index.tolist()))
                     if k in new_rows_idx]
                ]
                if not delta_df.empty:
                    delta_path = version_dir / "delta.parquet"
                    delta_df.to_parquet(delta_path, compression="snappy")
                    return delta_path
        except Exception as e:
            logger.debug(f"Delta computation failed (non-critical): {e}")
        return None

    def _generate_changelog(
        self,
        df: pd.DataFrame,
        latest_meta: Optional[Dict],
        violations: List[str],
    ) -> str:
        """Auto-generate a changelog entry."""
        lines = [f"## {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"]
        lines.append(f"- Rows: {len(df):,}")
        lines.append(f"- Columns: {len(df.columns)}")

        if latest_meta:
            row_diff = len(df) - (latest_meta.get("row_count") or 0)
            lines.append(f"- Row change: {row_diff:+,}")

        if violations:
            lines.append(f"- ⚠ Contract violations: {len(violations)}")
            for v in violations[:3]:
                lines.append(f"  - {v}")

        return "\n".join(lines)

    def _resolve_version(
        self,
        dataset_name: str,
        version_id: Optional[str],
        semver: Optional[str],
        tag: Optional[str],
        env: Optional[str],
    ) -> Optional[Dict]:
        with self._conn() as con:
            if version_id:
                result = con.execute(
                    "SELECT * FROM dataset_versions WHERE version_id = ?",
                    [version_id]
                ).fetchdf()
            elif semver:
                result = con.execute(
                    "SELECT * FROM dataset_versions WHERE dataset_name = ? AND semver = ? "
                    "ORDER BY created_at DESC LIMIT 1",
                    [dataset_name, semver]
                ).fetchdf()
            elif env:
                result = con.execute(
                    "SELECT * FROM dataset_versions WHERE dataset_name = ? AND promotion_env = ? "
                    "AND is_promoted = TRUE ORDER BY created_at DESC LIMIT 1",
                    [dataset_name, env]
                ).fetchdf()
            elif tag:
                result = con.execute(
                    "SELECT * FROM dataset_versions WHERE dataset_name = ? AND tags LIKE ? "
                    "ORDER BY created_at DESC LIMIT 1",
                    [dataset_name, f'%"{tag}"%']
                ).fetchdf()
            else:
                result = con.execute(
                    "SELECT * FROM dataset_versions WHERE dataset_name = ? AND is_latest = TRUE",
                    [dataset_name]
                ).fetchdf()

        return result.iloc[0].to_dict() if not result.empty else None

    def _record_schema_changes(
        self,
        con,
        dataset_name: str,
        prev_meta: Dict,
        new_df: pd.DataFrame,
        new_version_id: str,
    ):
        try:
            prev_schema = prev_meta.get("dtypes") or {}
            if isinstance(prev_schema, str):
                prev_schema = json.loads(prev_schema)
            new_schema = {c: str(t) for c, t in new_df.dtypes.items()}

            added   = list(set(new_schema.keys()) - set(prev_schema.keys()))
            removed = list(set(prev_schema.keys()) - set(new_schema.keys()))
            changed = {c: {"from": prev_schema[c], "to": new_schema[c]}
                       for c in set(prev_schema) & set(new_schema)
                       if prev_schema[c] != new_schema[c]}

            if added or removed or changed:
                con.execute("""
                    INSERT OR IGNORE INTO schema_changes VALUES (?,?,?,?,?,?,?,?)
                """, [
                    f"{new_version_id}_schema",
                    dataset_name,
                    prev_meta.get("version_id", ""),
                    new_version_id,
                    json.dumps(added),
                    json.dumps(removed),
                    json.dumps(changed),
                    datetime.now(),
                ])
        except Exception as e:
            logger.debug(f"Schema change tracking failed (non-critical): {e}")

    def purge_old_versions(
        self,
        dataset_name: str,
        keep_n: int = 10,
        keep_envs: List[str] = None,
    ):
        """Remove old versions, keeping the N most recent and promoted ones."""
        keep_envs = keep_envs or ["production", "staging"]
        versions = self.list_versions(dataset_name, limit=1000)

        keep_ids = set(versions.head(keep_n)["version_id"])
        # Always keep promoted versions
        promoted = versions[versions["is_promoted"] == True]["version_id"]
        keep_ids.update(promoted.tolist())

        to_purge = versions[~versions["version_id"].isin(keep_ids)]
        n_purged = 0

        for _, row in to_purge.iterrows():
            vid = row["version_id"]
            vdir = self.storage_dir / dataset_name / vid
            if vdir.exists():
                shutil.rmtree(vdir)
                n_purged += 1

        if n_purged > 0:
            with self._conn() as con:
                con.execute("""
                    DELETE FROM dataset_versions
                    WHERE version_id IN (SELECT UNNEST(?::VARCHAR[]))
                """, [to_purge["version_id"].tolist()])
            logger.info(f"Purged {n_purged} old versions of {dataset_name}")
EOF_QUANT_AGENT_FILE

# ── data_quality/audit/__init__.py ──────────────────────────────
cat > data_quality/audit/__init__.py << 'HEREDOC'
HEREDOC

# ── data_quality/audit/audit_trail.py ───────────────────────────
cat > data_quality/audit/audit_trail.py << 'EOF_QUANT_AGENT_FILE'
"""
Audit Trail & Quality Reporting
================================
Immutable audit log for all data quality operations.
Provides Rich console reports and exportable HTML/JSON audit artifacts.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import print as rprint
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from data_quality.base import (
    QualityReport, QualityIssue, CheckSeverity, IssueType,
)
from config.settings import DATA_DIR, LOGS_DIR

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Audit Database
# ─────────────────────────────────────────────────────────────────────────────

class AuditTrail:
    """
    Immutable audit log stored in DuckDB.
    All quality runs, issue detections, and remediation actions are recorded.
    """

    AUDIT_DB = DATA_DIR / "audit_trail.duckdb"

    SCHEMA = {
        "quality_runs": """
            CREATE TABLE IF NOT EXISTS quality_runs (
                run_id           VARCHAR PRIMARY KEY,
                dataset_name     VARCHAR NOT NULL,
                pipeline_step    VARCHAR,
                started_at       TIMESTAMP NOT NULL,
                completed_at     TIMESTAMP,
                duration_seconds DOUBLE,
                passed           BOOLEAN,
                n_rows_in        BIGINT,
                n_rows_out       BIGINT,
                n_issues         INTEGER,
                n_errors         INTEGER,
                n_nulls_before   INTEGER,
                n_nulls_after    INTEGER,
                n_outliers_fixed INTEGER,
                survival_bias_removed BOOLEAN,
                n_delisted       INTEGER,
                version_id       VARCHAR,
                metadata         JSON
            )
        """,
        "quality_issues": """
            CREATE TABLE IF NOT EXISTS quality_issues (
                issue_pk         VARCHAR PRIMARY KEY,
                run_id           VARCHAR NOT NULL,
                issue_id         VARCHAR,
                issue_type       VARCHAR,
                severity         VARCHAR,
                dataset          VARCHAR,
                column_name      VARCHAR,
                ticker           VARCHAR,
                date_start       VARCHAR,
                date_end         VARCHAR,
                n_affected       INTEGER,
                description      TEXT,
                action_taken     VARCHAR,
                metadata         JSON,
                detected_at      TIMESTAMP
            )
        """,
        "schema_snapshots": """
            CREATE TABLE IF NOT EXISTS schema_snapshots (
                snapshot_id      VARCHAR PRIMARY KEY,
                dataset_name     VARCHAR,
                captured_at      TIMESTAMP,
                column_count     INTEGER,
                columns          JSON,
                dtypes           JSON,
                row_count        BIGINT
            )
        """,
    }

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or self.AUDIT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with duckdb.connect(str(self.db_path)) as con:
            for ddl in self.SCHEMA.values():
                con.execute(ddl)

    def _conn(self):
        return duckdb.connect(str(self.db_path))

    # ── Log Run ───────────────────────────────────────────────────────────────

    def log_run(
        self,
        report: QualityReport,
        pipeline_step: str = "quality_check",
        version_id: Optional[str] = None,
    ):
        """Persist a complete QualityReport to the audit trail."""
        duration = None
        if report.completed_at and report.started_at:
            duration = (report.completed_at - report.started_at).total_seconds()

        with self._conn() as con:
            # Insert run record
            con.execute("""
                INSERT OR REPLACE INTO quality_runs VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, [
                report.run_id, report.dataset_name, pipeline_step,
                report.started_at, report.completed_at, duration,
                report.passed,
                report.n_rows_input, report.n_rows_output,
                len(report.issues), len(report.error_issues()),
                report.n_nulls_before, report.n_nulls_after,
                report.n_outliers_fixed,
                report.survival_bias_removed, report.n_delisted_removed,
                version_id,
                json.dumps(report.summary_dict()),
            ])

            # Insert individual issues
            for issue in report.issues:
                pk = f"{report.run_id}_{issue.issue_id}"
                date_start = issue.date_range[0] if issue.date_range else None
                date_end   = issue.date_range[1] if issue.date_range else None
                con.execute("""
                    INSERT OR IGNORE INTO quality_issues VALUES
                    (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, [
                    pk, report.run_id,
                    issue.issue_id, issue.issue_type.value, issue.severity.value,
                    issue.dataset, issue.column, issue.ticker,
                    date_start, date_end, issue.n_affected,
                    issue.description, issue.action_taken.value,
                    json.dumps(issue.metadata),
                    datetime.fromisoformat(issue.detected_at)
                    if isinstance(issue.detected_at, str) else issue.detected_at,
                ])

        logger.debug(f"Audit logged: run={report.run_id}, issues={len(report.issues)}")

    def log_schema_snapshot(self, df: pd.DataFrame, dataset_name: str):
        """Capture and store the current schema of a DataFrame."""
        snapshot_id = f"{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        with self._conn() as con:
            con.execute("""
                INSERT OR REPLACE INTO schema_snapshots VALUES (?,?,?,?,?,?,?)
            """, [
                snapshot_id, dataset_name, datetime.now(),
                len(df.columns),
                json.dumps(list(df.columns)),
                json.dumps({c: str(t) for c, t in df.dtypes.items()}),
                len(df),
            ])

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_run_history(
        self, dataset_name: str = None, limit: int = 50
    ) -> pd.DataFrame:
        where = f"WHERE dataset_name = '{dataset_name}'" if dataset_name else ""
        with self._conn() as con:
            return con.execute(f"""
                SELECT run_id, dataset_name, pipeline_step,
                       started_at, duration_seconds, passed,
                       n_rows_in, n_rows_out, n_issues, n_errors,
                       n_outliers_fixed, survival_bias_removed
                FROM quality_runs
                {where}
                ORDER BY started_at DESC
                LIMIT {limit}
            """).fetchdf()

    def get_issue_trends(self, dataset_name: str = None) -> pd.DataFrame:
        """Return trend of issues by type over time."""
        where = f"WHERE r.dataset_name = '{dataset_name}'" if dataset_name else ""
        with self._conn() as con:
            return con.execute(f"""
                SELECT DATE_TRUNC('day', r.started_at) as date,
                       i.issue_type,
                       i.severity,
                       COUNT(*) as n_issues
                FROM quality_issues i
                JOIN quality_runs r ON i.run_id = r.run_id
                {where}
                GROUP BY 1, 2, 3
                ORDER BY 1 DESC
            """).fetchdf()

    def get_failing_columns(self, dataset_name: str = None, limit: int = 20) -> pd.DataFrame:
        """Return the columns most frequently causing quality issues."""
        where = f"AND r.dataset_name = '{dataset_name}'" if dataset_name else ""
        with self._conn() as con:
            return con.execute(f"""
                SELECT i.column_name, i.issue_type,
                       COUNT(*) as occurrences,
                       SUM(i.n_affected) as total_affected,
                       MAX(r.started_at) as last_seen
                FROM quality_issues i
                JOIN quality_runs r ON i.run_id = r.run_id
                WHERE i.column_name IS NOT NULL {where}
                GROUP BY 1, 2
                ORDER BY occurrences DESC
                LIMIT {limit}
            """).fetchdf()


# ─────────────────────────────────────────────────────────────────────────────
# Rich Console Reporter
# ─────────────────────────────────────────────────────────────────────────────

class QualityReporter:
    """
    Generates beautiful Rich console reports and exportable artifacts
    from QualityReport objects.
    """

    SEVERITY_COLORS = {
        CheckSeverity.INFO:    "cyan",
        CheckSeverity.WARNING: "yellow",
        CheckSeverity.ERROR:   "red",
        CheckSeverity.FATAL:   "bold red",
    }

    SEVERITY_ICONS = {
        CheckSeverity.INFO:    "ℹ",
        CheckSeverity.WARNING: "⚠",
        CheckSeverity.ERROR:   "✗",
        CheckSeverity.FATAL:   "💀",
    }

    def __init__(self, audit_trail: Optional[AuditTrail] = None):
        self.audit = audit_trail or AuditTrail()

    # ── Console Report ────────────────────────────────────────────────────────

    def print_report(self, report: QualityReport, verbose: bool = False):
        """Print a beautiful Rich console report for a QualityReport."""
        passed_color = "bold green" if report.passed else "bold red"
        status_icon  = "✅" if report.passed else "❌"

        console.print()
        console.rule(f"[{passed_color}]{status_icon} Data Quality Report: {report.dataset_name}")

        # ── Summary Panel ──────────────────────────────────────────────────────
        summary = report.summary_dict()
        summary_text = Text()
        summary_text.append(f"Status:      ", style="bold")
        summary_text.append(f"{'PASSED' if report.passed else 'FAILED'}\n",
                            style=passed_color)
        summary_text.append(f"Dataset:     {report.dataset_name}\n")
        summary_text.append(f"Run ID:      {report.run_id}\n")
        summary_text.append(f"Rows:        {summary['rows']['input']:,} → {summary['rows']['output']:,} "
                            f"(dropped {summary['rows']['dropped']:,})\n")
        summary_text.append(f"Tickers:     {summary['tickers']['input']} → {summary['tickers']['output']}\n")
        summary_text.append(f"Checks:      {summary['checks']['passed']}/{summary['checks']['run']} passed\n")
        summary_text.append(f"Issues:      {summary['issue_count']} total, "
                            f"{summary['errors']} errors\n")
        summary_text.append(f"Nulls:       {summary['data_quality']['nulls_before']:,} → "
                            f"{summary['data_quality']['nulls_after']:,}\n")
        summary_text.append(f"Outliers:    {summary['data_quality']['outliers_fixed']:,} fixed\n")

        if summary["survival_bias"]["removed"]:
            summary_text.append(f"Survival:    ", style="bold")
            summary_text.append(f"Removed {summary['survival_bias']['delisted']} delisted, "
                                f"flagged {summary['survival_bias']['survivorship_flags']}\n",
                                style="yellow")

        console.print(Panel(summary_text, title="Summary", border_style="blue"))

        # ── Issues Table ──────────────────────────────────────────────────────
        if report.issues:
            self._print_issues_table(report, verbose)

        # ── Checks Grid ───────────────────────────────────────────────────────
        self._print_checks_grid(report)

        console.print()

    def _print_issues_table(self, report: QualityReport, verbose: bool):
        """Print issues as a Rich table."""
        table = Table(
            title=f"Quality Issues ({len(report.issues)} total)",
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
        )
        table.add_column("Severity",    style="bold",    width=10)
        table.add_column("Type",        style="cyan",    width=20)
        table.add_column("Column",      width=15)
        table.add_column("Ticker",      width=10)
        table.add_column("Affected",    justify="right", width=10)
        table.add_column("Action",      width=15)
        table.add_column("Description", no_wrap=not verbose)

        # Show worst issues first
        sorted_issues = sorted(
            report.issues,
            key=lambda x: ["INFO","WARNING","ERROR","FATAL"].index(x.severity.value)
                         if x.severity.value in ["INFO","WARNING","ERROR","FATAL"] else 0,
            reverse=True,
        )

        max_show = 50 if verbose else 15
        for issue in sorted_issues[:max_show]:
            color = self.SEVERITY_COLORS.get(issue.severity, "white")
            icon  = self.SEVERITY_ICONS.get(issue.severity, "?")
            table.add_row(
                f"[{color}]{icon} {issue.severity.value}[/{color}]",
                issue.issue_type.value,
                issue.column or "—",
                issue.ticker or "—",
                f"{issue.n_affected:,}",
                issue.action_taken.value,
                issue.description[:80] + ("..." if len(issue.description) > 80 else ""),
            )

        if len(report.issues) > max_show:
            table.add_row("...", f"+{len(report.issues)-max_show} more", "", "", "", "", "")

        console.print(table)

    def _print_checks_grid(self, report: QualityReport):
        """Print a compact checks summary."""
        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column(width=20)
        table.add_column(width=10)
        table.add_column(width=20)
        table.add_column(width=10)

        metrics = [
            ("Checks Run",    str(report.checks_run)),
            ("Checks Passed", f"[green]{report.checks_passed}[/green]"),
            ("Checks Failed", f"[red]{report.checks_failed}[/red]"),
            ("Nulls Fixed",   f"[cyan]{report.n_nulls_before - report.n_nulls_after:,}[/cyan]"),
        ]
        for i in range(0, len(metrics), 2):
            row = []
            for k, v in metrics[i:i+2]:
                row += [f"[bold]{k}:[/bold]", v]
            while len(row) < 4:
                row.append("")
            table.add_row(*row)

        console.print(Panel(table, title="Check Details", border_style="dim"))

    # ── HTML Report ───────────────────────────────────────────────────────────

    def export_html(
        self, report: QualityReport, output_path: Path = None
    ) -> Path:
        """Generate a standalone HTML quality report."""
        output_path = output_path or (
            LOGS_DIR / f"quality_report_{report.run_id}.html"
        )

        summary = report.summary_dict()
        status_color = "#28a745" if report.passed else "#dc3545"
        status_text  = "PASSED" if report.passed else "FAILED"

        issues_rows = ""
        for issue in report.issues[:100]:
            severity_colors = {
                "INFO": "#17a2b8", "WARNING": "#ffc107",
                "ERROR": "#dc3545", "FATAL": "#721c24"
            }
            sev_color = severity_colors.get(issue.severity.value, "#6c757d")
            issues_rows += f"""
            <tr>
                <td><span style="color:{sev_color};font-weight:bold">{issue.severity.value}</span></td>
                <td>{issue.issue_type.value}</td>
                <td>{issue.column or '—'}</td>
                <td>{issue.ticker or '—'}</td>
                <td style="text-align:right">{issue.n_affected:,}</td>
                <td><code>{issue.action_taken.value}</code></td>
                <td style="max-width:400px">{issue.description}</td>
            </tr>
            """

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Data Quality Report — {report.dataset_name}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                background: #0d1117; color: #c9d1d9; padding: 24px; }}
        h1 {{ font-size: 1.6rem; margin-bottom: 8px; }}
        h2 {{ font-size: 1.1rem; margin: 24px 0 12px; color: #8b949e; }}
        .badge {{ display: inline-block; padding: 4px 12px; border-radius: 4px;
                  font-weight: bold; font-size: 0.9rem; }}
        .status {{ background: {status_color}; color: white; font-size: 1.2rem;
                   padding: 6px 16px; border-radius: 6px; }}
        .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }}
        .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px;
                 padding: 16px; }}
        .card-val {{ font-size: 1.8rem; font-weight: bold; color: #58a6ff; }}
        .card-label {{ font-size: 0.8rem; color: #8b949e; margin-top: 4px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
        th {{ background: #161b22; padding: 8px 12px; text-align: left;
              border-bottom: 2px solid #30363d; color: #8b949e; }}
        td {{ padding: 6px 12px; border-bottom: 1px solid #21262d; }}
        tr:hover td {{ background: #161b22; }}
        code {{ background: #21262d; padding: 2px 6px; border-radius: 4px; font-size: 0.8rem; }}
        .meta {{ color: #8b949e; font-size: 0.85rem; margin-top: 8px; }}
    </style>
</head>
<body>
    <h1>🔬 Data Quality Report</h1>
    <div style="display:flex; align-items:center; gap:16px; margin:12px 0 24px">
        <span class="status">{status_text}</span>
        <span style="font-size:1.1rem; font-weight:500">{report.dataset_name}</span>
        <span class="meta">Run: {report.run_id} · {report.started_at.strftime('%Y-%m-%d %H:%M:%S')}</span>
    </div>

    <div class="grid">
        <div class="card">
            <div class="card-val">{summary['rows']['output']:,}</div>
            <div class="card-label">Rows Output (of {summary['rows']['input']:,})</div>
        </div>
        <div class="card">
            <div class="card-val" style="color:{'#28a745' if summary['checks']['failed']==0 else '#ffc107'}">
                {summary['checks']['passed']}/{summary['checks']['run']}
            </div>
            <div class="card-label">Checks Passed</div>
        </div>
        <div class="card">
            <div class="card-val" style="color:{'#28a745' if summary['data_quality']['nulls_after']==0 else '#ffc107'}">
                {summary['data_quality']['nulls_before'] - summary['data_quality']['nulls_after']:,}
            </div>
            <div class="card-label">Nulls Filled</div>
        </div>
        <div class="card">
            <div class="card-val">{summary['data_quality']['outliers_fixed']:,}</div>
            <div class="card-label">Outliers Fixed</div>
        </div>
    </div>

    <h2>Issues ({len(report.issues)} total)</h2>
    <table>
        <thead>
            <tr>
                <th>Severity</th><th>Type</th><th>Column</th>
                <th>Ticker</th><th>Affected</th><th>Action</th><th>Description</th>
            </tr>
        </thead>
        <tbody>{issues_rows}</tbody>
    </table>

    <p class="meta" style="margin-top:24px">
        Generated by Quant Agent Data Quality Manager ·
        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    </p>
</body>
</html>"""

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html)
        logger.info(f"HTML report saved: {output_path}")
        return output_path

    # ── Trend Dashboard ───────────────────────────────────────────────────────

    def print_trend_dashboard(self, dataset_name: str = None):
        """Print a Rich dashboard of quality trends from the audit trail."""
        history = self.audit.get_run_history(dataset_name, limit=20)
        failing = self.audit.get_failing_columns(dataset_name, limit=10)

        console.rule("[bold cyan]Data Quality Trend Dashboard")

        if history.empty:
            console.print("[yellow]No historical runs found in audit trail.[/yellow]")
            return

        # Run history table
        hist_table = Table(title="Recent Quality Runs", border_style="dim")
        hist_table.add_column("Run ID",    width=12)
        hist_table.add_column("Dataset",   width=20)
        hist_table.add_column("Date",      width=20)
        hist_table.add_column("Status",    width=10)
        hist_table.add_column("Rows",      justify="right")
        hist_table.add_column("Issues",    justify="right")

        for _, row in history.iterrows():
            status_color = "green" if row["passed"] else "red"
            hist_table.add_row(
                str(row["run_id"])[:10],
                str(row["dataset_name"]),
                str(row["started_at"])[:19],
                f"[{status_color}]{'✓' if row['passed'] else '✗'}[/{status_color}]",
                f"{row['n_rows_out']:,}" if pd.notna(row["n_rows_out"]) else "—",
                str(int(row["n_issues"])) if pd.notna(row["n_issues"]) else "0",
            )
        console.print(hist_table)

        # Failing columns
        if not failing.empty:
            fail_table = Table(title="Most Problematic Columns", border_style="dim")
            fail_table.add_column("Column",      style="cyan")
            fail_table.add_column("Issue Type",  width=20)
            fail_table.add_column("Occurrences", justify="right")
            fail_table.add_column("Affected",    justify="right")
            fail_table.add_column("Last Seen",   width=20)

            for _, row in failing.iterrows():
                fail_table.add_row(
                    str(row["column_name"]),
                    str(row["issue_type"]),
                    str(int(row["occurrences"])),
                    f"{int(row['total_affected']):,}",
                    str(row["last_seen"])[:19],
                )
            console.print(fail_table)
EOF_QUANT_AGENT_FILE

# ── data_quality_manager.py ─────────────────────────────────────
cat > data_quality_manager.py << 'EOF_QUANT_AGENT_FILE'
"""
Data Quality Manager — Main Orchestrator
==========================================
Phase 3: Data Quality Control

Ties together:
  1. Survival Bias Removal    (survival_bias/survival_bias.py)
  2. Missing Data Handling    (missing_outlier/handler.py)
  3. Outlier Detection        (missing_outlier/handler.py)
  4. Gap Detection            (missing_outlier/handler.py)
  5. Enhanced Versioning      (versioning/enhanced_version_manager.py)
  6. Audit Trail              (audit/audit_trail.py)
  7. Rich Reporting           (audit/audit_trail.py)

Usage:
    python data_quality_manager.py --mode full --dataset prices
    python data_quality_manager.py --mode check --dataset prices
    python data_quality_manager.py --report
    python data_quality_manager.py --dashboard
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from config.settings import CONFIG
from data_quality.base import QualityReport, CheckSeverity
from data_quality.survival_bias.survival_bias import (
    SurvivalBiasDetector, SurvivalBiasRemover, DelistingDatabase,
    IndexReconstitutionTracker,
)
from data_quality.missing_outlier.handler import (
    MissingDataHandler, OutlierDetector, GapDetector,
)
from data_quality.versioning.enhanced_version_manager import (
    EnhancedVersionManager, DataContract,
)
from data_quality.audit.audit_trail import AuditTrail, QualityReporter
from data_pipeline.storage.duckdb_storage import DuckDBStorage

console = Console()


class DataQualityManager:
    """
    Central data quality controller.

    Full pipeline per dataset:
        Load raw data
          → Gap Detection
          → Survival Bias Detection (flags only)
          → Survival Bias Removal  (applies fixes)
          → Missing Data Handling  (fill strategies)
          → Outlier Detection & Remediation
          → Data Contract Validation
          → Version & Promote
          → Audit Trail

    Configurable: run all steps or individual modules.
    Integrates with Phase 2 DuckDB storage and Phase 3 feature engineering.
    """

    def __init__(
        self,
        strict_mode: bool = False,
        apply_survival_fixes: bool = True,
        apply_outlier_fixes: bool = True,
    ):
        self.strict = strict_mode
        self.apply_survival_fixes = apply_survival_fixes
        self.apply_outlier_fixes  = apply_outlier_fixes

        # Initialize all components
        self.delist_db    = DelistingDatabase()
        self.index_tracker = IndexReconstitutionTracker()
        self.db           = DuckDBStorage()
        self.version_mgr  = EnhancedVersionManager()
        self.audit        = AuditTrail()
        self.reporter     = QualityReporter(audit_trail=self.audit)

        # Checkers
        self.gap_detector  = GapDetector(max_gap_days=5, strict=strict_mode)
        self.surv_detector = SurvivalBiasDetector(
            delist_db=self.delist_db,
            min_history_days=63,
            strict=strict_mode,
        )
        self.surv_remover  = SurvivalBiasRemover(
            delist_db=self.delist_db,
            apply_delist_returns=True,
            remove_post_delist=True,
            min_history_days=63,
        )
        self.missing_handler = MissingDataHandler(
            max_ffill_days=5,
            max_null_pct_row=0.80,
            max_null_pct_col=0.40,
            strict=strict_mode,
        )
        self.outlier_detector = OutlierDetector(
            methods=["price", "returns", "volume", "zscore", "iqr"],
            zscore_threshold=5.0,
            iqr_multiplier=3.0,
            max_return=0.50,
            strict=strict_mode,
        )

    # ── Main Entry Points ─────────────────────────────────────────────────────

    def run_full(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        contract: Optional[DataContract] = None,
        source_versions: Optional[List[str]] = None,
        promote_to: Optional[str] = None,
        print_report: bool = True,
        export_html: bool = False,
    ) -> tuple[pd.DataFrame, QualityReport]:
        """
        Run the complete data quality pipeline on a DataFrame.

        Returns:
            (cleaned_df, quality_report)
        """
        run_id = str(uuid.uuid4())[:8]
        report = QualityReport(
            run_id=run_id,
            dataset_name=dataset_name,
            started_at=datetime.now(),
            n_rows_input=len(df),
            n_nulls_before=int(df.select_dtypes(include=[np.number]).isna().sum().sum()),
        )
        if isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names:
            report.n_tickers_input = df.index.get_level_values("ticker").nunique()
        if isinstance(df.index, pd.MultiIndex) and "date" in df.index.names:
            report.n_dates_input = df.index.get_level_values("date").nunique()

        console.rule(f"[bold cyan]Data Quality Pipeline — {dataset_name} [{run_id}]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:

            # Step 1: Gap Detection
            task = progress.add_task("[cyan]Step 1/5: Gap Detection...", total=None)
            df = self.gap_detector.check(df, report)
            progress.update(task, description=f"[green]✓ Gap Detection ({len(report.issues)} issues)")

            # Step 2: Survival Bias Detection
            progress.add_task("[cyan]Step 2/5: Survival Bias Detection...", total=None)
            task = progress.tasks[-1].id
            df = self.surv_detector.check(df, report)
            progress.update(task, description=f"[green]✓ Survival Bias Detected ({report.n_survivorship_flags} flags)")

            # Step 3: Survival Bias Removal
            progress.add_task("[cyan]Step 3/5: Survival Bias Removal...", total=None)
            task = progress.tasks[-1].id
            if self.apply_survival_fixes:
                df = self.surv_remover.check(df, report)
            progress.update(task, description=f"[green]✓ Survival Bias Removed ({report.n_delisted_removed} delisted)")

            # Step 4: Missing Data
            progress.add_task("[cyan]Step 4/5: Missing Data & Outliers...", total=None)
            task = progress.tasks[-1].id
            df = self.missing_handler.check(df, report)
            if self.apply_outlier_fixes:
                df = self.outlier_detector.check(df, report)
            nulls_fixed = report.n_nulls_before - report.n_nulls_after
            progress.update(task, description=f"[green]✓ Missing/Outliers ({nulls_fixed:,} nulls fixed, {report.n_outliers_fixed:,} outliers)")

            # Step 5: Version & Audit
            progress.add_task("[cyan]Step 5/5: Versioning & Audit...", total=None)
            task = progress.tasks[-1].id

            report.completed_at     = datetime.now()
            report.n_rows_output    = len(df)
            report.n_nulls_after    = int(df.select_dtypes(include=[np.number]).isna().sum().sum())
            if isinstance(df.index, pd.MultiIndex) and "ticker" in df.index.names:
                report.n_tickers_output = df.index.get_level_values("ticker").nunique()

            # Save version
            version_id = self.version_mgr.save(
                df=df,
                dataset_name=f"{dataset_name}_clean",
                tags=["clean", "quality_checked"],
                source_versions=source_versions,
                transformation="data_quality_pipeline",
                contract=contract,
                quality_report=report,
            )
            self.version_mgr.store_quality_audit(version_id, report)

            if promote_to:
                self.version_mgr.promote(f"{dataset_name}_clean", version_id, promote_to)

            # Log to audit trail
            self.audit.log_run(report, pipeline_step="full_quality_pipeline", version_id=version_id)
            self.audit.log_schema_snapshot(df, dataset_name)

            progress.update(task, description=f"[green]✓ Versioned @{version_id[:30]}")

        # ── Report ─────────────────────────────────────────────────────────────
        if print_report:
            self.reporter.print_report(report, verbose=False)

        if export_html:
            html_path = self.reporter.export_html(report)
            console.print(f"[dim]HTML report: {html_path}[/dim]")

        return df, report

    # ── Module-Level Runners ──────────────────────────────────────────────────

    def check_only(
        self, df: pd.DataFrame, dataset_name: str
    ) -> QualityReport:
        """Run quality checks without modifying data."""
        run_id = str(uuid.uuid4())[:8]
        report = QualityReport(
            run_id=run_id, dataset_name=dataset_name,
            started_at=datetime.now(),
            n_rows_input=len(df),
        )
        self.gap_detector.check(df, report)
        self.surv_detector.check(df, report)
        MissingDataHandler(report_only=True).check(df, report)
        report.completed_at = datetime.now()
        self.audit.log_run(report, "check_only")
        return report

    def fix_missing(
        self, df: pd.DataFrame, dataset_name: str = "dataset"
    ) -> pd.DataFrame:
        """Apply missing data fixes only."""
        report = QualityReport(
            run_id=str(uuid.uuid4())[:8],
            dataset_name=dataset_name,
            started_at=datetime.now(),
            n_rows_input=len(df),
        )
        return self.missing_handler.check(df, report)

    def fix_outliers(
        self, df: pd.DataFrame, dataset_name: str = "dataset"
    ) -> pd.DataFrame:
        """Apply outlier fixes only."""
        report = QualityReport(
            run_id=str(uuid.uuid4())[:8],
            dataset_name=dataset_name,
            started_at=datetime.now(),
            n_rows_input=len(df),
        )
        return self.outlier_detector.check(df, report)

    def remove_survival_bias(
        self, df: pd.DataFrame, dataset_name: str = "dataset"
    ) -> pd.DataFrame:
        """Remove survival bias only."""
        report = QualityReport(
            run_id=str(uuid.uuid4())[:8],
            dataset_name=dataset_name,
            started_at=datetime.now(),
            n_rows_input=len(df),
        )
        df = self.surv_detector.check(df, report)
        return self.surv_remover.check(df, report)

    # ── Load + Clean ──────────────────────────────────────────────────────────

    def load_and_clean(
        self,
        dataset_name: str,
        tickers: Optional[List[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> tuple[pd.DataFrame, QualityReport]:
        """
        Load data from Phase 2 DuckDB, run full quality pipeline, return clean data.
        Convenience method for integration with pipeline.py.
        """
        logger.info(f"Loading {dataset_name} from storage")
        if dataset_name == "prices":
            df = self.db.get_prices(tickers=tickers, start=start, end=end)
            if "date" in df.columns and "ticker" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index(["date", "ticker"]).sort_index()
            contract = DataContract.for_prices()
        else:
            try:
                df = self.version_mgr.load(dataset_name)
            except FileNotFoundError:
                logger.error(f"Dataset '{dataset_name}' not found in storage")
                return pd.DataFrame(), QualityReport(
                    run_id="n/a", dataset_name=dataset_name,
                    started_at=datetime.now(), passed=False,
                )
            contract = None

        return self.run_full(
            df, dataset_name, contract=contract,
            source_versions=[dataset_name],
        )

    # ── Reporting ─────────────────────────────────────────────────────────────

    def show_dashboard(self, dataset_name: Optional[str] = None):
        """Show the quality trend dashboard."""
        self.reporter.print_trend_dashboard(dataset_name)

    def show_versions(self, dataset_name: str):
        """Show version history for a dataset."""
        versions = self.version_mgr.list_versions(dataset_name)
        if versions.empty:
            console.print(f"[yellow]No versions found for {dataset_name}[/yellow]")
            return

        from rich.table import Table
        table = Table(title=f"Version History: {dataset_name}")
        for col in versions.columns:
            table.add_column(col, no_wrap=True)
        for _, row in versions.iterrows():
            table.add_row(*[str(v)[:25] for v in row])
        console.print(table)

    def rollback(self, dataset_name: str, steps: int = 1) -> str:
        """Roll back a dataset to a previous version."""
        return self.version_mgr.rollback(dataset_name, steps)

    def register_delisting(
        self,
        ticker: str,
        date: str,
        delist_type: str = "UNKNOWN",
        return_pct: float = -1.0,
        reason: str = "",
    ):
        """Register a new delisting event."""
        self.delist_db.add_delisting(
            ticker=ticker,
            delist_date=date,
            delist_type=delist_type,
            delist_return=return_pct / 100.0,
            reason=reason,
        )
        logger.info(f"Registered delisting: {ticker} on {date}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Quant Agent — Data Quality Manager",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["full", "check", "missing", "outliers", "survival", "versions"],
        default="full",
        help=(
            "full      = Run complete quality pipeline\n"
            "check     = Detect issues only (no fixes)\n"
            "missing   = Fix missing data only\n"
            "outliers  = Fix outliers only\n"
            "survival  = Remove survival bias only\n"
            "versions  = Show version history\n"
        ),
    )
    parser.add_argument("--dataset",   default="prices", help="Dataset name to process")
    parser.add_argument("--tickers",   nargs="*",        help="Tickers to process")
    parser.add_argument("--start",     default=None,     help="Start date YYYY-MM-DD")
    parser.add_argument("--end",       default=None,     help="End date YYYY-MM-DD")
    parser.add_argument("--strict",    action="store_true", help="Strict mode (ERROR → FATAL)")
    parser.add_argument("--html",      action="store_true", help="Export HTML report")
    parser.add_argument("--promote",   default=None,     help="Promote to environment (e.g. production)")
    parser.add_argument("--report",    action="store_true", help="Show quality dashboard")
    parser.add_argument("--dashboard", action="store_true", help="Show quality trend dashboard")
    parser.add_argument("--rollback",  type=int, default=0, help="Rollback N versions")
    parser.add_argument(
        "--delist",
        nargs=4,
        metavar=("TICKER", "DATE", "TYPE", "RETURN_PCT"),
        help="Register delisting: TICKER DATE TYPE RETURN_PCT (e.g. ENRN 2001-12-02 BANKRUPTCY -100)"
    )
    args = parser.parse_args()

    qm = DataQualityManager(strict_mode=args.strict)

    if args.delist:
        ticker, date, dtype, ret = args.delist
        qm.register_delisting(ticker, date, dtype, float(ret))
        return

    if args.dashboard or args.report:
        qm.show_dashboard(args.dataset if args.dataset != "prices" else None)
        return

    if args.rollback > 0:
        new_ver = qm.rollback(args.dataset, args.rollback)
        console.print(f"[green]Rolled back to: {new_ver}[/green]")
        return

    if args.mode == "versions":
        qm.show_versions(args.dataset)
        return

    if args.mode == "full":
        clean_df, report = qm.load_and_clean(
            args.dataset, args.tickers, args.start, args.end
        )
        if args.html:
            qm.reporter.export_html(report)
        if args.promote:
            qm.version_mgr.promote(f"{args.dataset}_clean", "latest", args.promote)

    elif args.mode == "check":
        from data_pipeline.storage.duckdb_storage import DuckDBStorage
        db = DuckDBStorage()
        df = db.get_prices(tickers=args.tickers, start=args.start, end=args.end)
        if "date" in df.columns and "ticker" in df.columns:
            df = df.set_index(["date", "ticker"]).sort_index()
        report = qm.check_only(df, args.dataset)
        qm.reporter.print_report(report)

    else:
        console.print(f"[yellow]Mode '{args.mode}' not yet implemented in CLI[/yellow]")


if __name__ == "__main__":
    main()
EOF_QUANT_AGENT_FILE

# ── Final message ──────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║     ✅ Quant Agent — 전체 파일 생성 완료!                ║"
echo "║                                                          ║"
echo "║  Phase 2: Data Pipeline                                  ║"
echo "║    pipeline.py                                           ║"
echo "║    data_pipeline/ (collectors, processors, storage,      ║"
echo "║                    versioning)                           ║"
echo "║                                                          ║"
echo "║  Phase 3: Feature Engineering                            ║"
echo "║    feature_engine.py                                     ║"
echo "║    feature_engineering/ (technical, factors,             ║"
echo "║                          normalization, timeseries,      ║"
echo "║                          registry)                       ║"
echo "║                                                          ║"
echo "║  Phase 3: Data Quality                                   ║"
echo "║    data_quality_manager.py                               ║"
echo "║    data_quality/ (survival_bias, missing_outlier,        ║"
echo "║                   versioning, audit)                     ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  다음 단계:                                              ║"
echo "║    1. cp .env.template .env                              ║"
echo "║    2. (편집기로 .env에 API 키 입력)                      ║"
echo "║    3. pip install -r requirements.txt                    ║"
echo "║    4. python pipeline.py --mode full                     ║"
echo "║    5. python feature_engine.py --mode full               ║"
echo "║    6. python data_quality_manager.py --mode full         ║"
echo "╚══════════════════════════════════════════════════════════╝"
