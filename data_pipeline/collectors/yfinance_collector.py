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
