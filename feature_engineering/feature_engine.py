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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
