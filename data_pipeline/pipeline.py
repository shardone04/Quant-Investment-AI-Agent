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
from dotenv import load_dotenv
load_dotenv()  # load .env into environment

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
        self.db.write_prices(features)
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
                # --- normalize date timezone for safe merges (make all naive) ---
                import pandas as pd
                def _tz_naive(df):
                    if df is None:
                        return None
                    if hasattr(df, "empty") and df.empty:
                        return df
                    if "date" not in df.columns:
                        return df
                    df = df.copy()
                    # coerce to UTC then drop tz -> datetime64[ns]
                    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
                    return df
                
                prices_df = _tz_naive(all_results["prices"].get("prices"))
                macro_df = _tz_naive(all_results["macro"].get("macro"))
                sent_df = _tz_naive(all_results.get("news", {}).get("daily"))
                fg_df = _tz_naive(all_results.get("altdata", {}).get("fear_greed"))
                pc_df = _tz_naive(all_results.get("altdata", {}).get("putcall_cboe"))
                # ---------------------------------------------------------------
                merged = self.processor.merge_all(
                    prices=prices_df,
                    macro=macro_df,
                    sentiment=sent_df,
                    altdata={
                        "fear_greed": fg_df,
                        "putcall": pc_df,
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
