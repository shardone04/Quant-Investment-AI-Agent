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

        df = df.copy()
        # Only reset_index if primary keys are not already columns
        if any(pk not in df.columns for pk in primary_keys):
            df = df.reset_index()
        # Drop accidental generic index column if it exists
        if "index" in df.columns and "date" in primary_keys:
            # keep date index, drop leftover generic index
            pass
        if "index" in df.columns and "index" not in primary_keys:
            df = df.drop(columns=["index"])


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
                # If schema-aware insert fails, DO NOT use SELECT * (it breaks when cols differ).
                logger.debug(f"Schema-aware insert failed; rebuilding table schema: {e}")
                try:
                    con.execute(f"DROP TABLE IF EXISTS {table_name}")
                    # Create table using current stage schema
                    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _stage LIMIT 0")
                    con.execute(f"INSERT INTO {table_name} SELECT * FROM _stage")
                except Exception as e2:
                    raise e2

            row_count = len(df)

        logger.info(f"  Upserted {row_count:,} rows → {table_name}")
        return row_count

    # ── Specific Writers ──────────────────────────────────────────────────────

    def write_prices(self, df: pd.DataFrame) -> int:
        # Ensure PK columns exist
        if "date" not in df.columns or "ticker" not in df.columns:
            df = df.reset_index()
            if "index" in df.columns and "date" not in df.columns:
                df = df.rename(columns={"index": "date"})

        # Normalize column names
        df.columns = [c.lower().replace("-", "_") for c in df.columns]

        # Keep PK + known feature columns (only those that exist)
        cols = [
            "date", "ticker",
            "open", "high", "low", "close", "adj_close", "volume",
            "returns_1d", "returns_5d", "log_returns",
            "sma_20", "sma_50", "sma_200", "rsi_14",
            "rvol_20d", "rvol_63d", "z_52w",
        ]
        available = [c for c in cols if c in df.columns]

        # Use replace strategy to avoid ON CONFLICT/EXCLUDED binder issues
        return self.upsert(df[available], "prices_daily", ["date", "ticker"], if_exists="replace")

    def write_macro(self, df: pd.DataFrame) -> int:
        # --- ensure date column exists and has no nulls ---
        if "date" not in df.columns:
            df = df.reset_index()
            if "index" in df.columns and "date" not in df.columns:
                df = df.rename(columns={"index": "date"})
        if "date" in df.columns:
            df = df.dropna(subset=["date"])
        # -------------------------------------------------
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
