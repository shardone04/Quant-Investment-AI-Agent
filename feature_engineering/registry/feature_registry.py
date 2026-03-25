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
