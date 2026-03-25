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
                INSERT OR REPLACE INTO dataset_versions (
                    version_id, dataset_name, semver, content_hash,
                    schema_hash, created_at, created_by,
                    row_count, col_count, file_size_bytes,
                    file_path, delta_path, tags,
                    quality_passed, quality_issues,
                    is_latest, is_promoted, promotion_env,
                    metadata, contract, changelog
                ) VALUES (
                    ?,?,?,?,
                    ?,?,?,
                    ?,?,?,
                    ?,?,?,
                    ?,?,
                    ?,FALSE,NULL,
                    ?,?,?
                )
            """, [
                version_id, dataset_name, str(semver), content_hash,  # 4
                schema_hash, datetime.now(), "pipeline",               # 3
                len(df), len(df.columns), file_size,                   # 3
                str(data_path), str(delta_path) if delta_path else None, json.dumps(tags or []),  # 3
                quality_passed, quality_issues,                        # 2
                True,                                                  # is_latest=? (1)
                json.dumps(metadata or {}),                            # 1
                json.dumps(contract.to_dict() if contract else {}),    # 1
                changelog,                                             # 1  → 총 ? 19개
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
