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
