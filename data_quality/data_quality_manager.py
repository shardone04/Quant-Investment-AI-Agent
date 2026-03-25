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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
