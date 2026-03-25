"""
Audit Trail & Quality Reporting
================================
Immutable audit log for all data quality operations.
Provides Rich console reports and exportable HTML/JSON audit artifacts.
"""
from __future__ import annotations

import json
import numpy as np

class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

def _dumps(obj):
    return json.dumps(obj, cls=_NumpyEncoder)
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
            def _cv(v):
                """numpy 타입 → Python 기본 타입 강제 변환"""
                import numpy as np
                if isinstance(v, np.integer): return int(v)
                if isinstance(v, np.floating): return float(v)
                if isinstance(v, np.bool_): return bool(v)
                if isinstance(v, np.ndarray): return v.tolist()
                return v

            con.execute("""
                INSERT OR REPLACE INTO quality_runs VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, [
                _cv(report.run_id), _cv(report.dataset_name), _cv(pipeline_step),
                _cv(report.started_at), _cv(report.completed_at), _cv(duration),
                bool(report.passed),
                int(report.n_rows_input), int(report.n_rows_output),
                int(len(report.issues)), int(len(report.error_issues())),
                _cv(report.n_nulls_before), _cv(report.n_nulls_after),
                _cv(report.n_outliers_fixed),
                _cv(report.survival_bias_removed), _cv(report.n_delisted_removed),
                _cv(version_id),
                _dumps(report.summary_dict()),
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
                    _cv(pk), _cv(report.run_id),
                    _cv(issue.issue_id), _cv(issue.issue_type.value), _cv(issue.severity.value),
                    _cv(issue.dataset), _cv(issue.column), _cv(issue.ticker),
                    _cv(date_start), _cv(date_end), int(issue.n_affected) if issue.n_affected is not None else None,
                    _cv(issue.description), _cv(issue.action_taken.value),
                    _dumps(issue.metadata),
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
                _dumps(list(df.columns)),
                _dumps({c: str(t) for c, t in df.dtypes.items()}),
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
