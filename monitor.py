"""
monitor.py — Quant AI Agent 실시간 모니터
==========================================
기능:
  1. Alpaca Paper Trading 계좌 상태 조회
     (포지션, 현금, 총 자산, 오늘 손익)
  2. results/summary.csv 에서 최근 백테스트 결과 로드
  3. 현재 실제 성과 vs 백테스트 예상 성과 비교
  4. rich 라이브러리로 깔끔한 터미널 출력

실행: python3 monitor.py
"""

from __future__ import annotations
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

# ── 환경변수 로드 (.env) ──────────────────────────────────────────────────────
def load_dotenv(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        # 플레이스홀더는 설정하지 않음
        if "your_" not in val.lower() and key not in os.environ:
            os.environ[key] = val

load_dotenv()

# ── rich 임포트 ───────────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.columns import Columns
    from rich import box
    from rich.text import Text
    from rich.rule import Rule
except ImportError:
    print("rich 패키지가 필요합니다: pip install rich --break-system-packages")
    sys.exit(1)

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# 1. Alpaca 계좌 조회
# ─────────────────────────────────────────────────────────────────────────────

def fetch_alpaca_account():
    """Alpaca Paper Trading 계좌 정보 + 포지션 조회."""
    api_key    = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

    if not api_key or "your_" in api_key:
        return None, None, "ALPACA_API_KEY / ALPACA_SECRET_KEY 가 .env 에 설정되지 않았습니다."

    try:
        from alpaca.trading.client import TradingClient
    except ImportError:
        return None, None, "alpaca-py 미설치 — `pip install alpaca-py` 실행 후 재시도하세요."

    try:
        client = TradingClient(api_key=api_key, secret_key=secret_key, paper=True)
        account   = client.get_account()
        positions = client.get_all_positions()
        return account, positions, None
    except Exception as e:
        return None, None, str(e)


def render_account_panel(account, positions) -> None:
    """계좌 요약 + 포지션 테이블 출력."""

    # ── 계좌 요약 ──
    equity        = float(account.equity)
    cash          = float(account.cash)
    last_equity   = float(account.last_equity)
    pnl_today     = equity - last_equity
    pnl_pct_today = (pnl_today / last_equity * 100) if last_equity else 0.0

    pnl_color  = "green" if pnl_today >= 0 else "red"
    pnl_symbol = "▲" if pnl_today >= 0 else "▼"

    summary = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    summary.add_column("항목", style="bold cyan", no_wrap=True)
    summary.add_column("값", justify="right")

    summary.add_row("총 자산 (Equity)",   f"${equity:,.2f}")
    summary.add_row("현금 (Cash)",        f"${cash:,.2f}")
    summary.add_row("어제 자산 (Last)",   f"${last_equity:,.2f}")
    summary.add_row(
        "오늘 손익 (P&L)",
        Text(
            f"{pnl_symbol} ${abs(pnl_today):,.2f}  ({pnl_pct_today:+.2f}%)",
            style=pnl_color,
        ),
    )
    summary.add_row("계좌 상태",           str(account.status).upper())
    summary.add_row("포지션 수",           str(len(positions)))

    console.print(Panel(summary, title="[bold white]📊 Alpaca Paper Trading — 계좌 현황", border_style="blue"))

    # ── 포지션 테이블 ──
    if not positions:
        console.print("[dim]  보유 포지션 없음[/dim]\n")
        return

    pos_table = Table(
        title="📌 보유 포지션",
        box=box.ROUNDED,
        header_style="bold magenta",
        show_lines=False,
    )
    pos_table.add_column("Symbol",        style="bold", justify="center")
    pos_table.add_column("수량",           justify="right")
    pos_table.add_column("평균 단가",      justify="right")
    pos_table.add_column("현재가",         justify="right")
    pos_table.add_column("평가금액",       justify="right")
    pos_table.add_column("미실현 P&L",     justify="right")
    pos_table.add_column("P&L %",         justify="right")

    for pos in positions:
        upnl    = float(pos.unrealized_pl)
        upnl_pc = float(pos.unrealized_plpc) * 100
        color   = "green" if upnl >= 0 else "red"
        pos_table.add_row(
            pos.symbol,
            str(pos.qty),
            f"${float(pos.avg_entry_price):,.2f}",
            f"${float(pos.current_price):,.2f}",
            f"${float(pos.market_value):,.2f}",
            Text(f"${upnl:+,.2f}", style=color),
            Text(f"{upnl_pc:+.2f}%", style=color),
        )

    console.print(pos_table)
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# 2. summary.csv 로드
# ─────────────────────────────────────────────────────────────────────────────

def load_summary_csv(path: str = "results/summary.csv") -> list[dict]:
    """summary.csv 전체 로드, 없으면 빈 리스트 반환."""
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def get_latest_backtest(rows: list[dict]) -> dict[str, dict]:
    """가장 최근 날짜의 전략별 결과 반환."""
    if not rows:
        return {}
    latest_date = max(r["date"] for r in rows)
    latest = {r["strategy"]: r for r in rows if r["date"] == latest_date}
    return latest, latest_date


def render_backtest_panel(latest: dict, latest_date: str) -> None:
    """백테스트 결과 테이블 출력."""
    bt_table = Table(
        title=f"🧪 최근 백테스트 결과 ({latest_date})",
        box=box.ROUNDED,
        header_style="bold yellow",
    )
    bt_table.add_column("전략",           style="bold", justify="center")
    bt_table.add_column("Sharpe Ratio",   justify="right")
    bt_table.add_column("Total Return",   justify="right")
    bt_table.add_column("Max Drawdown",   justify="right")
    bt_table.add_column("평가",            justify="center")

    STRATEGY_ORDER = ["ensemble", "momentum", "mean_reversion", "factor", "ml"]

    for strat in STRATEGY_ORDER:
        row = latest.get(strat)
        if not row:
            continue
        sharpe = float(row["sharpe_ratio"])
        ret    = float(row["total_return"])
        mdd    = float(row["max_drawdown"])

        if sharpe >= 1.0:
            grade, grade_color = "✅ 양호", "green"
        elif sharpe >= 0.0:
            grade, grade_color = "🟡 보통", "yellow"
        else:
            grade, grade_color = "🔴 부진", "red"

        ret_color = "green" if ret >= 0 else "red"
        mdd_color = "green" if mdd >= -0.05 else ("yellow" if mdd >= -0.10 else "red")

        bt_table.add_row(
            strat,
            f"{sharpe:+.4f}",
            Text(f"{ret:+.2f}%", style=ret_color),
            Text(f"{mdd*100:+.2f}%", style=mdd_color),
            Text(grade, style=grade_color),
        )

    console.print(bt_table)
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# 3. 실제 vs 백테스트 비교
# ─────────────────────────────────────────────────────────────────────────────

def render_comparison(account, latest: dict) -> None:
    """실제 계좌 P&L vs 백테스트 예상 성과 비교 출력."""
    if account is None or not latest:
        console.print("[dim]비교 데이터 없음[/dim]\n")
        return

    equity      = float(account.equity)
    last_equity = float(account.last_equity)
    actual_pct  = (equity - last_equity) / last_equity * 100 if last_equity else 0.0

    # 백테스트 최우수 전략 (sharpe 기준)
    best_strat  = max(latest.values(), key=lambda r: float(r["sharpe_ratio"]))
    bt_ret      = float(best_strat["total_return"])
    bt_sharpe   = float(best_strat["sharpe_ratio"])
    bt_mdd      = float(best_strat["max_drawdown"]) * 100

    cmp_table = Table(
        title="🔍 실제 성과 vs 백테스트 예상 (최우수 전략 기준)",
        box=box.ROUNDED,
        header_style="bold white",
    )
    cmp_table.add_column("지표",              style="bold cyan", justify="left")
    cmp_table.add_column("실제 (Paper)",      justify="right")
    cmp_table.add_column(f"백테스트 ({best_strat['strategy']})", justify="right")
    cmp_table.add_column("차이",              justify="right")

    def delta_text(actual: float, backtest: float, higher_is_better: bool = True) -> Text:
        diff = actual - backtest
        better = diff >= 0 if higher_is_better else diff <= 0
        color = "green" if better else "red"
        sign  = "▲" if diff >= 0 else "▼"
        return Text(f"{sign} {abs(diff):.2f}", style=color)

    cmp_table.add_row(
        "오늘 수익률",
        Text(f"{actual_pct:+.2f}%", style="green" if actual_pct >= 0 else "red"),
        f"{bt_ret:+.2f}% (연간)",
        delta_text(actual_pct, bt_ret),
    )
    cmp_table.add_row(
        "Sharpe Ratio",
        "[dim]실시간 산출 불가[/dim]",
        f"{bt_sharpe:+.4f}",
        "[dim]—[/dim]",
    )
    cmp_table.add_row(
        "Max Drawdown",
        "[dim]실시간 산출 불가[/dim]",
        Text(f"{bt_mdd:+.2f}%", style="green" if bt_mdd >= -5 else "red"),
        "[dim]—[/dim]",
    )

    console.print(cmp_table)
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    console.print(Rule(f"[bold blue]Quant AI Agent Monitor  —  {now}[/bold blue]"))
    console.print()

    # ── 1. Alpaca 계좌 조회 ──
    console.print("[bold]1. Alpaca Paper Trading 계좌 조회 중...[/bold]")
    account, positions, err = fetch_alpaca_account()

    if err:
        console.print(f"[yellow]⚠  계좌 조회 실패: {err}[/yellow]")
        console.print("[dim]   → Alpaca 데모 데이터로 대체합니다.[/dim]\n")
        account   = None
        positions = []
    else:
        render_account_panel(account, positions)

    # ── 2. 백테스트 결과 로드 ──
    console.print("[bold]2. 백테스트 결과 로드 중 (results/summary.csv)...[/bold]")
    rows = load_summary_csv()

    if not rows:
        console.print("[yellow]⚠  results/summary.csv 없음 — 백테스트를 먼저 실행하세요.[/yellow]\n")
        latest      = {}
        latest_date = "N/A"
    else:
        latest, latest_date = get_latest_backtest(rows)
        render_backtest_panel(latest, latest_date)

    # ── 3. 실제 vs 백테스트 비교 ──
    console.print("[bold]3. 실제 성과 vs 백테스트 비교[/bold]")
    render_comparison(account, latest)

    # ── 요약 ──
    console.print(Rule("[dim]요약[/dim]"))
    if account:
        pnl_today = float(account.equity) - float(account.last_equity)
        pct_today = pnl_today / float(account.last_equity) * 100 if float(account.last_equity) else 0
        color = "green" if pnl_today >= 0 else "red"
        console.print(
            f"  계좌 오늘 손익: [{color}]{'+' if pnl_today >= 0 else ''}{pnl_today:,.2f} USD "
            f"({pct_today:+.2f}%)[/{color}]"
        )
    if latest:
        best = max(latest.values(), key=lambda r: float(r["sharpe_ratio"]))
        console.print(
            f"  최우수 백테스트 전략: [cyan]{best['strategy']}[/cyan] "
            f"(Sharpe {float(best['sharpe_ratio']):+.4f}, "
            f"Return {float(best['total_return']):+.2f}%)"
        )
    console.print(f"\n  [dim]업데이트: {now}[/dim]")
    console.print()


if __name__ == "__main__":
    main()
