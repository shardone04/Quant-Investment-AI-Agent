"""
scheduler.py — Quant AI Agent 자동 스케줄러
=============================================
스케줄:
  1. 매일 오전 09:00 (ET)  — 데이터 파이프라인 실행 + 전략 신호 생성
  2. 매일 오후 16:00 (ET)  — 최근 1개월 백테스트 + 결과 저장
  3. 매주 월요일 08:00 (ET) — 주간 성과 리포트 생성
  4. 매월 1일 07:00 (ET)   — 전략 가중치 재최적화

실행: python3 scheduler.py
      python3 scheduler.py --run-now daily_pipeline   # 특정 잡 즉시 실행
      python3 scheduler.py --list                     # 잡 목록 확인
"""

from __future__ import annotations
import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml

# ── .env 로드 ─────────────────────────────────────────────────────────────────
def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and "your_" not in val.lower():
            os.environ.setdefault(key, val)

_load_dotenv()

# ── APScheduler 임포트 ────────────────────────────────────────────────────────
try:
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.events import EVENT_JOB_EXECUTED, EVENT_JOB_ERROR
except ImportError:
    print("APScheduler 패키지가 필요합니다: pip install apscheduler")
    sys.exit(1)

# ── 로깅 설정 ─────────────────────────────────────────────────────────────────
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "scheduler.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("quant.scheduler")

# ── config.yml 로드 ───────────────────────────────────────────────────────────
def load_config(path: str = "config.yml") -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning("config.yml 없음 — 기본값 사용")
        return {}

CFG = load_config()
TIMEZONE = CFG.get("system", {}).get("scheduler", {}).get("timezone", "America/New_York")

# ─────────────────────────────────────────────────────────────────────────────
# 잡 구현
# ─────────────────────────────────────────────────────────────────────────────

def _run_main(mode: str, extra_args: list[str] | None = None) -> int:
    """main.py를 지정 모드로 서브프로세스 실행. 반환값: 종료 코드."""
    cmd = [sys.executable, "main.py", "--mode", mode, "--config", "config.yml"]
    if extra_args:
        cmd.extend(extra_args)
    logger.info("실행: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


# ── 잡 1: 매일 오전 9시 — 데이터 파이프라인 + 신호 생성 ──────────────────────
def job_daily_pipeline() -> None:
    """
    데이터 파이프라인 실행 + 전략 신호 생성.
    main.py --mode full 을 한 사이클만 실행.
    """
    logger.info("=" * 55)
    logger.info("  [JOB 1] 일일 데이터 파이프라인 + 신호 생성 시작")
    logger.info("  시각: %s (ET)", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 55)

    try:
        from data_pipeline.pipeline import DataPipeline
        import yaml as _yaml

        with open("config.yml") as f:
            cfg = _yaml.safe_load(f)

        universe_cfg = cfg.get("data", {}).get("universe", [])
        if isinstance(universe_cfg, dict):
            tickers = (
                list(universe_cfg.get("equities", []))
                + list(universe_cfg.get("etfs", []))
            )
        else:
            tickers = list(universe_cfg or [])

        logger.info("데이터 파이프라인 시작 | 티커 수: %d", len(tickers))
        pipeline = DataPipeline()

        # 가격 데이터 수집
        price_result = pipeline.run_prices(tickers)
        prices_df = price_result.get("prices")
        logger.info("  ✓ 가격 데이터 수집 완료 | 행 수: %d", len(prices_df) if prices_df is not None else 0)

        # 매크로 데이터 수집
        try:
            macro_result = pipeline.run_macro()
            logger.info("  ✓ FRED 매크로 데이터 수집 완료")
        except Exception as e:
            logger.warning("  ✗ FRED 수집 실패 (계속): %s", e)
            macro_result = {}

        # 뉴스 감성 데이터 수집
        try:
            news_result = pipeline.run_news()
            logger.info("  ✓ 뉴스 감성 데이터 수집 완료")
        except Exception as e:
            logger.warning("  ✗ 뉴스 수집 실패 (계속): %s", e)

        logger.info("[JOB 1] 완료 ✅")

    except Exception as e:
        logger.error("[JOB 1] 실패 ❌: %s", e, exc_info=True)
        raise


# ── 잡 2: 매일 오후 4시 — 최근 1개월 백테스트 + 결과 저장 ───────────────────
def job_daily_backtest() -> None:
    """
    최근 1개월 기간 백테스트 실행 후 results/에 저장.
    """
    logger.info("=" * 55)
    logger.info("  [JOB 2] 일일 백테스트 (최근 1개월) 시작")
    logger.info("  시각: %s (ET)", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 55)

    try:
        today     = datetime.now()
        end_date  = today.strftime("%Y-%m-%d")
        start_date = (today - timedelta(days=30)).strftime("%Y-%m-%d")

        output_dir = Path("results") / "backtest_daily" / today.strftime("%Y%m%d")
        output_dir.mkdir(parents=True, exist_ok=True)

        ret = _run_main(
            mode="backtest",
            extra_args=[
                "--start",  start_date,
                "--end",    end_date,
                "--output", str(output_dir),
            ],
        )

        if ret == 0:
            logger.info("[JOB 2] 백테스트 완료 ✅ | 저장: %s", output_dir)
        else:
            logger.error("[JOB 2] 백테스트 종료코드 %d ❌", ret)

    except Exception as e:
        logger.error("[JOB 2] 실패 ❌: %s", e, exc_info=True)
        raise


# ── 잡 3: 매주 월요일 오전 8시 — 주간 성과 리포트 ────────────────────────────
def job_weekly_report() -> None:
    """
    results/summary.csv 기반으로 주간 성과 리포트 (Markdown) 생성.
    """
    logger.info("=" * 55)
    logger.info("  [JOB 3] 주간 성과 리포트 생성 시작")
    logger.info("  시각: %s (ET)", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 55)

    try:
        import csv
        import json as _json

        today_str   = datetime.now().strftime("%Y%m%d")
        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / f"weekly_performance_report_{today_str}.md"
        summary_csv = Path("results") / "summary.csv"

        # summary.csv 로드
        rows: list[dict] = []
        if summary_csv.exists():
            with open(summary_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

        # 최근 7일 필터
        cutoff = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
        recent = [r for r in rows if r.get("date", "") >= cutoff]

        # 보고서 작성
        lines = [
            f"# 📈 Quant AI Agent — 주간 성과 리포트",
            f"",
            f"**생성일:** {datetime.now().strftime('%Y-%m-%d %H:%M')} (ET)",
            f"**분석 기간:** {cutoff} ~ {datetime.now().strftime('%Y-%m-%d')}",
            f"**데이터 출처:** results/summary.csv",
            f"",
            f"---",
            f"",
            f"## 전략별 누적 성과",
            f"",
            f"| 전략 | Sharpe | Total Return | Max Drawdown |",
            f"|------|--------|--------------|--------------|",
        ]

        by_strat: dict[str, list] = {}
        for r in recent:
            by_strat.setdefault(r["strategy"], []).append(r)

        for strat, strat_rows in sorted(by_strat.items()):
            sharpes = [float(r["sharpe_ratio"]) for r in strat_rows]
            rets    = [float(r["total_return"]) for r in strat_rows]
            mdds    = [float(r["max_drawdown"]) for r in strat_rows]
            avg_s   = sum(sharpes) / len(sharpes)
            avg_r   = sum(rets) / len(rets)
            avg_m   = sum(mdds) / len(mdds)
            lines.append(
                f"| {strat} | {avg_s:+.4f} | {avg_r:+.2f}% | {avg_m*100:+.2f}% |"
            )

        if not recent:
            lines.append("| (데이터 없음) | — | — | — |")

        lines += [
            f"",
            f"---",
            f"",
            f"## 실행 기록",
            f"",
            f"- 분석된 백테스트 기록 수: **{len(recent)}건**",
            f"- 고유 전략 수: **{len(by_strat)}개**",
            f"",
            f"---",
            f"",
            f"*이 리포트는 scheduler.py에 의해 자동 생성되었습니다.*",
        ]

        report_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("[JOB 3] 주간 리포트 저장 ✅ → %s", report_path)

    except Exception as e:
        logger.error("[JOB 3] 실패 ❌: %s", e, exc_info=True)
        raise


# ── 잡 4: 매월 1일 오전 7시 — 전략 가중치 재최적화 ──────────────────────────
def job_monthly_reoptimize() -> None:
    """
    전략 가중치 재최적화:
    results/summary.csv 에서 최근 성과를 기반으로 전략별 Sharpe 가중치를
    계산하고 config.yml 의 strategies.weights 를 갱신.
    """
    logger.info("=" * 55)
    logger.info("  [JOB 4] 월간 전략 가중치 재최적화 시작")
    logger.info("  시각: %s (ET)", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 55)

    try:
        import csv
        summary_csv = Path("results") / "summary.csv"
        if not summary_csv.exists():
            logger.warning("[JOB 4] summary.csv 없음 — 재최적화 건너뜀")
            return

        with open(summary_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        # 최근 30일 평균 Sharpe로 가중치 계산
        cutoff = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        recent = [r for r in rows if r.get("date", "") >= cutoff]

        if not recent:
            logger.warning("[JOB 4] 최근 30일 데이터 없음 — 재최적화 건너뜀")
            return

        sharpe_by_strat: dict[str, list[float]] = {}
        for r in recent:
            s = float(r.get("sharpe_ratio", 0))
            sharpe_by_strat.setdefault(r["strategy"], []).append(s)

        avg_sharpe = {
            k: max(sum(v) / len(v), 0.0)  # 음수 Sharpe → 0으로 처리
            for k, v in sharpe_by_strat.items()
        }

        total = sum(avg_sharpe.values()) or 1.0
        weights = {k: round(v / total, 4) for k, v in avg_sharpe.items()}

        # 가중치 합이 0이면 균등 배분
        if total == 0:
            n = len(weights) or 1
            weights = {k: round(1.0 / n, 4) for k in weights}

        logger.info("[JOB 4] 산출된 전략 가중치:")
        for strat, w in sorted(weights.items()):
            logger.info("  %-20s → %.4f", strat, w)

        # config.yml 갱신
        with open("config.yml", encoding="utf-8") as f:
            cfg_text = f.read()
            cfg = yaml.safe_load(cfg_text) or {}

        # strategies.weights 섹션 갱신
        if "strategies" not in cfg:
            cfg["strategies"] = {}
        cfg["strategies"]["weights"] = weights

        with open("config.yml", "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

        logger.info("[JOB 4] config.yml 전략 가중치 갱신 완료 ✅")

        # 재최적화 이력 저장
        history_path = Path("results") / "reoptimization_history.csv"
        write_header = not history_path.exists()
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            import csv as _csv
            writer = _csv.writer(f)
            if write_header:
                writer.writerow(["date"] + list(weights.keys()))
            writer.writerow([datetime.now().strftime("%Y-%m-%d")] + [weights.get(k, 0) for k in weights])

        logger.info("[JOB 4] 재최적화 이력 저장 → %s", history_path)

    except Exception as e:
        logger.error("[JOB 4] 실패 ❌: %s", e, exc_info=True)
        raise


# ─────────────────────────────────────────────────────────────────────────────
# 이벤트 리스너
# ─────────────────────────────────────────────────────────────────────────────

def _on_job_executed(event) -> None:
    logger.info("✅ 잡 완료: job_id=%s | 실행시각=%s", event.job_id, event.scheduled_run_time)


def _on_job_error(event) -> None:
    logger.error(
        "❌ 잡 오류: job_id=%s | 예외=%s",
        event.job_id,
        event.exception,
        exc_info=event.traceback,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 스케줄러 빌드 및 실행
# ─────────────────────────────────────────────────────────────────────────────

JOBS: dict[str, dict] = {
    "daily_pipeline": {
        "func":        job_daily_pipeline,
        "trigger":     CronTrigger(hour=9, minute=0, timezone=TIMEZONE),
        "description": "매일 09:00 ET — 데이터 수집 + 신호 생성",
    },
    "daily_backtest": {
        "func":        job_daily_backtest,
        "trigger":     CronTrigger(hour=16, minute=0, timezone=TIMEZONE),
        "description": "매일 16:00 ET — 최근 1개월 백테스트",
    },
    "weekly_report": {
        "func":        job_weekly_report,
        "trigger":     CronTrigger(day_of_week="mon", hour=8, minute=0, timezone=TIMEZONE),
        "description": "매주 월요일 08:00 ET — 주간 성과 리포트",
    },
    "monthly_reoptimize": {
        "func":        job_monthly_reoptimize,
        "trigger":     CronTrigger(day=1, hour=7, minute=0, timezone=TIMEZONE),
        "description": "매월 1일 07:00 ET — 전략 가중치 재최적화",
    },
}


def build_scheduler() -> BlockingScheduler:
    scheduler = BlockingScheduler(timezone=TIMEZONE)
    scheduler.add_listener(_on_job_executed, EVENT_JOB_EXECUTED)
    scheduler.add_listener(_on_job_error, EVENT_JOB_ERROR)

    for job_id, job_cfg in JOBS.items():
        scheduler.add_job(
            func=job_cfg["func"],
            trigger=job_cfg["trigger"],
            id=job_id,
            name=job_cfg["description"],
            max_instances=1,            # 동일 잡 중복 실행 방지
            coalesce=True,              # 누적된 실행 건을 1회로 합산
            misfire_grace_time=300,     # 5분 내 지연 실행 허용
            replace_existing=True,
        )
    return scheduler


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Quant AI Agent 자동 스케줄러")
    parser.add_argument(
        "--run-now",
        metavar="JOB_ID",
        help="특정 잡을 지금 즉시 실행 (스케줄 없이)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="등록된 잡 목록 출력 후 종료",
    )
    args = parser.parse_args()

    if args.list:
        print("\n등록된 스케줄 잡 목록:\n")
        for job_id, cfg in JOBS.items():
            print(f"  [{job_id}]")
            print(f"    설명:  {cfg['description']}")
            print(f"    트리거: {cfg['trigger']}")
            print()
        return

    if args.run_now:
        job_id = args.run_now
        if job_id not in JOBS:
            print(f"알 수 없는 job_id: '{job_id}'")
            print(f"사용 가능: {list(JOBS.keys())}")
            sys.exit(1)
        logger.info("즉시 실행 요청: %s", job_id)
        JOBS[job_id]["func"]()
        logger.info("즉시 실행 완료: %s", job_id)
        return

    # ── 정상 스케줄러 실행 ──
    scheduler = build_scheduler()

    logger.info("=" * 60)
    logger.info("  Quant AI Agent 스케줄러 시작")
    logger.info("  타임존: %s", TIMEZONE)
    logger.info("=" * 60)

    for job_id, cfg in JOBS.items():
        logger.info("  ✓ 등록: [%s] %s", job_id, cfg["description"])

    logger.info("")
    logger.info("  스케줄러 실행 중... (Ctrl+C로 종료)")
    logger.info("=" * 60)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("스케줄러 종료 요청 수신.")
        scheduler.shutdown(wait=False)
        logger.info("스케줄러 정상 종료.")


if __name__ == "__main__":
    main()
