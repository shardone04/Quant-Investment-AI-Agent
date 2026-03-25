#!/usr/bin/env bash
# ============================================================
#  Quant AI Agent — Phase 8 파일 생성 스크립트
#  실행: bash create_phase8_files.sh
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "🚀 Phase 8 통합 파일 생성 시작..."

echo "  📄 main.py 생성 중..."
cat > "main.py" << 'EOF_MAIN'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
Quant AI Agent — Phase 8: Main Entry Point
===========================================
실행 모드:
  live       : 실시간 트레이딩 모드
  backtest   : 백테스팅 모드
  dashboard  : 대시보드만 실행
  full       : 전체 파이프라인 (데이터수집→전략→리스크→주문)
"""

import argparse
import asyncio
import json
import logging
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
import numpy as np

# ─────────────────────────────────────────────
# NumpyEncoder : 모든 json.dumps에 적용
# ─────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    """NumPy/pandas 타입을 JSON 직렬화 가능하도록 변환."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        if hasattr(obj, "isoformat"):          # datetime / date
            return obj.isoformat()
        if hasattr(obj, "to_dict"):            # pandas DataFrame/Series
            return obj.to_dict()
        return super().default(obj)


# ─────────────────────────────────────────────
# 로깅 설정
# ─────────────────────────────────────────────
def setup_logging(log_level: str = "INFO", log_dir: str = "logs") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"quant_agent_{timestamp}.log"

    fmt = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("quant_agent.main")
    logger.info("로깅 초기화 완료 → %s", log_file)
    return logger


# ─────────────────────────────────────────────
# 설정 로드
# ─────────────────────────────────────────────
def load_config(config_path: str = "config.yml") -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일을 찾을 수 없습니다: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ─────────────────────────────────────────────
# 모듈 임포트 (지연 로딩 — 실행 모드에 따라 선택 로드)
# ─────────────────────────────────────────────
def import_data_pipeline(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 데이터 파이프라인 모듈 로딩...")
    try:
        from data_pipeline.collector import DataCollector
        from data_pipeline.fred_client import FREDClient
        from data_pipeline.news_collector import NewsCollector
        from data_pipeline.alt_data import AltDataCollector
        return {
            "collector": DataCollector(cfg),
            "fred": FREDClient(cfg),
            "news": NewsCollector(cfg),
            "alt_data": AltDataCollector(cfg),
        }
    except ImportError as e:
        logger.warning("데이터 파이프라인 임포트 실패 (일부 기능 비활성화): %s", e)
        return {}


def import_feature_engineering(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 피처 엔지니어링 모듈 로딩...")
    try:
        from feature_engineering.technical import TechnicalIndicators
        from feature_engineering.factors import FactorEngine
        from feature_engineering.normalizer import Normalizer
        return {
            "technical": TechnicalIndicators(cfg),
            "factors": FactorEngine(cfg),
            "normalizer": Normalizer(cfg),
        }
    except ImportError as e:
        logger.warning("피처 엔지니어링 임포트 실패: %s", e)
        return {}


def import_data_quality(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 데이터 품질 모듈 로딩...")
    try:
        from data_quality.survivorship import SurvivorshipBiasRemover
        from data_quality.outlier import OutlierHandler
        return {
            "survivorship": SurvivorshipBiasRemover(cfg),
            "outlier": OutlierHandler(cfg),
        }
    except ImportError as e:
        logger.warning("데이터 품질 임포트 실패: %s", e)
        return {}


def import_strategies(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 전략 모듈 로딩...")
    try:
        from strategies.momentum import MomentumStrategy
        from strategies.mean_reversion import MeanReversionStrategy
        from strategies.factor import FactorStrategy
        from strategies.ml_strategy import MLStrategy
        from strategies.ensemble import EnsembleStrategy
        return {
            "momentum": MomentumStrategy(cfg),
            "mean_reversion": MeanReversionStrategy(cfg),
            "factor": FactorStrategy(cfg),
            "ml": MLStrategy(cfg),
            "ensemble": EnsembleStrategy(cfg),
        }
    except ImportError as e:
        logger.warning("전략 임포트 실패: %s", e)
        return {}


def import_risk(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 리스크 모듈 로딩...")
    try:
        from risk.position_sizing import PositionSizer
        from risk.stop_loss import StopLossManager
        from risk.portfolio_risk import PortfolioRiskManager
        return {
            "position_sizer": PositionSizer(cfg),
            "stop_loss": StopLossManager(cfg),
            "portfolio_risk": PortfolioRiskManager(cfg),
        }
    except ImportError as e:
        logger.warning("리스크 임포트 실패: %s", e)
        return {}


def import_core(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] Claude AI Orchestrator 로딩...")
    try:
        from core.orchestrator import ClaudeOrchestrator
        return {"orchestrator": ClaudeOrchestrator(cfg)}
    except ImportError as e:
        logger.warning("Core Orchestrator 임포트 실패: %s", e)
        return {}


def import_backtesting(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 백테스팅 모듈 로딩...")
    try:
        from backtesting.engine import BacktestEngine
        from backtesting.performance import PerformanceAnalyzer
        from backtesting.optimizer import StrategyOptimizer
        from backtesting.report import ReportGenerator
        return {
            "engine": BacktestEngine(cfg),
            "performance": PerformanceAnalyzer(cfg),
            "optimizer": StrategyOptimizer(cfg),
            "report": ReportGenerator(cfg),
        }
    except ImportError as e:
        logger.warning("백테스팅 임포트 실패: %s", e)
        return {}


def import_dashboard(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 대시보드 모듈 로딩...")
    try:
        from dashboard.app import DashboardApp
        return {"app": DashboardApp(cfg)}
    except ImportError as e:
        logger.warning("대시보드 임포트 실패: %s", e)
        return {}


# ─────────────────────────────────────────────
# 실행 모드별 핸들러
# ─────────────────────────────────────────────

class QuantAgent:
    """전체 시스템 통합 오케스트레이터."""

    def __init__(self, cfg: dict, logger: logging.Logger) -> None:
        self.cfg = cfg
        self.logger = logger
        self._running = False
        self.modules: dict[str, Any] = {}

        # Graceful shutdown 시그널 등록
        signal.signal(signal.SIGINT, self._shutdown_handler)
        signal.signal(signal.SIGTERM, self._shutdown_handler)

    def _shutdown_handler(self, signum, frame) -> None:
        self.logger.info("종료 시그널 수신 (signal=%d) → Graceful shutdown 시작...", signum)
        self._running = False

    # ── 공통 초기화 ──────────────────────────────
    def _init_common(self) -> None:
        self.modules["data"] = import_data_pipeline(self.cfg, self.logger)
        self.modules["features"] = import_feature_engineering(self.cfg, self.logger)
        self.modules["quality"] = import_data_quality(self.cfg, self.logger)

    def _init_trading(self) -> None:
        self.modules["strategies"] = import_strategies(self.cfg, self.logger)
        self.modules["risk"] = import_risk(self.cfg, self.logger)
        self.modules["core"] = import_core(self.cfg, self.logger)

    # ── 데이터 파이프라인 실행 ────────────────────
    def run_data_pipeline(self) -> dict:
        self.logger.info("▶ 데이터 파이프라인 실행 중...")
        result: dict[str, Any] = {}

        if collector := self.modules.get("data", {}).get("collector"):
            universe = self.cfg.get("data", {}).get("universe", [])
            raw_data = collector.fetch(universe)
            result["raw"] = raw_data
            self.logger.info("  ✓ 시장 데이터 수집 완료 (%d 종목)", len(universe))

        if fred := self.modules.get("data", {}).get("fred"):
            macro_data = fred.fetch()
            result["macro"] = macro_data
            self.logger.info("  ✓ 매크로(FRED) 데이터 수집 완료")

        if news := self.modules.get("data", {}).get("news"):
            news_data = news.fetch(self.cfg.get("data", {}).get("universe", []))
            result["news"] = news_data
            self.logger.info("  ✓ 뉴스 데이터 수집 완료")

        return result

    # ── 피처 엔지니어링 ───────────────────────────
    def run_feature_engineering(self, raw_data: dict) -> dict:
        self.logger.info("▶ 피처 엔지니어링 실행 중...")
        result: dict[str, Any] = {}

        if technical := self.modules.get("features", {}).get("technical"):
            result["technical"] = technical.compute(raw_data.get("raw", {}))

        if factors := self.modules.get("features", {}).get("factors"):
            result["factors"] = factors.compute(raw_data.get("raw", {}))

        if quality_modules := self.modules.get("quality", {}):
            if survivorship := quality_modules.get("survivorship"):
                result = survivorship.filter(result)
            if outlier := quality_modules.get("outlier"):
                result = outlier.handle(result)

        if normalizer := self.modules.get("features", {}).get("normalizer"):
            result["normalized"] = normalizer.fit_transform(result)

        self.logger.info("  ✓ 피처 엔지니어링 완료")
        return result

    # ── 전략 신호 생성 ────────────────────────────
    def run_strategy_signals(self, features: dict) -> dict:
        self.logger.info("▶ 전략 신호 생성 중...")
        signals: dict[str, Any] = {}

        active_strategies = self.cfg.get("strategies", {}).get("active", [])
        strategy_modules = self.modules.get("strategies", {})

        for name in active_strategies:
            if strategy := strategy_modules.get(name):
                try:
                    signals[name] = strategy.generate_signals(features)
                    self.logger.info("  ✓ [%s] 신호 생성 완료", name)
                except Exception as e:
                    self.logger.error("  ✗ [%s] 신호 생성 실패: %s", name, e)

        # 앙상블 통합
        if ensemble := strategy_modules.get("ensemble"):
            signals["ensemble"] = ensemble.combine(signals)
            self.logger.info("  ✓ 앙상블 신호 통합 완료")

        return signals

    # ── 리스크 관리 ───────────────────────────────
    def run_risk_management(self, signals: dict, portfolio_state: dict) -> dict:
        self.logger.info("▶ 리스크 관리 실행 중...")
        orders: dict[str, Any] = {}
        risk_modules = self.modules.get("risk", {})

        if portfolio_risk := risk_modules.get("portfolio_risk"):
            risk_metrics = portfolio_risk.compute(portfolio_state)
            self.logger.info(
                "  포트폴리오 리스크 → VaR: %.2f%%, MDD: %.2f%%",
                risk_metrics.get("var_pct", 0) * 100,
                risk_metrics.get("mdd_pct", 0) * 100,
            )

            # VaR / MDD 한도 초과 시 신호 억제
            var_limit = self.cfg.get("risk", {}).get("var_limit", 0.02)
            mdd_limit = self.cfg.get("risk", {}).get("mdd_limit", 0.15)
            if risk_metrics.get("var_pct", 0) > var_limit:
                self.logger.warning("  ⚠ VaR 한도 초과 → 신규 포지션 억제")
                return orders
            if risk_metrics.get("mdd_pct", 0) > mdd_limit:
                self.logger.warning("  ⚠ MDD 한도 초과 → 신규 포지션 억제")
                return orders

        ensemble_signals = signals.get("ensemble", signals)
        if position_sizer := risk_modules.get("position_sizer"):
            sized = position_sizer.size(ensemble_signals, portfolio_state)
            orders["sized"] = sized

        if stop_loss := risk_modules.get("stop_loss"):
            orders["stop_loss_orders"] = stop_loss.generate(portfolio_state)

        self.logger.info("  ✓ 리스크 관리 완료 → %d 주문 생성", len(orders.get("sized", {})))
        return orders

    # ── Claude AI Orchestration ───────────────────
    def run_ai_orchestration(self, market_data: dict, signals: dict, orders: dict) -> dict:
        self.logger.info("▶ Claude AI Orchestration 실행 중...")
        if orchestrator := self.modules.get("core", {}).get("orchestrator"):
            try:
                result = orchestrator.analyze_and_decide(
                    market_data=market_data,
                    signals=signals,
                    proposed_orders=orders,
                )
                self.logger.info(
                    "  ✓ AI 결정 완료 → 체제: %s | 승인 주문: %d",
                    result.get("market_regime", "unknown"),
                    len(result.get("approved_orders", {})),
                )
                return result
            except Exception as e:
                self.logger.error("  ✗ AI Orchestration 실패: %s", e)
        return orders

    # ══════════════════════════════════════════════
    # 실행 모드 1: live
    # ══════════════════════════════════════════════
    def run_live(self) -> None:
        self.logger.info("=" * 60)
        self.logger.info("  실시간 트레이딩 모드 시작")
        self.logger.info("=" * 60)

        self._init_common()
        self._init_trading()

        update_interval = self.cfg.get("data", {}).get("update_interval_sec", 60)
        portfolio_state: dict = {}
        self._running = True

        self.logger.info("업데이트 주기: %ds | Ctrl+C로 종료", update_interval)

        while self._running:
            cycle_start = time.time()
            self.logger.info("─── 트레이딩 사이클 시작: %s ───", datetime.now().strftime("%H:%M:%S"))

            try:
                # 1) 데이터 수집
                raw_data = self.run_data_pipeline()

                # 2) 피처 엔지니어링
                features = self.run_feature_engineering(raw_data)

                # 3) 전략 신호
                signals = self.run_strategy_signals(features)

                # 4) 리스크 관리
                orders = self.run_risk_management(signals, portfolio_state)

                # 5) AI Orchestration
                final_decision = self.run_ai_orchestration(raw_data, signals, orders)

                # 6) 주문 실행 (Paper / Live)
                self._execute_orders(final_decision.get("approved_orders", {}))

                # 7) 포트폴리오 상태 갱신
                portfolio_state = self._update_portfolio_state(portfolio_state, final_decision)

                # 상태 로그
                self.logger.info(
                    "사이클 완료 | 소요: %.2fs | 포지션 수: %d",
                    time.time() - cycle_start,
                    len(portfolio_state.get("positions", {})),
                )

            except Exception as e:
                self.logger.error("트레이딩 사이클 오류: %s", e, exc_info=True)

            # 다음 사이클까지 대기
            elapsed = time.time() - cycle_start
            sleep_time = max(0.0, update_interval - elapsed)
            if sleep_time > 0 and self._running:
                time.sleep(sleep_time)

        self.logger.info("실시간 트레이딩 모드 종료.")

    def _execute_orders(self, orders: dict) -> None:
        broker_mode = self.cfg.get("broker", {}).get("mode", "paper")
        if not orders:
            return
        self.logger.info("  주문 실행 [%s 모드] → %d건", broker_mode.upper(), len(orders))
        for symbol, order in orders.items():
            self.logger.info(
                "    %s | side=%s | qty=%s | price=%s",
                symbol,
                order.get("side", "?"),
                order.get("quantity", "?"),
                order.get("price", "market"),
            )
            # TODO: 실제 브로커 API 연동 (Alpaca / IBKR 등)

    def _update_portfolio_state(self, state: dict, decision: dict) -> dict:
        approved = decision.get("approved_orders", {})
        positions = state.get("positions", {})
        for symbol, order in approved.items():
            if order.get("side") == "buy":
                positions[symbol] = order
            elif order.get("side") == "sell":
                positions.pop(symbol, None)
        state["positions"] = positions
        state["last_updated"] = datetime.now().isoformat()
        return state

    # ══════════════════════════════════════════════
    # 실행 모드 2: backtest
    # ══════════════════════════════════════════════
    def run_backtest(self, start_date: str, end_date: str, output_dir: str) -> None:
        self.logger.info("=" * 60)
        self.logger.info("  백테스팅 모드 시작 (%s ~ %s)", start_date, end_date)
        self.logger.info("=" * 60)

        self._init_common()
        self._init_trading()
        bt_modules = import_backtesting(self.cfg, self.logger)

        engine = bt_modules.get("engine")
        performance = bt_modules.get("performance")
        report_gen = bt_modules.get("report")

        if not engine:
            self.logger.error("백테스팅 엔진을 로드할 수 없습니다.")
            return

        # 백테스트 실행
        self.logger.info("백테스트 실행 중...")
        results = engine.run(
            start_date=start_date,
            end_date=end_date,
            strategies=self.modules.get("strategies", {}),
            risk_modules=self.modules.get("risk", {}),
        )
        self.logger.info("백테스트 완료.")

        # 성과 분석
        if performance:
            metrics = performance.analyze(results)
            self.logger.info("─── 백테스트 성과 요약 ───")
            self.logger.info("  총 수익률    : %+.2f%%", metrics.get("total_return", 0) * 100)
            self.logger.info("  연환산 수익률 : %+.2f%%", metrics.get("annualized_return", 0) * 100)
            self.logger.info("  샤프 비율    : %.3f", metrics.get("sharpe_ratio", 0))
            self.logger.info("  최대 낙폭    : %.2f%%", metrics.get("max_drawdown", 0) * 100)
            self.logger.info("  승률         : %.1f%%", metrics.get("win_rate", 0) * 100)

            # JSON 저장
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            metrics_path = Path(output_dir) / "backtest_metrics.json"
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, cls=NumpyEncoder, ensure_ascii=False)
            self.logger.info("성과 지표 저장 → %s", metrics_path)

        # 리포트 생성
        if report_gen:
            report_path = Path(output_dir) / "backtest_report.html"
            report_gen.generate(results, output_path=str(report_path))
            self.logger.info("리포트 생성 완료 → %s", report_path)

    # ══════════════════════════════════════════════
    # 실행 모드 3: dashboard
    # ══════════════════════════════════════════════
    def run_dashboard(self) -> None:
        self.logger.info("=" * 60)
        self.logger.info("  대시보드 모드 시작")
        self.logger.info("=" * 60)

        dash_modules = import_dashboard(self.cfg, self.logger)
        app = dash_modules.get("app")
        if not app:
            self.logger.error("대시보드 앱을 로드할 수 없습니다.")
            return

        host = self.cfg.get("dashboard", {}).get("host", "0.0.0.0")
        port = self.cfg.get("dashboard", {}).get("port", 8050)
        debug = self.cfg.get("dashboard", {}).get("debug", False)

        self.logger.info("대시보드 URL → http://%s:%d", host, port)
        app.run(host=host, port=port, debug=debug)

    # ══════════════════════════════════════════════
    # 실행 모드 4: full
    # ══════════════════════════════════════════════
    def run_full(self) -> None:
        self.logger.info("=" * 60)
        self.logger.info("  전체 파이프라인 모드 시작")
        self.logger.info("  (데이터수집 → 피처 → 전략 → 리스크 → 주문 → 대시보드)")
        self.logger.info("=" * 60)

        self._init_common()
        self._init_trading()

        # 백테스트 결과 기반 초기 검증
        self.logger.info("▶ 시스템 초기 검증 (워크포워드 테스트)...")
        bt_modules = import_backtesting(self.cfg, self.logger)
        if engine := bt_modules.get("engine"):
            validation_end = datetime.now()
            validation_start = validation_end - timedelta(days=30)
            validation_result = engine.run(
                start_date=validation_start.strftime("%Y-%m-%d"),
                end_date=validation_end.strftime("%Y-%m-%d"),
                strategies=self.modules.get("strategies", {}),
                risk_modules=self.modules.get("risk", {}),
            )
            self.logger.info("  초기 검증 완료 → 최근 30일 수익률: %+.2f%%",
                             validation_result.get("total_return", 0) * 100)

        # 대시보드를 백그라운드 스레드로 시작
        import threading
        dash_modules = import_dashboard(self.cfg, self.logger)
        if app := dash_modules.get("app"):
            host = self.cfg.get("dashboard", {}).get("host", "0.0.0.0")
            port = self.cfg.get("dashboard", {}).get("port", 8050)
            dash_thread = threading.Thread(
                target=lambda: app.run(host=host, port=port, debug=False),
                daemon=True,
                name="dashboard-thread",
            )
            dash_thread.start()
            self.logger.info("대시보드 백그라운드 실행 → http://%s:%d", host, port)

        # 실시간 트레이딩 루프 실행
        self.run_live()


# ─────────────────────────────────────────────
# CLI 인터페이스
# ─────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant-agent",
        description="Quant AI Agent — Claude 기반 알고리즘 트레이딩 시스템",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
실행 예시:
  python main.py --mode live
  python main.py --mode backtest --start 2022-01-01 --end 2024-12-31 --output results/
  python main.py --mode dashboard
  python main.py --mode full --config config.yml --log-level DEBUG
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["live", "backtest", "dashboard", "full"],
        default="dashboard",
        help="실행 모드 (기본값: dashboard)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yml",
        help="설정 파일 경로 (기본값: config.yml)",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2020-01-01",
        help="백테스트 시작일 YYYY-MM-DD (기본값: 2020-01-01)",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=datetime.now().strftime("%Y-%m-%d"),
        help="백테스트 종료일 YYYY-MM-DD (기본값: 오늘)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/",
        help="백테스트 결과 출력 디렉터리 (기본값: results/)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="로그 레벨 (기본값: INFO)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs/",
        help="로그 저장 디렉터리 (기본값: logs/)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="quant-agent 8.0.0",
    )
    return parser


# ─────────────────────────────────────────────
# 엔트리 포인트
# ─────────────────────────────────────────────
def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    logger = setup_logging(log_level=args.log_level, log_dir=args.log_dir)

    logger.info("╔══════════════════════════════════════════════════╗")
    logger.info("║         Quant AI Agent  v8.0.0                  ║")
    logger.info("║         Phase 8 — 최종 통합                      ║")
    logger.info("╚══════════════════════════════════════════════════╝")
    logger.info("모드: %s | 설정: %s", args.mode.upper(), args.config)

    # 설정 로드
    try:
        cfg = load_config(args.config)
        logger.info("설정 파일 로드 완료 → %s", args.config)
    except FileNotFoundError as e:
        logger.warning("%s → 기본 설정으로 계속합니다.", e)
        cfg = {}

    # 에이전트 생성 및 실행
    agent = QuantAgent(cfg=cfg, logger=logger)

    try:
        if args.mode == "live":
            agent.run_live()

        elif args.mode == "backtest":
            agent.run_backtest(
                start_date=args.start,
                end_date=args.end,
                output_dir=args.output,
            )

        elif args.mode == "dashboard":
            agent.run_dashboard()

        elif args.mode == "full":
            agent.run_full()

    except KeyboardInterrupt:
        logger.info("사용자 인터럽트 → 종료합니다.")
    except Exception as e:
        logger.critical("예상치 못한 오류 발생: %s", e, exc_info=True)
        return 1

    logger.info("Quant AI Agent 정상 종료.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
EOF_MAIN

echo "  📄 config.yml 생성 중..."
cat > "config.yml" << 'EOF_CONFIG'
# ============================================================
#  Quant AI Agent — 전체 시스템 설정 파일
#  Phase 8: 최종 통합
#  버전: 8.0.0
# ============================================================

# ────────────────────────────────────────────
# 1. 데이터 설정
# ────────────────────────────────────────────
data:
  # 투자 유니버스 (S&P 500 주요 종목 + ETF)
  universe:
    equities:
      - AAPL   # Apple
      - MSFT   # Microsoft
      - GOOGL  # Alphabet
      - AMZN   # Amazon
      - NVDA   # NVIDIA
      - META   # Meta Platforms
      - TSLA   # Tesla
      - JPM    # JPMorgan Chase
      - JNJ    # Johnson & Johnson
      - V      # Visa
      - UNH    # UnitedHealth
      - XOM    # ExxonMobil
      - PG     # Procter & Gamble
      - HD     # Home Depot
      - MA     # Mastercard
    etfs:
      - SPY    # S&P 500 ETF
      - QQQ    # Nasdaq-100 ETF
      - IWM    # Russell 2000 ETF
      - GLD    # Gold ETF
      - TLT    # 20Y Treasury ETF
      - VIX    # (참조용 — 직접 매매 불가)
    crypto:    # 선택적 활성화
      enabled: false
      symbols:
        - BTC-USD
        - ETH-USD

  # 데이터 기간
  history:
    start_date: "2015-01-01"
    end_date:   "today"          # "today" → 실행 시점 날짜 자동 설정
    warmup_days: 252             # 지표 계산 워밍업 기간 (1년)

  # 업데이트 주기
  update_interval_sec: 60        # live 모드 데이터 갱신 주기 (초)
  intraday_interval:  "5m"       # 분봉 데이터 주기 (1m / 5m / 15m / 1h)
  eod_update_time:    "16:30"    # 일봉 EOD 업데이트 시각 (ET)

  # 데이터 소스
  sources:
    market:    yfinance           # yfinance / alpaca / polygon
    macro:     fred               # FRED API
    news:      newsapi            # NewsAPI / Benzinga / Refinitiv
    alt_data:  quandl             # Quandl / Tiingo

  # API 키 (환경 변수 참조 권장)
  api_keys:
    fred:       "${FRED_API_KEY}"
    newsapi:    "${NEWSAPI_KEY}"
    quandl:     "${QUANDL_API_KEY}"
    alpaca:     "${ALPACA_API_KEY}"
    alpaca_secret: "${ALPACA_SECRET_KEY}"
    polygon:    "${POLYGON_API_KEY}"

  # 데이터 저장
  storage:
    backend:    timescaledb       # timescaledb / sqlite / parquet
    host:       "${DB_HOST:-localhost}"
    port:       5432
    database:   quant_agent
    user:       "${DB_USER:-postgres}"
    password:   "${DB_PASSWORD}"
    cache_dir:  "data/cache/"
    parquet_dir: "data/parquet/"

  # 데이터 품질
  quality:
    min_history_days: 252         # 최소 필요 히스토리 (종목 필터링)
    max_missing_pct:  0.02        # 최대 결측치 비율 (2%)
    survivorship_bias: true       # 생존편향 제거 활성화
    outlier_method:   iqr         # iqr / zscore / winsorize
    outlier_threshold: 3.0        # IQR 배수 / Z-score 임계값


# ────────────────────────────────────────────
# 2. 피처 엔지니어링 설정
# ────────────────────────────────────────────
features:
  technical_indicators:
    moving_averages:
      sma: [5, 10, 20, 50, 200]
      ema: [9, 21, 55]
      wma: [10, 20]
    momentum:
      rsi_period:   14
      macd_fast:    12
      macd_slow:    26
      macd_signal:  9
      stochastic_k: 14
      stochastic_d: 3
      williams_r:   14
      cci_period:   20
    volatility:
      bbands_period: 20
      bbands_std:    2.0
      atr_period:    14
      keltner_period: 20
    volume:
      obv: true
      vwap: true
      mfi_period: 14
      adl: true
    trend:
      adx_period: 14
      aroon_period: 25
      psar_af: 0.02
      psar_max: 0.2

  factors:
    value:
      - pe_ratio
      - pb_ratio
      - ps_ratio
      - ev_ebitda
    quality:
      - roe
      - roa
      - gross_margin
      - debt_to_equity
    momentum:
      - return_1m
      - return_3m
      - return_6m
      - return_12m
    size:
      - market_cap
      - log_market_cap
    low_volatility:
      - realized_vol_21d
      - realized_vol_63d
      - beta_1y

  normalization:
    method:        robust          # zscore / minmax / robust / rank
    lookback_days: 252
    cross_sectional: true          # 횡단면 정규화 (팩터 투자용)


# ────────────────────────────────────────────
# 3. 전략 설정
# ────────────────────────────────────────────
strategies:
  # 활성화할 전략 목록
  active:
    - momentum
    - mean_reversion
    - factor
    - ml
    - ensemble

  # 초기 가중치 (앙상블 시 사용, 합계 = 1.0)
  initial_weights:
    momentum:       0.25
    mean_reversion: 0.20
    factor:         0.25
    ml:             0.30

  # 가중치 동적 조정
  weight_update:
    method:       sharpe_weighted  # equal / sharpe_weighted / ir_weighted / kelly
    lookback_days: 63              # 가중치 계산 기간
    update_freq:  weekly           # daily / weekly / monthly

  # 모멘텀 전략
  momentum:
    lookback_periods: [21, 63, 126, 252]
    holding_period:   21            # 보유 기간 (영업일)
    top_n:            10            # 상위 N 종목 매수
    skip_recent_days: 5             # 최근 N일 제외 (단기 반전 회피)
    rebalance_freq:   monthly       # daily / weekly / monthly
    long_short:       false         # 롱-숏 전략 여부

  # 평균 회귀 전략
  mean_reversion:
    zscore_entry:    -2.0           # 진입 Z-score 임계값
    zscore_exit:     -0.5           # 청산 Z-score 임계값
    zscore_stop:     -3.5           # 손절 Z-score 임계값
    lookback_days:   20
    pairs_trading:   false
    bollinger_entry: true

  # 팩터 전략
  factor:
    factors:
      - value
      - quality
      - momentum
      - low_volatility
    combination:  equal_weight     # equal_weight / ic_weighted / pca
    rebalance_freq: monthly
    neutralize:
      sector:  true
      market:  true

  # ML 전략
  ml:
    models:
      - lightgbm
      - xgboost
      - random_forest
    ensemble_method: stacking       # voting / stacking / blending
    feature_selection:
      method:     shap              # shap / rfe / lasso
      top_k:      30
    training:
      lookback_years: 5
      validation_years: 1
      retrain_freq: monthly         # weekly / monthly / quarterly
      walk_forward: true
    prediction_horizon: 5           # 예측 기간 (영업일)
    threshold_long:   0.55          # 매수 신호 임계값
    threshold_short:  0.45          # 매도 신호 임계값

  # 앙상블
  ensemble:
    voting_method:    soft          # hard / soft / weighted
    meta_learner:     ridge         # ridge / lasso / logistic
    min_agreement:    0.6           # 최소 동의 비율 (신호 확신도 임계값)
    conflict_resolution: abstain    # abstain / majority / weighted


# ────────────────────────────────────────────
# 4. 리스크 설정
# ────────────────────────────────────────────
risk:
  # 포트폴리오 전체 한도
  portfolio:
    initial_capital:    1_000_000   # 초기 자본 (USD)
    max_leverage:       1.5         # 최대 레버리지 배율
    target_volatility:  0.15        # 목표 연환산 변동성 (15%)
    rebalance_threshold: 0.05       # 리밸런싱 임계값 (드리프트 5%)

  # VaR (Value at Risk)
  var:
    limit:              0.02        # 일일 VaR 한도 (자본의 2%)
    confidence:         0.99        # 신뢰수준 99%
    method:             historical  # historical / parametric / monte_carlo
    lookback_days:      252
    monte_carlo_sims:   10_000

  # MDD (Maximum Drawdown)
  drawdown:
    mdd_limit:          0.15        # 최대 허용 낙폭 (15%)
    daily_loss_limit:   0.03        # 일일 최대 손실 한도 (3%)
    recovery_mode:      true        # MDD 초과 시 포지션 축소 모드

  # 포지션 사이징
  position_sizing:
    method:             kelly       # equal / volatility / kelly / risk_parity
    kelly_fraction:     0.25        # Kelly fraction (풀 Kelly의 25%)
    max_position_pct:   0.10        # 단일 종목 최대 비중 (10%)
    min_position_pct:   0.01        # 단일 종목 최소 비중 (1%)
    max_sector_pct:     0.30        # 단일 섹터 최대 비중 (30%)

  # 손절 / 이익 실현
  stop_loss:
    method:             atr         # fixed / atr / trailing / volatility
    atr_multiplier:     2.0         # ATR 배수
    fixed_pct:          0.05        # 고정 손절 비율 (5%)
    trailing_pct:       0.08        # 트레일링 스탑 비율 (8%)
    take_profit_ratio:  2.0         # 손절 대비 이익 실현 비율 (R:R = 1:2)
    time_stop_days:     30          # 최대 보유 기간 (영업일)

  # 상관관계 리스크
  correlation:
    max_avg_correlation: 0.7        # 포트폴리오 내 평균 상관관계 한도
    lookback_days:       63
    shrinkage_method:    ledoit_wolf # ledoit_wolf / oas / identity

  # 유동성 필터
  liquidity:
    min_avg_volume:      1_000_000  # 최소 일평균 거래량 (주식 수)
    min_avg_dollar_vol:  5_000_000  # 최소 일평균 거래 대금 (USD)
    max_adv_pct:         0.01       # 일평균 거래량 대비 최대 주문 비율 (1%)


# ────────────────────────────────────────────
# 5. 브로커 설정
# ────────────────────────────────────────────
broker:
  mode:           paper             # paper / live / simulation
  provider:       alpaca            # alpaca / ibkr / td_ameritrade / interactive_brokers

  # Paper Trading (기본값)
  paper:
    base_url:     "https://paper-api.alpaca.markets"
    slippage_bps: 5                 # 슬리피지 (basis points)
    commission:   0.0               # 수수료 (Alpaca 무수수료)
    market_impact: true             # 시장 충격 비용 시뮬레이션

  # Live Trading (주의: 실제 자금 사용)
  live:
    base_url:     "https://api.alpaca.markets"
    confirm_orders: true            # 주문 전 확인 요구
    max_order_size: 10_000          # 단일 주문 최대 금액 (USD)

  # 주문 설정
  order:
    default_type: market            # market / limit / stop / stop_limit
    limit_offset_bps: 2             # 지정가 오프셋 (basis points)
    time_in_force:  day             # day / gtc / ioc / fok
    retry_attempts: 3
    retry_delay_sec: 1

  # 거래 시간 (ET 기준)
  trading_hours:
    market_open:    "09:30"
    market_close:   "16:00"
    pre_market:     false           # 프리마켓 거래 허용 여부
    after_hours:    false           # 애프터마켓 거래 허용 여부
    skip_holidays:  true


# ────────────────────────────────────────────
# 6. Claude AI 설정
# ────────────────────────────────────────────
claude_ai:
  # Anthropic API
  api_key:        "${ANTHROPIC_API_KEY}"
  model:          "claude-opus-4-5"     # claude-opus-4-5 / claude-sonnet-4-5
  max_tokens:     4096
  temperature:    0.1                   # 낮은 온도 = 결정론적 분석

  # 분석 주기
  analysis:
    market_regime_interval_min: 60      # 시장 체제 분석 주기 (분)
    strategy_review_interval_h: 24      # 전략 검토 주기 (시간)
    portfolio_review_interval_h: 4      # 포트폴리오 리뷰 주기 (시간)
    news_sentiment_interval_min: 30     # 뉴스 감성 분석 주기 (분)

  # 시장 체제 분류
  market_regime:
    regimes:
      - bull_trend        # 상승 추세
      - bear_trend        # 하락 추세
      - high_volatility   # 고변동성
      - low_volatility    # 저변동성
      - range_bound       # 횡보
      - crisis            # 위기 국면
    vix_thresholds:
      low:    15
      medium: 20
      high:   30
      crisis: 40
    regime_persistence_days: 5         # 체제 전환 최소 지속 기간

  # 전략 선택 로직
  strategy_selection:
    regime_strategy_map:
      bull_trend:       [momentum, factor]
      bear_trend:       [mean_reversion, factor]
      high_volatility:  [mean_reversion]
      low_volatility:   [momentum, factor, ml]
      range_bound:      [mean_reversion, ml]
      crisis:           []               # 전략 비활성화 (현금 보유)
    override_enabled: true              # AI가 전략 가중치 직접 조정 허용

  # 프롬프트 설정
  prompts:
    system_role: >
      당신은 글로벌 매크로 헤지펀드의 수석 포트폴리오 매니저입니다.
      퀀트 분석, 리스크 관리, 시장 체제 분석 전문가로서
      데이터 기반의 냉철한 투자 결정을 내립니다.
    context_window_trades: 20          # 최근 N건 거래 내역 컨텍스트 포함
    include_macro: true                # 매크로 데이터 포함 여부
    include_sentiment: true            # 감성 분석 결과 포함 여부

  # 비용 관리
  cost_control:
    max_daily_tokens:   500_000        # 일일 최대 토큰 사용량
    cache_responses:    true           # 동일 분석 캐싱
    cache_ttl_min:      15             # 캐시 유효 기간 (분)


# ────────────────────────────────────────────
# 7. 백테스팅 설정
# ────────────────────────────────────────────
backtesting:
  # 기본 기간
  default_start: "2018-01-01"
  default_end:   "today"

  # 비용 모델
  costs:
    commission_bps:  1.0             # 거래 수수료 (basis points)
    slippage_bps:    5.0             # 슬리피지 (basis points)
    borrow_rate_pa:  0.02            # 공매도 차입 비용 (연간 2%)
    tax_rate:        0.0             # 양도소득세 (0 = 세전 분석)

  # 실행 가정
  execution:
    fill_at:         open            # open / close / vwap
    partial_fill:    true            # 부분 체결 허용
    lookahead_bias:  false           # 미래 데이터 참조 방지

  # 성과 지표
  metrics:
    benchmark:       SPY             # 벤치마크 티커
    risk_free_rate:  0.05            # 무위험 수익률 (연간 5%)
    periods_per_year: 252            # 연간 거래일
    target_metrics:
      - total_return
      - annualized_return
      - sharpe_ratio
      - sortino_ratio
      - calmar_ratio
      - max_drawdown
      - win_rate
      - profit_factor
      - avg_trade_duration
      - turnover

  # 최적화
  optimization:
    method:          optuna          # grid / random / optuna / genetic
    n_trials:        200             # 최적화 시도 횟수
    n_jobs:          -1              # 병렬 처리 (-1 = CPU 전체)
    cv_folds:        5               # 교차 검증 폴드 수
    purge_days:      5               # 데이터 누출 방지 퍼지 기간

  # 워크-포워드 분석
  walk_forward:
    enabled:         true
    in_sample_years: 3
    out_sample_years: 1
    anchored:        false           # 앵커드 / 롤링 윈도우

  # 리포트
  report:
    output_dir:      "results/"
    formats:
      - html
      - json
    include_plots:   true
    tearsheet:       true            # QuantStats 스타일 티어시트


# ────────────────────────────────────────────
# 8. 대시보드 설정
# ────────────────────────────────────────────
dashboard:
  host:              "0.0.0.0"
  port:              8050
  debug:             false
  theme:             darkly          # darkly / cyborg / slate (Dash Bootstrap)

  # 새로고침 주기 (밀리초)
  refresh:
    portfolio_ms:    5_000           # 포트폴리오 현황
    signals_ms:      10_000          # 전략 신호
    risk_ms:         15_000          # 리스크 지표
    news_ms:         60_000          # 뉴스 피드
    charts_ms:       30_000          # 차트

  # 차트 설정
  charts:
    default_lookback_days: 252
    candlestick: true
    volume_overlay: true
    indicator_panels: 3              # 지표 하위 패널 수

  # 알림 설정
  alerts:
    enabled:         true
    channels:
      slack:
        enabled:     false
        webhook_url: "${SLACK_WEBHOOK_URL}"
      email:
        enabled:     false
        smtp_host:   "${SMTP_HOST}"
        smtp_port:   587
        from_addr:   "${ALERT_FROM_EMAIL}"
        to_addrs:    "${ALERT_TO_EMAIL}"
    triggers:
      mdd_breach:    true            # MDD 한도 초과 알림
      var_breach:    true            # VaR 한도 초과 알림
      signal_strong: true            # 강한 매수/매도 신호 알림
      regime_change: true            # 시장 체제 변화 알림


# ────────────────────────────────────────────
# 9. 시스템 설정
# ────────────────────────────────────────────
system:
  # 환경
  env:               development     # development / staging / production

  # 로깅
  logging:
    level:           INFO            # DEBUG / INFO / WARNING / ERROR
    dir:             "logs/"
    max_file_mb:     100
    backup_count:    10
    json_format:     false           # JSON 구조화 로깅 (ELK 연동용)

  # 성능
  performance:
    n_jobs:          -1              # 병렬 처리 워커 수 (-1 = 자동)
    use_gpu:         false           # GPU 가속 (ML 모델)
    memory_limit_gb: 8               # 최대 메모리 사용량

  # 헬스체크
  health:
    enabled:         true
    port:            8080
    interval_sec:    30

  # 스케줄러 (APScheduler)
  scheduler:
    timezone:        "America/New_York"
    jobs:
      eod_pipeline:
        cron:        "0 17 * * 1-5"   # 평일 오후 5시 (ET)
      weekly_retrain:
        cron:        "0 20 * * 5"     # 매주 금요일 오후 8시
      monthly_rebalance:
        cron:        "0 9 1 * *"      # 매월 1일 오전 9시
EOF_CONFIG

echo "  📄 docker-compose.yml 생성 중..."
cat > "docker-compose.yml" << 'EOF_COMPOSE'
# ============================================================
#  Quant AI Agent — Docker Compose 전체 실행 설정
#  Phase 8: 최종 통합
#  버전: 8.0.0
# ============================================================

version: "3.9"

# ────────────────────────────────────────────
# 공통 환경 변수 앵커
# ────────────────────────────────────────────
x-common-env: &common-env
  TZ: America/New_York
  PYTHONUNBUFFERED: "1"
  PYTHONDONTWRITEBYTECODE: "1"
  # 데이터 API
  FRED_API_KEY:        ${FRED_API_KEY}
  NEWSAPI_KEY:         ${NEWSAPI_KEY}
  QUANDL_API_KEY:      ${QUANDL_API_KEY}
  POLYGON_API_KEY:     ${POLYGON_API_KEY}
  # 브로커
  ALPACA_API_KEY:      ${ALPACA_API_KEY}
  ALPACA_SECRET_KEY:   ${ALPACA_SECRET_KEY}
  # AI
  ANTHROPIC_API_KEY:   ${ANTHROPIC_API_KEY}
  # DB
  DB_HOST:             timescaledb
  DB_PORT:             "5432"
  DB_USER:             ${DB_USER:-quant}
  DB_PASSWORD:         ${DB_PASSWORD}
  DB_NAME:             quant_agent
  DATABASE_URL:        postgresql://${DB_USER:-quant}:${DB_PASSWORD}@timescaledb:5432/quant_agent
  # 알림
  SLACK_WEBHOOK_URL:   ${SLACK_WEBHOOK_URL:-}
  SMTP_HOST:           ${SMTP_HOST:-}
  ALERT_FROM_EMAIL:    ${ALERT_FROM_EMAIL:-}
  ALERT_TO_EMAIL:      ${ALERT_TO_EMAIL:-}

# ────────────────────────────────────────────
# 공통 재시작 정책
# ────────────────────────────────────────────
x-restart-policy: &restart-policy
  restart: unless-stopped

# ────────────────────────────────────────────
# 공통 로깅 드라이버
# ────────────────────────────────────────────
x-logging: &default-logging
  logging:
    driver: json-file
    options:
      max-size: "50m"
      max-file: "5"
      tag:      "{{.Name}}/{{.ID}}"

# ============================================================
services:

  # ──────────────────────────────────────────
  # 1. TimescaleDB (PostgreSQL + 시계열 확장)
  # ──────────────────────────────────────────
  timescaledb:
    image: timescale/timescaledb:latest-pg16
    container_name: quant-timescaledb
    <<: *restart-policy
    <<: *default-logging
    environment:
      POSTGRES_USER:     ${DB_USER:-quant}
      POSTGRES_PASSWORD: ${DB_PASSWORD}
      POSTGRES_DB:       quant_agent
      TZ:                America/New_York
    ports:
      - "${DB_PORT:-5432}:5432"
    volumes:
      - timescaledb-data:/var/lib/postgresql/data
      - "./infra/db/init:/docker-entrypoint-initdb.d:ro"   # 초기화 SQL
      - "./infra/db/conf/postgresql.conf:/etc/postgresql/postgresql.conf:ro"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${DB_USER:-quant} -d quant_agent"]
      interval: 10s
      timeout:  5s
      retries:  10
      start_period: 30s
    command: >
      postgres
        -c shared_preload_libraries=timescaledb
        -c max_connections=200
        -c shared_buffers=512MB
        -c effective_cache_size=1536MB
        -c maintenance_work_mem=128MB
        -c checkpoint_completion_target=0.9
        -c wal_buffers=16MB
        -c default_statistics_target=100
        -c random_page_cost=1.1
        -c effective_io_concurrency=200
    networks:
      - quant-net

  # ──────────────────────────────────────────
  # 2. Redis (캐시 / 작업 큐 / Pub-Sub)
  # ──────────────────────────────────────────
  redis:
    image: redis:7-alpine
    container_name: quant-redis
    <<: *restart-policy
    <<: *default-logging
    ports:
      - "${REDIS_PORT:-6379}:6379"
    volumes:
      - redis-data:/data
      - "./infra/redis/redis.conf:/usr/local/etc/redis/redis.conf:ro"
    command: redis-server /usr/local/etc/redis/redis.conf --appendonly yes
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout:  5s
      retries:  5
      start_period: 10s
    networks:
      - quant-net

  # ──────────────────────────────────────────
  # 3. quant-agent (메인 트레이딩 엔진)
  # ──────────────────────────────────────────
  quant-agent:
    build:
      context:    .
      dockerfile: Dockerfile
      target:     production
      args:
        PYTHON_VERSION: "3.11"
        BUILD_DATE:     ${BUILD_DATE:-unknown}
        GIT_COMMIT:     ${GIT_COMMIT:-unknown}
    image: quant-agent:${VERSION:-latest}
    container_name: quant-agent
    <<: *restart-policy
    <<: *default-logging
    environment:
      <<: *common-env
      QUANT_MODE:     ${QUANT_MODE:-live}       # live / backtest / full
      CONFIG_PATH:    /app/config.yml
      LOG_LEVEL:      ${LOG_LEVEL:-INFO}
      LOG_DIR:        /app/logs
    ports:
      - "${HEALTH_PORT:-8080}:8080"             # 헬스체크 엔드포인트
    volumes:
      - "./config.yml:/app/config.yml:ro"
      - "./data:/app/data"
      - "./logs:/app/logs"
      - "./results:/app/results"
      - "./models:/app/models"                  # 학습된 ML 모델 저장
    depends_on:
      timescaledb:
        condition: service_healthy
      redis:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 30s
      timeout:  10s
      retries:  3
      start_period: 60s
    command: >
      python main.py
        --mode   ${QUANT_MODE:-live}
        --config /app/config.yml
        --log-level ${LOG_LEVEL:-INFO}
        --log-dir /app/logs
    deploy:
      resources:
        limits:
          cpus:   "${AGENT_CPU_LIMIT:-4.0}"
          memory: "${AGENT_MEM_LIMIT:-8G}"
        reservations:
          cpus:   "1.0"
          memory: "2G"
    networks:
      - quant-net

  # ──────────────────────────────────────────
  # 4. dashboard (Plotly Dash 대시보드)
  # ──────────────────────────────────────────
  dashboard:
    build:
      context:    .
      dockerfile: Dockerfile
      target:     production
    image: quant-agent:${VERSION:-latest}
    container_name: quant-dashboard
    <<: *restart-policy
    <<: *default-logging
    environment:
      <<: *common-env
      QUANT_MODE:  dashboard
      CONFIG_PATH: /app/config.yml
      LOG_LEVEL:   ${LOG_LEVEL:-INFO}
      LOG_DIR:     /app/logs
    ports:
      - "${DASHBOARD_PORT:-8050}:8050"
    volumes:
      - "./config.yml:/app/config.yml:ro"
      - "./data:/app/data:ro"
      - "./results:/app/results:ro"
      - "./logs:/app/logs"
    depends_on:
      timescaledb:
        condition: service_healthy
      redis:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8050/"]
      interval: 30s
      timeout:  10s
      retries:  3
      start_period: 45s
    command: >
      python main.py
        --mode   dashboard
        --config /app/config.yml
        --log-level ${LOG_LEVEL:-INFO}
        --log-dir /app/logs
    deploy:
      resources:
        limits:
          cpus:   "2.0"
          memory: "4G"
        reservations:
          cpus:   "0.5"
          memory: "1G"
    networks:
      - quant-net

  # ──────────────────────────────────────────
  # 5. backtest-runner (백테스트 전용, 필요 시 수동 실행)
  # ──────────────────────────────────────────
  backtest-runner:
    build:
      context:    .
      dockerfile: Dockerfile
      target:     production
    image: quant-agent:${VERSION:-latest}
    container_name: quant-backtest
    profiles:
      - backtest                                # docker compose --profile backtest up
    environment:
      <<: *common-env
      QUANT_MODE:   backtest
      CONFIG_PATH:  /app/config.yml
      LOG_LEVEL:    ${LOG_LEVEL:-INFO}
      LOG_DIR:      /app/logs
      BT_START:     ${BT_START:-2018-01-01}
      BT_END:       ${BT_END:-2024-12-31}
      BT_OUTPUT:    /app/results/backtest
    volumes:
      - "./config.yml:/app/config.yml:ro"
      - "./data:/app/data"
      - "./results:/app/results"
      - "./logs:/app/logs"
      - "./models:/app/models"
    depends_on:
      timescaledb:
        condition: service_healthy
    command: >
      python main.py
        --mode    backtest
        --config  /app/config.yml
        --start   ${BT_START:-2018-01-01}
        --end     ${BT_END:-2024-12-31}
        --output  /app/results/backtest
        --log-level ${LOG_LEVEL:-INFO}
        --log-dir /app/logs
    deploy:
      resources:
        limits:
          cpus:   "8.0"
          memory: "16G"
    networks:
      - quant-net
    restart: "no"                               # 백테스트 완료 후 자동 재시작 없음

  # ──────────────────────────────────────────
  # 6. pgadmin (DB 관리 UI, 개발 환경용)
  # ──────────────────────────────────────────
  pgadmin:
    image: dpage/pgadmin4:latest
    container_name: quant-pgadmin
    profiles:
      - dev                                     # docker compose --profile dev up
    <<: *restart-policy
    environment:
      PGADMIN_DEFAULT_EMAIL:    ${PGADMIN_EMAIL:-admin@quant.local}
      PGADMIN_DEFAULT_PASSWORD: ${PGADMIN_PASSWORD:-admin}
      PGADMIN_CONFIG_SERVER_MODE: "False"
      TZ: America/New_York
    ports:
      - "${PGADMIN_PORT:-5050}:80"
    volumes:
      - pgadmin-data:/var/lib/pgadmin
    depends_on:
      timescaledb:
        condition: service_healthy
    networks:
      - quant-net
    <<: *default-logging

  # ──────────────────────────────────────────
  # 7. prometheus (메트릭 수집, 모니터링용)
  # ──────────────────────────────────────────
  prometheus:
    image: prom/prometheus:latest
    container_name: quant-prometheus
    profiles:
      - monitoring
    <<: *restart-policy
    <<: *default-logging
    ports:
      - "${PROMETHEUS_PORT:-9090}:9090"
    volumes:
      - "./infra/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro"
      - prometheus-data:/prometheus
    command:
      - "--config.file=/etc/prometheus/prometheus.yml"
      - "--storage.tsdb.path=/prometheus"
      - "--storage.tsdb.retention.time=30d"
      - "--web.console.libraries=/usr/share/prometheus/console_libraries"
      - "--web.console.templates=/usr/share/prometheus/consoles"
    networks:
      - quant-net

  # ──────────────────────────────────────────
  # 8. grafana (메트릭 시각화, 모니터링용)
  # ──────────────────────────────────────────
  grafana:
    image: grafana/grafana:latest
    container_name: quant-grafana
    profiles:
      - monitoring
    <<: *restart-policy
    <<: *default-logging
    ports:
      - "${GRAFANA_PORT:-3000}:3000"
    environment:
      GF_SECURITY_ADMIN_USER:     ${GRAFANA_USER:-admin}
      GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_PASSWORD:-admin}
      GF_INSTALL_PLUGINS:         grafana-clock-panel,grafana-simple-json-datasource
      TZ: America/New_York
    volumes:
      - grafana-data:/var/lib/grafana
      - "./infra/grafana/dashboards:/etc/grafana/provisioning/dashboards:ro"
      - "./infra/grafana/datasources:/etc/grafana/provisioning/datasources:ro"
    depends_on:
      - prometheus
    networks:
      - quant-net


# ============================================================
# Volumes
# ============================================================
volumes:
  timescaledb-data:
    driver: local
    driver_opts:
      type:   none
      o:      bind
      device: "${DATA_DIR:-./volumes/timescaledb}"

  redis-data:
    driver: local
    driver_opts:
      type:   none
      o:      bind
      device: "${DATA_DIR:-./volumes/redis}"

  pgadmin-data:
    driver: local

  prometheus-data:
    driver: local

  grafana-data:
    driver: local


# ============================================================
# Networks
# ============================================================
networks:
  quant-net:
    driver: bridge
    ipam:
      config:
        - subnet: "172.28.0.0/16"
    labels:
      project: "quant-agent"
      phase:   "8"
EOF_COMPOSE

echo "  📄 Dockerfile 생성 중..."
cat > "Dockerfile" << 'EOF_DOCKER'
# ============================================================
#  Quant AI Agent — Dockerfile
#  Phase 8: 최종 통합
#  Base: Python 3.11-slim (Debian Bookworm)
#  Multi-stage build: builder → production / development
# ============================================================

ARG PYTHON_VERSION=3.11
ARG BUILD_DATE=unknown
ARG GIT_COMMIT=unknown

# ────────────────────────────────────────────
# Stage 1: base
#   공통 OS 패키지 + 비루트 사용자 설정
# ────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim-bookworm AS base

# 레이블 (OCI 표준)
LABEL org.opencontainers.image.title="Quant AI Agent" \
      org.opencontainers.image.description="Claude 기반 알고리즘 트레이딩 시스템 — Phase 8" \
      org.opencontainers.image.version="8.0.0" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      maintainer="quant-agent"

# 환경 변수 (Python)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    TZ=America/New_York

# 타임존 설정
RUN ln -snf /usr/share/zoneinfo/${TZ} /etc/localtime \
    && echo ${TZ} > /etc/timezone

# 시스템 패키지 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    # 빌드 도구
    build-essential \
    gcc \
    g++ \
    gfortran \
    # 과학 계산 라이브러리
    libopenblas-dev \
    liblapack-dev \
    libffi-dev \
    libssl-dev \
    # DB 클라이언트
    libpq-dev \
    postgresql-client \
    # 유틸리티
    curl \
    wget \
    git \
    ca-certificates \
    tzdata \
    # 런타임 의존성
    libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 비루트 사용자 생성 (보안)
RUN groupadd --gid 1000 quant \
    && useradd --uid 1000 --gid quant --shell /bin/bash --create-home quant

# 작업 디렉터리
WORKDIR /app

# ────────────────────────────────────────────
# Stage 2: builder
#   Python 의존성 빌드 (휠 캐시)
# ────────────────────────────────────────────
FROM base AS builder

# pip / wheel / setuptools 최신화
RUN pip install --upgrade pip wheel setuptools

# requirements 먼저 복사 (캐시 레이어 최적화)
COPY requirements.txt .

# 휠 빌드 (바이너리 패키지 캐싱)
RUN pip wheel \
    --no-cache-dir \
    --wheel-dir /wheels \
    -r requirements.txt

# ────────────────────────────────────────────
# Stage 3: production
#   최종 실행 이미지 (최소 사이즈)
# ────────────────────────────────────────────
FROM base AS production

# 빌드 메타데이터 ARG 재선언
ARG BUILD_DATE
ARG GIT_COMMIT

ENV BUILD_DATE=${BUILD_DATE} \
    GIT_COMMIT=${GIT_COMMIT} \
    QUANT_ENV=production \
    CONFIG_PATH=/app/config.yml \
    LOG_DIR=/app/logs \
    DATA_DIR=/app/data \
    RESULTS_DIR=/app/results \
    MODELS_DIR=/app/models

# builder 스테이지에서 휠 복사 후 설치
COPY --from=builder /wheels /wheels
RUN pip install \
    --no-cache-dir \
    --no-index \
    --find-links /wheels \
    /wheels/*.whl \
    && rm -rf /wheels

# 디렉터리 생성 및 권한 설정
RUN mkdir -p \
    /app/logs \
    /app/data/cache \
    /app/data/parquet \
    /app/results/backtest \
    /app/models \
    && chown -R quant:quant /app

# 소스 코드 복사
COPY --chown=quant:quant . /app/

# setup.py 설치 (editable 아닌 일반 설치)
RUN pip install --no-cache-dir -e . 2>/dev/null || true

# 불필요한 파일 제거 (이미지 경량화)
RUN find /app -type f -name "*.pyc" -delete \
    && find /app -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && find /app -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true \
    && find /app -name ".git" -exec rm -rf {} + 2>/dev/null || true \
    && find /app -name "tests" -type d -exec rm -rf {} + 2>/dev/null || true \
    && find /app -name "*.md" ! -name "README.md" -delete 2>/dev/null || true

# 비루트 사용자로 전환
USER quant

# 포트 노출
EXPOSE 8050   
# Plotly Dash 대시보드
EXPOSE 8080   
# 헬스체크 HTTP 엔드포인트

# 헬스체크
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# 기본 실행 명령
ENTRYPOINT ["python", "main.py"]
CMD ["--mode", "live", "--config", "/app/config.yml"]

# ────────────────────────────────────────────
# Stage 4: development
#   개발 환경 (테스트 도구 + 주피터 포함)
# ────────────────────────────────────────────
FROM production AS development

# root로 전환하여 개발 도구 설치
USER root

ENV QUANT_ENV=development

RUN pip install --no-cache-dir \
    # 테스트
    pytest==7.4.4 \
    pytest-asyncio==0.23.3 \
    pytest-cov==4.1.0 \
    pytest-mock==3.12.0 \
    hypothesis==6.92.1 \
    # 코드 품질
    black==23.12.1 \
    isort==5.13.2 \
    flake8==7.0.0 \
    mypy==1.8.0 \
    pylint==3.0.3 \
    # 디버깅 / 프로파일링
    ipython==8.18.1 \
    ipdb==0.13.13 \
    line-profiler==4.1.2 \
    memory-profiler==0.61.0 \
    # 주피터
    jupyter==1.0.0 \
    jupyterlab==4.0.10 \
    nbformat==5.9.2 \
    # 문서화
    sphinx==7.2.6 \
    sphinx-rtd-theme==2.0.0

# 개발용 디렉터리
RUN mkdir -p /app/notebooks /app/tests \
    && chown -R quant:quant /app/notebooks /app/tests

USER quant

# 주피터 포트 추가 노출
EXPOSE 8888

# 개발 모드 기본 명령 (대시보드 + 디버그)
CMD ["--mode", "dashboard", "--config", "/app/config.yml", "--log-level", "DEBUG"]
EOF_DOCKER

echo "  📄 requirements.txt 생성 중..."
cat > "requirements.txt" << 'EOF_REQS'
# ============================================================
#  Quant AI Agent — 전체 패키지 목록
#  Phase 8: 최종 통합 (Phase 1~8 모든 의존성 통합)
#  Python 3.11 기준 버전 고정
#  최종 업데이트: 2024-12
# ============================================================

# ────────────────────────────────────────────
# [Phase 1] 데이터 파이프라인
# ────────────────────────────────────────────

# 시장 데이터
yfinance==0.2.36
pandas-datareader==0.10.0
alpha-vantage==2.3.1
polygon-api-client==1.13.4

# 브로커 API
alpaca-py==0.20.0

# 매크로 데이터 (FRED)
fredapi==0.5.1

# 뉴스 / 감성
newsapi-python==0.2.7
transformers==4.37.2           # FinBERT 감성 분석
torch==2.1.2                   # transformers 백엔드
tokenizers==0.15.1

# 대안 데이터
quandl==3.7.0
pandas-market-calendars==4.3.1 # 거래일 캘린더

# HTTP 클라이언트
requests==2.31.0
httpx==0.26.0
aiohttp==3.9.1
websockets==12.0

# HTML 파싱 (뉴스 크롤링)
beautifulsoup4==4.12.3
lxml==5.1.0

# ────────────────────────────────────────────
# [Phase 2] 피처 엔지니어링
# ────────────────────────────────────────────

# 핵심 데이터 처리
numpy==1.26.3
pandas==2.1.4
scipy==1.11.4

# 기술 지표
ta==0.11.0                     # Technical Analysis library
ta-lib==0.4.28                 # TA-Lib (C 라이브러리 필요)
pandas-ta==0.3.14b
finta==1.3

# 팩터 / 퀀트 분석
quantstats==0.0.62
pyfolio-reloaded==0.9.5
alphalens-reloaded==0.4.3

# 통계
statsmodels==0.14.1
arch==6.3.0                    # GARCH 변동성 모델
pykalman==0.9.7                # 칼만 필터

# ────────────────────────────────────────────
# [Phase 3] 데이터 품질
# ────────────────────────────────────────────

# 이상치 처리
scikit-learn==1.4.0
pyod==1.1.3                    # Outlier Detection
imbalanced-learn==0.11.0

# 데이터 검증
great-expectations==0.18.8
pandera==0.18.0
pydantic==2.5.3

# ────────────────────────────────────────────
# [Phase 4] 전략
# ────────────────────────────────────────────

# ML 모델
lightgbm==4.2.0
xgboost==2.0.3
catboost==1.2.3
scikit-learn==1.4.0            # 중복 선언 — pip이 최신 버전 사용

# 딥러닝 (시계열)
# torch 는 Phase 1에서 선언
pytorch-forecasting==1.0.0
tslearn==0.6.3

# 최적화 / 수치해석
cvxpy==1.4.1                   # 볼록 최적화 (포트폴리오)
scipy==1.11.4                  # 중복 — pip 무시
pyportfolioopt==1.5.5

# ────────────────────────────────────────────
# [Phase 5] 리스크 관리
# ────────────────────────────────────────────

# 리스크 계산
riskfolio-lib==5.1.0
empyrical==0.5.5
ffn==0.3.6

# 공분산 추정
scikit-learn==1.4.0            # LedoitWolf, OAS
# scipy 포함

# ────────────────────────────────────────────
# [Phase 6] Core / Claude AI Orchestrator
# ────────────────────────────────────────────

# Anthropic API
anthropic==0.23.1

# 비동기
asyncio-throttle==1.0.2
tenacity==8.2.3                # 재시도 로직
circuitbreaker==1.4.0

# 캐싱
redis==5.0.1
hiredis==2.3.2                 # Redis C 파서 (속도 향상)
diskcache==5.6.3

# 작업 스케줄링
apscheduler==3.10.4
celery==5.3.6                  # 분산 작업 큐 (선택적)

# ────────────────────────────────────────────
# [Phase 7] 백테스팅
# ────────────────────────────────────────────

# 백테스팅 엔진
backtrader==1.9.78.123
vectorbt==0.26.1
zipline-reloaded==3.0.3

# 성과 분석
quantstats==0.0.62             # 중복 — pip 무시
pyfolio-reloaded==0.9.5        # 중복 — pip 무시

# 최적화
optuna==3.5.0
hyperopt==0.2.7
ray[tune]==2.9.1               # 분산 하이퍼파라미터 튜닝

# 리포트 생성
jinja2==3.1.3
weasyprint==60.2               # HTML→PDF
nbconvert==7.14.0

# ────────────────────────────────────────────
# [Phase 8] 대시보드 / 통합
# ────────────────────────────────────────────

# Plotly / Dash
plotly==5.18.0
dash==2.14.2
dash-bootstrap-components==1.5.0
dash-core-components==2.0.0
dash-html-components==2.0.0
dash-table==5.0.0

# 차트 추가
kaleido==0.2.1                 # Plotly 정적 이미지 내보내기
mplfinance==0.12.10b0          # Matplotlib 금융 차트

# ────────────────────────────────────────────
# 데이터베이스
# ────────────────────────────────────────────

# PostgreSQL / TimescaleDB
psycopg2-binary==2.9.9
sqlalchemy==2.0.25
alembic==1.13.1                # DB 마이그레이션
asyncpg==0.29.0                # 비동기 PostgreSQL

# ORM / 쿼리
databases==0.9.0

# ────────────────────────────────────────────
# 설정 / 환경
# ────────────────────────────────────────────

pyyaml==6.0.1
python-dotenv==1.0.0
dynaconf==3.2.4                # 환경별 설정 관리
click==8.1.7
rich==13.7.0                   # 터미널 출력 포매팅
typer==0.9.0

# ────────────────────────────────────────────
# 로깅 / 모니터링
# ────────────────────────────────────────────

loguru==0.7.2
structlog==24.1.0              # 구조화 로깅
python-json-logger==2.0.7
prometheus-client==0.19.0      # Prometheus 메트릭 노출
opentelemetry-api==1.22.0      # 분산 추적

# ────────────────────────────────────────────
# 유틸리티
# ────────────────────────────────────────────

# 타입 / 데이터 모델
pydantic==2.5.3                # 중복 — pip 무시
pydantic-settings==2.1.0
attrs==23.2.0
cattrs==23.2.3

# 날짜 / 시간
python-dateutil==2.8.2
pytz==2023.3.post1
pendulum==3.0.0

# 직렬화
orjson==3.9.10                 # 고속 JSON (NumpyEncoder 대체 선택지)
msgpack==1.0.7
cloudpickle==3.0.0

# 파일 I/O
pyarrow==14.0.2                # Parquet 읽기/쓰기
fastparquet==2023.10.1
openpyxl==3.1.2                # Excel 출력

# 병렬 처리
joblib==1.3.2
multiprocess==0.70.16
numba==0.59.0                  # JIT 컴파일 (루프 가속)

# 수학 / 통계 추가
numexpr==2.9.0
bottleneck==1.3.7
sympy==1.12

# 네트워킹 / 보안
cryptography==42.0.1
certifi==2024.2.2
urllib3==2.1.0

# ────────────────────────────────────────────
# 헬스체크 / 웹서버 (경량)
# ────────────────────────────────────────────

fastapi==0.109.0               # 헬스체크 엔드포인트
uvicorn[standard]==0.27.0      # ASGI 서버
starlette==0.35.1

# ────────────────────────────────────────────
# 테스트 (프로덕션 이미지 제외 — dev stage용)
# ────────────────────────────────────────────
# 아래 패키지는 Dockerfile development stage에서 별도 설치
# pytest==7.4.4
# pytest-asyncio==0.23.3
# pytest-cov==4.1.0
# pytest-mock==3.12.0
# hypothesis==6.92.1
# black==23.12.1
# isort==5.13.2
# flake8==7.0.0
# mypy==1.8.0
EOF_REQS

echo "  📄 setup.py 생성 중..."
cat > "setup.py" << 'EOF_SETUP'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
#  Quant AI Agent — 프로젝트 패키지 설정
#  Phase 8: 최종 통합
#  버전: 8.0.0
# ============================================================

from pathlib import Path
from setuptools import find_packages, setup

# ────────────────────────────────────────────
# 메타데이터
# ────────────────────────────────────────────
HERE = Path(__file__).parent.resolve()

# README 읽기
long_description = ""
readme_path = HERE / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")

# 버전 읽기 (단일 소스 관리)
version = "8.0.0"
version_path = HERE / "quant_agent" / "__version__.py"
if version_path.exists():
    _ns: dict = {}
    exec(version_path.read_text(encoding="utf-8"), _ns)  # noqa: S102
    version = _ns.get("__version__", version)

# requirements.txt → install_requires 파싱
def parse_requirements(filename: str = "requirements.txt") -> list[str]:
    req_path = HERE / filename
    if not req_path.exists():
        return []
    reqs: list[str] = []
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # 주석·빈 줄·섹션 헤더 제외
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        reqs.append(line)
    return reqs


# ────────────────────────────────────────────
# 선택적 의존성 (extras)
# ────────────────────────────────────────────
extras_require = {
    # 개발 / 테스트
    "dev": [
        "pytest>=7.4.4",
        "pytest-asyncio>=0.23.3",
        "pytest-cov>=4.1.0",
        "pytest-mock>=3.12.0",
        "hypothesis>=6.92.1",
        "black>=23.12.1",
        "isort>=5.13.2",
        "flake8>=7.0.0",
        "mypy>=1.8.0",
        "pylint>=3.0.3",
        "ipython>=8.18.1",
        "ipdb>=0.13.13",
        "line-profiler>=4.1.2",
        "memory-profiler>=0.61.0",
    ],
    # 주피터 노트북
    "notebook": [
        "jupyter>=1.0.0",
        "jupyterlab>=4.0.10",
        "nbformat>=5.9.2",
        "nbconvert>=7.14.0",
    ],
    # GPU 가속 (CUDA)
    "gpu": [
        "torch>=2.1.2+cu121",
        "cupy-cuda12x>=12.3.0",
    ],
    # 분산 처리
    "distributed": [
        "ray[tune]>=2.9.1",
        "celery>=5.3.6",
        "dask>=2024.1.0",
    ],
    # 모니터링
    "monitoring": [
        "prometheus-client>=0.19.0",
        "opentelemetry-api>=1.22.0",
        "opentelemetry-sdk>=1.22.0",
        "grafana-client>=3.6.0",
    ],
    # 문서화
    "docs": [
        "sphinx>=7.2.6",
        "sphinx-rtd-theme>=2.0.0",
        "myst-parser>=2.0.0",
    ],
}

# "all" = 모든 extras (gpu 제외 — CUDA 환경 의존)
extras_require["all"] = sorted(
    {pkg for key, pkgs in extras_require.items() if key != "gpu" for pkg in pkgs}
)


# ────────────────────────────────────────────
# setup() 호출
# ────────────────────────────────────────────
setup(
    # ── 기본 메타데이터 ──────────────────────
    name="quant-agent",
    version=version,
    description="Claude AI 기반 알고리즘 트레이딩 시스템 — Phase 8 최종 통합",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Quant Agent Team",
    author_email="quant-agent@example.com",
    license="MIT",
    url="https://github.com/your-org/quant-agent",
    project_urls={
        "Bug Tracker":  "https://github.com/your-org/quant-agent/issues",
        "Documentation": "https://quant-agent.readthedocs.io",
        "Source Code":  "https://github.com/your-org/quant-agent",
        "Changelog":    "https://github.com/your-org/quant-agent/blob/main/CHANGELOG.md",
    },

    # ── 분류 (PyPI 메타데이터) ───────────────
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Typing :: Typed",
    ],
    keywords=[
        "quantitative finance",
        "algorithmic trading",
        "claude ai",
        "anthropic",
        "backtesting",
        "portfolio optimization",
        "risk management",
        "machine learning",
        "momentum strategy",
        "factor investing",
    ],

    # ── 파이썬 버전 제한 ─────────────────────
    python_requires=">=3.11",

    # ── 패키지 탐색 ──────────────────────────
    packages=find_packages(
        exclude=[
            "tests",
            "tests.*",
            "notebooks",
            "notebooks.*",
            "docs",
            "docs.*",
            "scripts",
            "scripts.*",
            "infra",
            "infra.*",
        ]
    ),
    package_dir={"": "."},

    # ── 패키지 데이터 포함 ───────────────────
    include_package_data=True,
    package_data={
        "quant_agent": [
            "py.typed",                    # PEP 561 타입 정보
        ],
        "dashboard": [
            "assets/*.css",
            "assets/*.js",
            "assets/*.ico",
        ],
        "backtesting": [
            "templates/*.html",
            "templates/*.jinja2",
        ],
        "core": [
            "prompts/*.txt",
            "prompts/*.jinja2",
        ],
    },

    # ── 의존성 ───────────────────────────────
    install_requires=parse_requirements("requirements.txt"),
    extras_require=extras_require,

    # ── CLI 엔트리 포인트 ────────────────────
    entry_points={
        "console_scripts": [
            # 메인 CLI
            "quant-agent=main:main",

            # 모드별 단축 명령어
            "quant-live=main:main_live",
            "quant-backtest=main:main_backtest",
            "quant-dashboard=main:main_dashboard",
            "quant-full=main:main_full",

            # 유틸리티 명령어
            "quant-data=data_pipeline.cli:main",
            "quant-optimize=backtesting.optimizer:main",
            "quant-report=backtesting.report:main",
            "quant-health=core.health:main",
        ],
    },

    # ── 추가 설정 ────────────────────────────
    zip_safe=False,             # C 확장 포함 패키지 — zip 불가
    platforms=["any"],
)
EOF_SETUP

echo ""
echo "✅ Phase 8 파일 생성 완료!"
echo ""
echo "생성된 파일 목록:"
echo "  ✓ main.py"
echo "  ✓ config.yml"
echo "  ✓ docker-compose.yml"
echo "  ✓ Dockerfile"
echo "  ✓ requirements.txt"
echo "  ✓ setup.py"

echo ""
echo "실행 방법:"
echo "  python main.py --mode dashboard    # 대시보드"
echo "  python main.py --mode live         # 실시간 트레이딩"
echo "  python main.py --mode backtest     # 백테스팅"
echo "  docker compose up -d               # Docker 전체 실행"
