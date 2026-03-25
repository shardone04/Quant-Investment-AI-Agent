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
from typing import Any, Optional

import yaml
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# NumpyEncoder (공통 모듈에서 import)
# ─────────────────────────────────────────────
from utils.common import NumpyEncoder  # noqa: F401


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
        from data_pipeline.pipeline import DataPipeline
        return {"pipeline": DataPipeline()}
    except ImportError as e:
        logger.warning("데이터 파이프라인 임포트 실패 (일부 기능 비활성화): %s", e)
        return {}


def import_feature_engineering(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 피처 엔지니어링 모듈 로딩...")
    try:
        from feature_engineering.technical.indicators import TechnicalIndicators
        from feature_engineering.factors.factor_calculator import FactorCalculator
        return {
            "technical": TechnicalIndicators(),
            "factors": FactorCalculator(),
        }
    except ImportError as e:
        logger.warning("피처 엔지니어링 임포트 실패: %s", e)
        return {}


def import_data_quality(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 데이터 품질 모듈 로딩...")
    try:
        from data_quality.data_quality_manager import DataQualityManager
        return {"quality_manager": DataQualityManager()}
    except ImportError as e:
        logger.warning("데이터 품질 임포트 실패: %s", e)
        return {}


def import_strategies(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 전략 모듈 로딩...")
    try:
        from strategies.momentum.dual_momentum import DualMomentumStrategy
        from strategies.mean_reversion.pairs_trading import PairsTradingStrategy
        from strategies.factor.multi_factor import MultiFactorStrategy
        from strategies.ml_based.lgbm_predictor import LGBMPredictorStrategy
        from strategies.ensemble.strategy_combiner import StrategyCombiner

        universe_cfg = cfg.get("data", {}).get("universe", {})
        if isinstance(universe_cfg, dict):
            universe = list(universe_cfg.get("equities", [])) + list(universe_cfg.get("etfs", []))
            crypto_cfg = universe_cfg.get("crypto", {})
            if isinstance(crypto_cfg, dict) and crypto_cfg.get("enabled"):
                universe += list(crypto_cfg.get("symbols", []))
        else:
            universe = list(universe_cfg or ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"])

        momentum = DualMomentumStrategy(universe=universe)
        mean_reversion = PairsTradingStrategy(universe=universe)
        factor = MultiFactorStrategy(universe=universe)
        ml = LGBMPredictorStrategy(universe=universe)
        ensemble = StrategyCombiner(universe=universe)
        ensemble.register(momentum, alias="momentum")
        ensemble.register(mean_reversion, alias="mean_reversion")
        ensemble.register(factor, alias="factor")
        ensemble.register(ml, alias="ml")

        return {
            "momentum": momentum,
            "mean_reversion": mean_reversion,
            "factor": factor,
            "ml": ml,
            "ensemble": ensemble,
        }
    except ImportError as e:
        logger.warning("전략 임포트 실패: %s", e)
        return {}


def import_risk(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 리스크 모듈 로딩...")
    try:
        from risk.position_sizer import PositionSizer
        from risk.stop_loss import StopLossManager
        from risk.portfolio_risk import PortfolioRiskManager
        return {
            "position_sizer": PositionSizer(),
            "stop_loss": StopLossManager(),
            "portfolio_risk": PortfolioRiskManager(),
        }
    except ImportError as e:
        logger.warning("리스크 임포트 실패: %s", e)
        return {}


def import_core(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] Claude AI Orchestrator 로딩...")
    try:
        from core.orchestrator import QuantOrchestrator
        return {"orchestrator": QuantOrchestrator()}
    except ImportError as e:
        logger.warning("Core Orchestrator 임포트 실패: %s", e)
        return {}


def import_backtesting(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 백테스팅 모듈 로딩...")
    try:
        from backtesting.engine import BacktestEngine
        from backtesting.performance import PerformanceAnalyser
        from backtesting.report import ReportBuilder
        return {
            "engine": BacktestEngine(),
            "performance": PerformanceAnalyser(),
            "optimizer": None,
            "report": ReportBuilder(),
        }
    except ImportError as e:
        logger.warning("백테스팅 임포트 실패: %s", e)
        return {}


def import_dashboard(cfg: dict, logger: logging.Logger):
    logger.info("[초기화] 대시보드 모듈 로딩...")
    try:
        import dashboard.app as _dash_app
        # DashboardApp 클래스가 있으면 사용, 없으면 모듈 레벨 app 객체 사용
        if hasattr(_dash_app, "DashboardApp"):
            return {"app": _dash_app.DashboardApp()}
        elif hasattr(_dash_app, "app"):
            return {"app": _dash_app.app}
        elif hasattr(_dash_app, "server"):
            return {"app": _dash_app.server}
        else:
            logger.warning("대시보드 app 객체를 찾을 수 없습니다.")
            return {}
    except Exception as e:
        logger.warning("대시보드 임포트 실패: %s", e)
        return {}


# ─────────────────────────────────────────────
# 백테스트 헬퍼
# ─────────────────────────────────────────────
def _resolve_backtest_universe(cfg: dict) -> list[str]:
    universe_cfg = cfg.get("data", {}).get("universe", ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"])
    if isinstance(universe_cfg, dict):
        tickers = list(universe_cfg.get("equities", [])) + list(universe_cfg.get("etfs", []))
        crypto_cfg = universe_cfg.get("crypto", {})
        if isinstance(crypto_cfg, dict) and crypto_cfg.get("enabled"):
            tickers += list(crypto_cfg.get("symbols", []))
    else:
        tickers = list(universe_cfg)
    deduped: list[str] = []
    for t in tickers:
        if t not in deduped:
            deduped.append(t)
    return deduped


def _download_symbol_map(tickers: list[str]) -> tuple[list[str], dict[str, str]]:
    request = []
    reverse: dict[str, str] = {}
    for t in tickers:
        yt = '^VIX' if t == 'VIX' else t
        request.append(yt)
        reverse[yt] = t
    return request, reverse


def _yfinance_to_ohlcv(raw: pd.DataFrame, reverse_symbol_map: dict[str, str]) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=["timestamp", "symbol", "open", "high", "low", "close", "volume", "adj_close"])

    rows: list[dict[str, Any]] = []
    if isinstance(raw.columns, pd.MultiIndex):
        symbols = [s for s in raw.columns.get_level_values(1).unique() if s in reverse_symbol_map]
        for yf_symbol in symbols:
            try:
                sub = raw.xs(yf_symbol, axis=1, level=1).copy()
            except Exception:
                continue
            sub.columns = [str(c).strip().lower().replace(' ', '_') for c in sub.columns]
            required = [c for c in ["open", "high", "low", "close", "volume"] if c in sub.columns]
            if not required:
                continue
            if "adj_close" not in sub.columns:
                sub["adj_close"] = sub.get("close")
            sub = sub.reset_index().rename(columns={sub.index.name or "Date": "timestamp", "Date": "timestamp", "date": "timestamp"})
            if "timestamp" not in sub.columns:
                sub = sub.rename(columns={sub.columns[0]: "timestamp"})
            sub["symbol"] = reverse_symbol_map.get(yf_symbol, yf_symbol)
            keep = ["timestamp", "symbol", "open", "high", "low", "close", "volume", "adj_close"]
            for col in keep:
                if col not in sub.columns:
                    sub[col] = np.nan
            rows.extend(sub[keep].to_dict("records"))
    else:
        sub = raw.copy()
        sub.columns = [str(c).strip().lower().replace(' ', '_') for c in sub.columns]
        if "adj_close" not in sub.columns:
            sub["adj_close"] = sub.get("close")
        sub = sub.reset_index().rename(columns={sub.index.name or "Date": "timestamp", "Date": "timestamp", "date": "timestamp"})
        if "timestamp" not in sub.columns:
            sub = sub.rename(columns={sub.columns[0]: "timestamp"})
        only_symbol = next(iter(reverse_symbol_map.values())) if reverse_symbol_map else "ASSET"
        sub["symbol"] = only_symbol
        keep = ["timestamp", "symbol", "open", "high", "low", "close", "volume", "adj_close"]
        for col in keep:
            if col not in sub.columns:
                sub[col] = np.nan
        rows.extend(sub[keep].to_dict("records"))

    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.dropna(subset=["timestamp", "symbol", "close"])
    out = out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return out


class EngineStrategyAdapter:
    """Wrap project BaseStrategy so it can run on backtesting.engine StrategyBase API."""

    def __init__(self, wrapped: Any, universe: list[str], logger: logging.Logger,
                 initial_capital: float = 1_000_000.0,
                 warmup_df: Optional[pd.DataFrame] = None) -> None:
        self.wrapped = wrapped
        self.name = getattr(wrapped, "name", wrapped.__class__.__name__)
        self.universe = list(universe)
        self.logger = logger
        self.engine = None
        self._history_rows: list[dict[str, Any]] = []
        self._initial_capital = float(initial_capital)
        self._max_gross = 0.90
        self._per_symbol_cap = 0.10
        self._fit_attempted = False
        self._warmup_df: Optional[pd.DataFrame] = warmup_df
        # 신호 지속성 추적
        self._prev_signals: dict[str, float] = {}
        self._signal_counts: dict[str, int] = {}
        # 포트폴리오 드로우다운 추적
        self._peak_equity: float = float(initial_capital)
        # 리스크 패리티: 연간 변동성 타겟 (각 포지션)
        self._vol_target: float = 0.10

    def on_start(self) -> None:
        if self._warmup_df is not None and len(self._warmup_df) > 0:
            self._load_warmup_df(self._warmup_df)
        return None

    def _load_warmup_df(self, df: pd.DataFrame) -> None:
        """웜업 데이터를 히스토리에 적재하고 fit()을 강제 호출한다."""
        required = {"timestamp", "symbol", "open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            self.logger.warning("[%s] 웜업 데이터 컬럼 부족 → 스킵", self.name)
            return

        for _, row in df.iterrows():
            self._history_rows.append({
                "timestamp": pd.Timestamp(row["timestamp"]),
                "symbol": row["symbol"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
                "adj_close": float(row.get("adj_close", row["close"])),
            })

        features = self._build_features()
        if not features.empty:
            self._maybe_fit_forced(features)
            n_bars = len(df)
            self.logger.info("[%s] 웜업 완료: %d bars → fit() 강제 호출", self.name, n_bars)

    def _maybe_fit_forced(self, features: pd.DataFrame) -> None:
        """MIN_HISTORY 체크 없이 fit()을 직접 호출한다."""
        if not hasattr(self.wrapped, "fit"):
            return
        try:
            self.wrapped.fit(features)
            self._fit_attempted = True
            self.logger.info("[%s] fit() 성공 (웜업)", self.name)
        except TypeError:
            try:
                self.wrapped.fit(features, ticker="__all__")
                self._fit_attempted = True
                self.logger.info("[%s] fit(ticker='__all__') 성공 (웜업)", self.name)
            except Exception as e:
                self.logger.warning("[%s] fit 웜업 실패: %s", self.name, e)
        except Exception as e:
            self.logger.warning("[%s] fit 웜업 실패: %s", self.name, e)

    def on_end(self) -> None:
        return None

    def _append_bars(self, bars: dict[str, Any]) -> None:
        for sym, bar in bars.items():
            self._history_rows.append(
                {
                    "timestamp": pd.Timestamp(bar.timestamp),
                    "symbol": sym,
                    "open": float(bar.open),
                    "high": float(bar.high),
                    "low": float(bar.low),
                    "close": float(bar.close),
                    "volume": float(bar.volume),
                    "adj_close": float(bar.adj_close) if getattr(bar, "adj_close", None) is not None else float(bar.close),
                }
            )

    def _build_features(self) -> pd.DataFrame:
        if not self._history_rows:
            return pd.DataFrame()
        df = pd.DataFrame(self._history_rows).drop_duplicates(subset=["timestamp", "symbol"], keep="last")
        df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
        g = df.groupby("symbol", group_keys=False)
        df["returns"] = g["close"].pct_change()
        df["log_returns"] = np.log1p(df["returns"].fillna(0.0))
        df["returns_5d"] = g["close"].pct_change(5)
        df["returns_21d"] = g["close"].pct_change(21)
        df["returns_63d"] = g["close"].pct_change(63)
        df["momentum_1m"] = df["returns_21d"]
        df["momentum_3m"] = g["close"].pct_change(63)
        df["momentum_6m"] = g["close"].pct_change(126)
        df["momentum_12m"] = g["close"].pct_change(252)
        df["volatility_21d"] = g["returns"].rolling(21).std().reset_index(level=0, drop=True) * np.sqrt(252)
        df["volatility_63d"] = g["returns"].rolling(63).std().reset_index(level=0, drop=True) * np.sqrt(252)
        df["sma_20"] = g["close"].rolling(20).mean().reset_index(level=0, drop=True)
        df["sma_50"] = g["close"].rolling(50).mean().reset_index(level=0, drop=True)
        df["sma_200"] = g["close"].rolling(200).mean().reset_index(level=0, drop=True)
        df["ema_12"] = g["close"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
        df["ema_26"] = g["close"].transform(lambda s: s.ewm(span=26, adjust=False).mean())
        df["volume_ratio"] = df["volume"] / g["volume"].rolling(20).mean().reset_index(level=0, drop=True)
        feat = df.rename(columns={"symbol": "ticker", "timestamp": "date"}).set_index(["ticker", "date"]).sort_index()
        return feat.replace([np.inf, -np.inf], np.nan)

    def _maybe_fit(self, features: pd.DataFrame) -> None:
        if self._fit_attempted and getattr(self.wrapped, "_is_fitted", False):
            return
        min_hist = int(getattr(self.wrapped, "MIN_HISTORY", 0) or 0)
        enough = False
        if isinstance(features.index, pd.MultiIndex) and len(features) > 0:
            counts = features.groupby(level=0).size()
            enough = bool(len(counts) > 0 and counts.max() >= max(min_hist, 60))
        elif len(features) >= max(min_hist, 60):
            enough = True
        if not enough:
            return
        if not hasattr(self.wrapped, "fit"):
            return
        try:
            self.wrapped.fit(features)
            self._fit_attempted = True
        except TypeError:
            try:
                self.wrapped.fit(features, ticker="__all__")
                self._fit_attempted = True
            except Exception as e:
                self.logger.debug("[%s] fit 스킵: %s", self.name, e)
        except Exception as e:
            self.logger.debug("[%s] fit 실패(계속 진행): %s", self.name, e)

    def _calc_symbol_vols(self, tickers: list[str]) -> dict[str, float]:
        """각 종목의 21일 실현 변동성(연환산) 계산"""
        result: dict[str, float] = {}
        if not self._history_rows:
            return result
        df = pd.DataFrame(self._history_rows)
        for sym in tickers:
            closes = df[df["symbol"] == sym]["close"].values
            if len(closes) >= 22:
                log_rets = np.diff(np.log(np.maximum(closes[-22:], 1e-10)))
                vol = float(np.std(log_rets) * np.sqrt(252))
                result[sym] = max(vol, 0.05)
            else:
                result[sym] = 0.20
        return result

    def _generate_signals(self, features: pd.DataFrame, tickers: list[str]) -> dict[str, Any]:
        signals: dict[str, Any] = {}
        try:
            port = self.wrapped.generate_portfolio_signals(features, universe=tickers)
            port_signals = getattr(port, "signals", {}) or {}
            overlap = set(port_signals.keys()) & set(tickers)
            if overlap:
                signals.update({tk: port_signals[tk] for tk in tickers if tk in port_signals})
        except Exception as e:
            self.logger.debug("[%s] portfolio 신호 생성 폴백: %s", self.name, e)

        if len(signals) == len(tickers):
            return signals

        cls_name = self.wrapped.__class__.__name__
        needs_full = cls_name in {"PairsTradingStrategy", "StrategyCombiner"}
        for tk in tickers:
            if tk in signals:
                continue
            try:
                if needs_full:
                    sig = self.wrapped.generate_signal(features, tk)
                else:
                    sub = features.xs(tk, level="ticker")
                    sig = self.wrapped.generate_signal(sub, tk)
                signals[tk] = sig
            except Exception as e:
                self.logger.debug("[%s] %s 개별 신호 생성 실패: %s", self.name, tk, e)
        return signals

    def on_bar(self, bars: dict[str, Any], portfolio: Any) -> list[Any]:
        from backtesting.engine import Order, OrderSide, OrderType

        if not bars:
            return []
        self._append_bars(bars)
        features = self._build_features()
        if features.empty:
            return []

        tickers = [tk for tk in self.universe if tk in bars]
        if not tickers:
            tickers = list(bars.keys())

        self._maybe_fit(features)
        signals = self._generate_signals(features, tickers)
        if not signals:
            return []

        # ── 포트폴리오 가치 & 드로우다운 계산 ─────────────────────────
        prices = {sym: float(bar.close) for sym, bar in bars.items() if bar.close and bar.close > 0}
        current_value = float(getattr(portfolio, "cash", self._initial_capital))
        for sym, price in prices.items():
            pos = portfolio.get_position(sym)
            current_value += float(pos.quantity) * price

        self._peak_equity = max(self._peak_equity, current_value)
        drawdown = (self._peak_equity - current_value) / self._peak_equity if self._peak_equity > 0 else 0.0

        # 드로우다운 > 5% 시 포지션 사이징 축소 (DD 10% → 절반으로)
        dd_scale = float(np.clip(1.0 - max(0.0, drawdown - 0.05) * 10.0, 0.1, 1.0))

        # ── 종목별 실현 변동성 계산 (리스크 패리티 사이징) ─────────────
        sym_vols = self._calc_symbol_vols(tickers)

        ts = next(iter(bars.values())).timestamp
        orders: list[Any] = []

        for sym in tickers:
            if sym not in prices or sym not in signals:
                continue

            sig = signals[sym]
            strength   = float(np.clip(getattr(sig, "signal",     0.0), -1.0, 1.0))
            confidence = float(np.clip(getattr(sig, "confidence", 0.0),  0.0, 1.0))

            # ── 신호 지속성 체크 ─────────────────────────────────────────
            prev = self._prev_signals.get(sym, 0.0)
            same_dir = (np.sign(strength) == np.sign(prev)) and abs(strength) > 0.05
            cnt = self._signal_counts.get(sym, 0)
            self._signal_counts[sym] = (cnt + 1) if same_dir else (1 if abs(strength) > 0.05 else 0)
            self._prev_signals[sym] = strength

            # 2 bar 지속성 요구 (고확신 신호 |strength|≥0.65 는 즉시 허용)
            if self._signal_counts.get(sym, 0) < 2 and abs(strength) < 0.65:
                continue

            # ── 품질 게이트 ──────────────────────────────────────────────
            if confidence < 0.40:
                continue
            effective = strength * confidence
            if abs(effective) < 0.08:
                continue

            # ── 리스크 패리티 포지션 사이징 ──────────────────────────────
            # 목표: 각 포지션이 포트폴리오에 vol_target 기여
            sym_vol = sym_vols.get(sym, 0.20)
            risk_weight = (self._vol_target / max(sym_vol, 0.05)) * effective
            target_weight = float(np.clip(risk_weight * dd_scale, -self._per_symbol_cap, self._per_symbol_cap))

            if not np.isfinite(target_weight):
                continue

            # ── 주문 수량 계산 ────────────────────────────────────────────
            price   = prices[sym]
            raw_qty = (current_value * target_weight) / price if price > 0 else 0.0
            if not np.isfinite(raw_qty):
                continue
            target_qty  = int(raw_qty)
            current_qty = float(portfolio.get_position(sym).quantity)
            delta = target_qty - current_qty

            if abs(delta) < 1:
                continue

            # 최소 거래 규모: 포트폴리오의 1.5% 미만 스킵
            if abs(delta) * price < current_value * 0.015:
                continue

            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            orders.append(Order(
                symbol=sym,
                side=side,
                order_type=OrderType.MARKET,
                quantity=float(abs(delta)),
                timestamp=pd.Timestamp(ts),
                metadata={
                    "strategy":      self.name,
                    "signal":        round(strength, 4),
                    "confidence":    round(confidence, 4),
                    "target_weight": round(target_weight, 4),
                    "sym_vol":       round(sym_vol, 4),
                    "drawdown":      round(drawdown, 4),
                },
            ))

        return orders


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

        raw = raw_data.get("raw", {})

        if technical := self.modules.get("features", {}).get("technical"):
            try:
                fn = getattr(technical, "compute", None) or getattr(technical, "_compute", None)
                if fn: result["technical"] = fn(raw)
            except Exception as e:
                self.logger.warning("  기술지표 계산 실패: %s", e)

        if factors := self.modules.get("features", {}).get("factors"):
            try:
                fn = getattr(factors, "compute", None) or getattr(factors, "calculate", None)
                if fn: result["factors"] = fn(raw)
            except Exception as e:
                self.logger.warning("  팩터 계산 실패: %s", e)

        if quality_manager := self.modules.get("quality", {}).get("quality_manager"):
            try:
                fn = getattr(quality_manager, "run", None) or getattr(quality_manager, "check", None)
                if fn: fn(result)
            except Exception as e:
                self.logger.warning("  데이터 품질 검사 실패: %s", e)

        if normalizer := self.modules.get("features", {}).get("normalizer"):
            try:
                result["normalized"] = normalizer.fit_transform(result)
            except Exception as e:
                self.logger.warning("  정규화 실패: %s", e)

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

        import yfinance as yf

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        tickers = _resolve_backtest_universe(self.cfg)
        req_tickers, reverse_map = _download_symbol_map(tickers)
        self.logger.info("백테스트 실행 중...")
        self.logger.info("데이터 유니버스: %s", tickers)

        raw = yf.download(req_tickers, start=start_date, end=end_date, auto_adjust=False, progress=False, group_by="column")
        ohlcv = _yfinance_to_ohlcv(raw, reverse_map)
        if len(ohlcv) == 0:
            self.logger.error("가격 데이터를 불러오지 못했습니다.")
            return

        self.logger.info("로드 완료: %d bars / %d symbols", len(ohlcv), ohlcv["symbol"].nunique())

        # ── 웜업 데이터: 백테스트 시작 2년 전 데이터 다운로드 → 전략 사전 학습용
        warmup_start = (pd.Timestamp(start_date) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
        self.logger.info("웜업 데이터 다운로드: %s ~ %s", warmup_start, start_date)
        try:
            raw_warmup = yf.download(req_tickers, start=warmup_start, end=start_date,
                                     auto_adjust=False, progress=False, group_by="column")
            warmup_ohlcv = _yfinance_to_ohlcv(raw_warmup, reverse_map)
            self.logger.info("웜업 데이터: %d bars / %d symbols", len(warmup_ohlcv), warmup_ohlcv["symbol"].nunique())
        except Exception as e:
            self.logger.warning("웜업 데이터 다운로드 실패 (계속 진행): %s", e)
            warmup_ohlcv = pd.DataFrame()

        try:
            benchmark_symbol = "SPY" if "SPY" in tickers else tickers[0]
            benchmark = (
                ohlcv[ohlcv["symbol"] == benchmark_symbol]
                .set_index("timestamp")["close"]
                .sort_index()
            )
            benchmark = benchmark / benchmark.iloc[0] * float(getattr(engine, "initial_capital", 1_000_000.0))
        except Exception:
            benchmark = None

        strategy_modules = self.modules.get("strategies", {})
        all_results: dict[str, Any] = {}
        all_reports: dict[str, Any] = {}

        for name, strategy in strategy_modules.items():
            if strategy is None:
                continue
            try:
                if hasattr(engine, "load_data"):
                    engine.load_data(ohlcv.copy())
                    self.logger.info("  [%s] 엔진 데이터 적재: %d rows", name, len(ohlcv))

                adapter = EngineStrategyAdapter(
                    wrapped=strategy,
                    universe=tickers,
                    logger=self.logger,
                    initial_capital=float(getattr(engine, "initial_capital", 1_000_000.0)),
                    warmup_df=warmup_ohlcv if len(warmup_ohlcv) > 0 else None,
                )
                result = engine.run(strategy=adapter, start_date=start_date, end_date=end_date)
                result["strategy"] = name
                all_results[name] = result
                self.logger.info("  ✓ [%s] 백테스트 완료 | Final=$%s | Trades=%s", name, f"{result.get('final_value', 0):,.0f}", result.get("num_trades", 0))

                if performance and result.get("equity_curve") is not None and len(result.get("equity_curve")) >= 2:
                    report = performance.analyse(
                        equity_curve=result["equity_curve"],
                        trades_df=result.get("trades"),
                        strategy_name=name,
                        benchmark=benchmark,
                        initial_capital=result.get("initial_capital"),
                    )
                    all_reports[name] = report
                    self.logger.info(
                        "    성과 | Return=%+.2f%% | Sharpe=%.3f | MDD=%.2f%%",
                        report.returns.total_return,
                        report.returns.sharpe_ratio,
                        report.drawdown.max_drawdown * 100,
                    )
            except Exception as e:
                self.logger.warning("  ✗ [%s] 백테스트 실패: %s", name, e, exc_info=True)

        self.logger.info("백테스트 완료 — %d개 전략 실행", len(all_results))

        metrics_payload: dict[str, Any] = {
            "run_period": {"start": start_date, "end": end_date},
            "benchmark_symbol": benchmark_symbol if 'benchmark_symbol' in locals() else None,
            "strategies": {name: report.to_dict() for name, report in all_reports.items()},
        }

        if performance and all_results:
            try:
                comparison = performance.compare(list(all_results.values()), benchmark=benchmark)
                if len(comparison) > 0:
                    metrics_payload["comparison"] = comparison.reset_index().to_dict(orient="records")
                    comparison_path = output_path / "backtest_comparison.csv"
                    comparison.to_csv(comparison_path)
                    self.logger.info("전략 비교표 저장 → %s", comparison_path)
            except Exception as e:
                self.logger.warning("전략 비교표 생성 실패: %s", e)

        metrics_path = output_path / "backtest_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2, cls=NumpyEncoder, ensure_ascii=False)
        self.logger.info("성과 지표 저장 → %s", metrics_path)

        if report_gen and all_results:
            try:
                report_path = output_path / "backtest_report.html"
                report_gen.generate(list(all_results.values()), output_path=str(report_path))
                self.logger.info("리포트 생성 완료 → %s", report_path)
            except Exception as e:
                self.logger.warning("리포트 생성 실패: %s", e)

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
            try:
                import yfinance as yf
                validation_end = datetime.now()
                validation_start = validation_end - timedelta(days=30)
                tickers = _resolve_backtest_universe(self.cfg)
                req_tickers, reverse_map = _download_symbol_map(tickers)
                raw = yf.download(req_tickers, start=validation_start.strftime("%Y-%m-%d"),
                                  end=validation_end.strftime("%Y-%m-%d"),
                                  auto_adjust=False, progress=False, group_by="column")
                ohlcv = _yfinance_to_ohlcv(raw, reverse_map)
                if len(ohlcv) > 0 and self.modules.get("strategies"):
                    engine.load_data(ohlcv.copy())
                    first_strategy = next(iter(self.modules["strategies"].values()))
                    adapter = EngineStrategyAdapter(
                        wrapped=first_strategy,
                        universe=tickers,
                        logger=self.logger,
                        initial_capital=float(getattr(engine, "initial_capital", 1_000_000.0)),
                    )
                    validation_result = engine.run(
                        strategy=adapter,
                        start_date=validation_start.strftime("%Y-%m-%d"),
                        end_date=validation_end.strftime("%Y-%m-%d"),
                    )
                    self.logger.info("  초기 검증 완료 → 최근 30일 최종자산: $%,.0f",
                                     validation_result.get("final_value", 0))
            except Exception as e:
                self.logger.warning("  초기 검증 스킵: %s", e)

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
