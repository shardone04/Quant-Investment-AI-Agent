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
    # 1) 주어진 경로 시도
    path = Path(config_path)
    # 2) 스크립트 파일과 같은 디렉터리에서도 탐색
    if not path.exists():
        script_dir = Path(os.path.abspath(__file__)).parent
        path = script_dir / config_path
    # 3) 현재 작업 디렉터리 기준 탐색
    if not path.exists():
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
# 거래 불가 심볼 목록 (지수, 변동성 지수 등 — 데이터 다운로드용으로만 사용)
_NON_TRADEABLE_SYMBOLS: set[str] = {"VIX", "^VIX", "^GSPC", "^DJI", "^IXIC", "^RUT", "^TNX", "^TYX"}


_DEFAULT_BACKTEST_UNIVERSE = [
    # 기술주 (Tech)
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    # 금융 (Financials)
    "JPM", "V",
    # 헬스케어 (Healthcare)
    "JNJ", "UNH",
    # 에너지 (Energy)
    "XOM",
    # 소비재 (Consumer Staples)
    "PG",
    # 통신 (Communication)
    "META",
    # 소비재 (Consumer Discretionary)
    "HD", "MA",
]

# ETF 심볼 목록: 팩터/ML 전략이 개별 종목으로 처리하기 부적합
# → 백테스트 거래 유니버스에서 제외 (팩터 NaN 방지)
_ETF_SYMBOLS: set[str] = {
    "SPY", "QQQ", "IWM", "GLD", "TLT", "SHY", "AGG",
    "VTI", "VOO", "DIA", "EEM", "XLK", "XLF", "XLE",
    "XLV", "XLY", "XLP", "XLB", "XLI", "XLU", "XLRE",
}


def _resolve_backtest_universe(cfg: dict) -> list[str]:
    universe_cfg = cfg.get("data", {}).get("universe", _DEFAULT_BACKTEST_UNIVERSE)
    if isinstance(universe_cfg, dict):
        # ETF는 거래 유니버스에서 제외 (팩터/ML 전략 오염 방지)
        tickers = list(universe_cfg.get("equities", []))
        # crypto 선택적 활성화
        crypto_cfg = universe_cfg.get("crypto", {})
        if isinstance(crypto_cfg, dict) and crypto_cfg.get("enabled"):
            tickers += list(crypto_cfg.get("symbols", []))
    else:
        tickers = list(universe_cfg)
    deduped: list[str] = []
    for t in tickers:
        # VIX·ETF 등 거래 불가 또는 비적합 심볼 제외
        if t not in deduped and t not in _NON_TRADEABLE_SYMBOLS and t not in _ETF_SYMBOLS:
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
    # 거래 불가 심볼(VIX 등) 제거 — 데이터는 받되 거래 유니버스에는 포함 안 함
    out = out[~out["symbol"].isin(_NON_TRADEABLE_SYMBOLS)]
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
        # wrapped 전략의 universe가 비어있으면 어댑터의 universe로 동기화
        if hasattr(wrapped, "universe") and not getattr(wrapped, "universe", None):
            wrapped.universe = list(universe)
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
            self.logger.warning("[%s] portfolio 신호 생성 폴백 (exception): %s", self.name, e, exc_info=True)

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
                self.logger.warning("[%s] %s 개별 신호 생성 실패: %s", self.name, tk, e)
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

            # 1 bar 지속성 요구 (기존 2 bar → 1 bar로 완화, 고확신 |strength|≥0.50 즉시 허용)
            if self._signal_counts.get(sym, 0) < 1 and abs(strength) < 0.50:
                continue

            # ── 품질 게이트 (기존 confidence 0.40 → 0.25, effective 0.08 → 0.04) ──
            if confidence < 0.25:
                continue
            effective = strength * confidence
            if abs(effective) < 0.04:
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

            # 최소 거래 규모: 포트폴리오의 0.8% 미만 스킵 (기존 1.5% → 0.8%)
            if abs(delta) * price < current_value * 0.008:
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

        # signals.log 전용 파일 로거 초기화
        self._signal_logger = self._setup_signal_logger()

    def _setup_signal_logger(self) -> logging.Logger:
        """logs/signals.log 전용 로거 — Paper Trading 신호 기록용."""
        log_dir = Path(self.cfg.get("logging", {}).get("log_dir", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)

        lgr = logging.getLogger("quant.signals")
        if lgr.handlers:
            return lgr  # 중복 핸들러 방지

        handler = logging.FileHandler(log_dir / "signals.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        lgr.setLevel(logging.INFO)
        lgr.addHandler(handler)
        lgr.propagate = False
        return lgr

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

        # ── "pipeline" 키로 DataPipeline 객체 접근 ("collector" 키는 더 이상 사용하지 않음) ──
        pipeline = self.modules.get("data", {}).get("pipeline")
        if pipeline is None:
            self.logger.warning("  DataPipeline 모듈이 로드되지 않았습니다. 데이터 수집을 건너뜁니다.")
            return result

        # universe 설정에서 티커 목록 추출
        universe_cfg = self.cfg.get("data", {}).get("universe", [])
        if isinstance(universe_cfg, dict):
            tickers = (
                list(universe_cfg.get("equities", []))
                + list(universe_cfg.get("etfs", []))
            )
            crypto_cfg = universe_cfg.get("crypto", {})
            if isinstance(crypto_cfg, dict) and crypto_cfg.get("enabled"):
                tickers += list(crypto_cfg.get("symbols", []))
        else:
            tickers = list(universe_cfg or [])

        # 1) yfinance 실시간 가격 데이터 수집
        try:
            price_result = pipeline.run_prices(tickers)
            result["raw"] = price_result.get("prices")          # 원본 OHLCV DataFrame
            result["features"] = price_result.get("features")  # 전처리된 피처
            result["fundamentals"] = price_result.get("fundamentals")
            self.logger.info(
                "  ✓ yfinance 가격 데이터 수집 완료 (%d 종목)", len(tickers)
            )
        except Exception as e:
            self.logger.error("  ✗ yfinance 가격 데이터 수집 실패: %s", e)

        # 2) FRED 매크로 데이터 수집 (DataPipeline.run_macro() 사용)
        try:
            macro_result = pipeline.run_macro()
            if macro_result:
                result["macro"] = macro_result.get("macro")
                self.logger.info("  ✓ 매크로(FRED) 데이터 수집 완료")
        except Exception as e:
            self.logger.warning("  ✗ FRED 매크로 데이터 수집 실패: %s", e)

        # 3) 뉴스 감성 데이터 수집 (DataPipeline.run_news() 사용)
        try:
            news_result = pipeline.run_news()
            if news_result:
                result["news"] = news_result.get("daily")
                self.logger.info("  ✓ 뉴스 감성 데이터 수집 완료")
        except Exception as e:
            self.logger.warning("  ✗ 뉴스 데이터 수집 실패: %s", e)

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

        # ── 피처 DataFrame 추출 (technical > normalized > factors 우선) ──────
        feature_df: Optional[pd.DataFrame] = (
            features.get("technical")
            or features.get("normalized")
            or features.get("factors")
        )
        if feature_df is None or (hasattr(feature_df, "empty") and feature_df.empty):
            self.logger.warning("  ⚠ 피처 DataFrame 없음 — 신호 생성 스킵")
            return signals

        # ── 유니버스 추출 ─────────────────────────────────────────────────────
        universe_cfg = self.cfg.get("data", {}).get("universe", {})
        if isinstance(universe_cfg, dict):
            universe = (
                list(universe_cfg.get("equities", []))
                + list(universe_cfg.get("etfs", []))
            )
        else:
            universe = list(universe_cfg or [])

        for name in active_strategies:
            if name == "ensemble":
                continue  # 앙상블은 마지막에 별도 처리
            strategy = strategy_modules.get(name)
            if strategy is None:
                continue

            # ── fit() 미완료 전략에 대해 fit() 선행 호출 ─────────────────────
            if hasattr(strategy, "_is_fitted") and not strategy._is_fitted:
                if hasattr(strategy, "fit"):
                    try:
                        strategy.fit(feature_df)
                        self.logger.info("  ✓ [%s] fit() 완료", name)
                    except Exception as e:
                        self.logger.warning("  ⚠ [%s] fit() 실패 (신호 생성 계속 시도): %s", name, e)

            # ── 신호 생성 (generate_portfolio_signals → generate_signal 순 폴백) ─
            try:
                port_sig = strategy.generate_portfolio_signals(feature_df, universe=universe)
                signals[name] = port_sig
                self.logger.info("  ✓ [%s] 신호 생성 완료", name)
            except AttributeError:
                # generate_portfolio_signals 없는 전략 → generate_signal 사용
                try:
                    sig = strategy.generate_signal(feature_df, "__all__")
                    signals[name] = sig
                    self.logger.info("  ✓ [%s] 신호 생성 완료 (fallback)", name)
                except Exception as e2:
                    self.logger.error("  ✗ [%s] 신호 생성 실패 (fallback): %s", name, e2)
            except Exception as e:
                self.logger.error("  ✗ [%s] 신호 생성 실패: %s", name, e)

        # ── 앙상블: generate_portfolio_signals 사용 ───────────────────────────
        ensemble = strategy_modules.get("ensemble")
        if ensemble is not None:
            try:
                # fit 체크
                if hasattr(ensemble, "_is_fitted") and not ensemble._is_fitted:
                    if hasattr(ensemble, "fit"):
                        try:
                            ensemble.fit(feature_df)
                        except Exception:
                            pass
                ensemble_sig = ensemble.generate_portfolio_signals(feature_df, universe=universe)
                signals["ensemble"] = ensemble_sig
                self.logger.info("  ✓ 앙상블 신호 통합 완료")
            except Exception as e:
                self.logger.error("  ✗ 앙상블 신호 생성 실패: %s", e)

        return signals

    # ── 리스크 관리 ───────────────────────────────
    def run_risk_management(self, signals: dict, portfolio_state: dict) -> dict:
        self.logger.info("▶ 리스크 관리 실행 중...")
        orders: dict[str, Any] = {}
        risk_modules = self.modules.get("risk", {})

        # ── PortfolioRiskManager: run_full_report() 사용 ────────────────────────
        portfolio_risk = risk_modules.get("portfolio_risk")
        if portfolio_risk is not None:
            try:
                # portfolio_state 에서 수익률/자산곡선 추출 (없으면 더미 생성)
                portfolio_returns = portfolio_state.get("portfolio_returns")
                equity_curve = portfolio_state.get("equity_curve")
                portfolio_value = float(portfolio_state.get("portfolio_value", 1_000_000))

                if portfolio_returns is None or (
                    hasattr(portfolio_returns, "__len__") and len(portfolio_returns) < 2
                ):
                    # 수익률 데이터 부족 — 리스크 체크 스킵
                    self.logger.debug("  포트폴리오 수익률 데이터 부족 — 리스크 계산 스킵")
                else:
                    if equity_curve is None:
                        equity_curve = pd.Series(
                            portfolio_value * (1 + pd.Series(portfolio_returns)).cumprod().values
                        )
                    report = portfolio_risk.run_full_report(
                        portfolio_returns=portfolio_returns,
                        equity_curve=equity_curve,
                        portfolio_value=portfolio_value,
                    )
                    summary = report.summary if hasattr(report, "summary") else {}
                    var_pct  = float(summary.get("var_95_hist", 0.0))
                    mdd_pct  = abs(float(summary.get("current_drawdown", 0.0)))

                    self.logger.info(
                        "  포트폴리오 리스크 → VaR95: %.2f%%, MDD: %.2f%%",
                        var_pct * 100, mdd_pct * 100,
                    )

                    # VaR / MDD 한도 초과 시 신호 억제
                    var_limit = self.cfg.get("risk", {}).get("var_limit", 0.02)
                    mdd_limit = self.cfg.get("risk", {}).get("mdd_limit", 0.15)
                    if var_pct > var_limit:
                        self.logger.warning("  ⚠ VaR95 한도 초과 (%.2f%% > %.2f%%) → 신규 포지션 억제",
                                            var_pct * 100, var_limit * 100)
                        return orders
                    if mdd_pct > mdd_limit:
                        self.logger.warning("  ⚠ MDD 한도 초과 (%.2f%% > %.2f%%) → 신규 포지션 억제",
                                            mdd_pct * 100, mdd_limit * 100)
                        return orders

            except Exception as e:
                self.logger.warning("  ⚠ 포트폴리오 리스크 계산 실패 (계속 진행): %s", e)

        # ── 앙상블 신호를 최종 신호로 사용 ─────────────────────────────────────
        ensemble_signals = signals.get("ensemble", None)
        if ensemble_signals is None and signals:
            # 앙상블 없으면 첫 번째 전략 신호 사용
            ensemble_signals = next(iter(signals.values()), None)

        # ── PositionSizer: 신호 → 사이징 (간소화된 인터페이스) ──────────────────
        position_sizer = risk_modules.get("position_sizer")
        if position_sizer is not None and ensemble_signals is not None:
            try:
                # PortfolioSignal.signals dict에서 개별 신호 추출
                port_signals = getattr(ensemble_signals, "signals", {})
                if isinstance(port_signals, dict):
                    portfolio_value = float(portfolio_state.get("portfolio_value", 1_000_000))
                    sized_orders: dict[str, Any] = {}
                    for ticker, sig in port_signals.items():
                        sig_val  = float(getattr(sig, "signal",     0.0))
                        conf_val = float(getattr(sig, "confidence", 0.5))
                        if abs(sig_val) < 0.03 or conf_val < 0.25:
                            continue
                        # 변동성 타겟 사이징: 포트폴리오의 최대 10%
                        target_wt = float(np.clip(sig_val * conf_val, -0.10, 0.10))
                        sized_orders[ticker] = {
                            "ticker":        ticker,
                            "target_weight": target_wt,
                            "signal":        sig_val,
                            "confidence":    conf_val,
                            "dollar_value":  target_wt * portfolio_value,
                        }
                    orders["sized"] = sized_orders
            except Exception as e:
                self.logger.warning("  ⚠ 포지션 사이징 실패: %s", e)

        # ── StopLoss: 기존 포지션에 대한 스탑로스 체크 ──────────────────────────
        stop_loss = risk_modules.get("stop_loss")
        if stop_loss is not None:
            try:
                positions = portfolio_state.get("positions", {})
                stop_orders: dict[str, Any] = {}
                for ticker, pos_info in positions.items():
                    if isinstance(pos_info, dict) and pos_info.get("qty", 0) != 0:
                        close_ser = pos_info.get("close_series")
                        if close_ser is not None and len(close_ser) >= 5:
                            decision = stop_loss.check(
                                ticker=ticker,
                                current_price=float(close_ser.iloc[-1]),
                                high=close_ser,
                                low=close_ser,
                                close=close_ser,
                            )
                            if getattr(decision, "should_close", False):
                                stop_orders[ticker] = {"action": "CLOSE", "ticker": ticker}
                if stop_orders:
                    orders["stop_loss_orders"] = stop_orders
                    self.logger.info("  ⚠ 스탑로스 발동: %s", list(stop_orders.keys()))
            except Exception as e:
                self.logger.debug("  스탑로스 체크 실패 (계속 진행): %s", e)

        self.logger.info("  ✓ 리스크 관리 완료 → %d 주문 생성", len(orders.get("sized", {})))
        return orders

    # ── Claude AI Orchestration ───────────────────
    def run_ai_orchestration(self, market_data: dict, signals: dict, orders: dict) -> dict:
        self.logger.info("▶ Claude AI Orchestration 실행 중...")
        orchestrator = self.modules.get("core", {}).get("orchestrator")
        if orchestrator is None:
            return orders

        try:
            # QuantOrchestrator.run_pipeline() 사용 (analyze_and_decide 는 존재하지 않음)
            # 가격 데이터와 수익률 데이터 준비
            prices_series: Optional[pd.Series] = None
            raw_prices = market_data.get("raw")
            if raw_prices is not None and hasattr(raw_prices, "iloc"):
                try:
                    # Wide-format이면 첫 번째 컬럼, long-format이면 SPY or 첫 번째 종목 가격
                    if isinstance(raw_prices.index, pd.MultiIndex):
                        pivoted = raw_prices.unstack(level=-1)
                        prices_series = pivoted["close"].mean(axis=1) if "close" in pivoted else None
                    elif "close" in raw_prices.columns:
                        prices_series = raw_prices["close"]
                    else:
                        prices_series = raw_prices.iloc[:, 0]
                except Exception:
                    prices_series = None

            result = orchestrator.run_pipeline(
                prices=prices_series,
                run_analysis=False,  # Claude API 호출 절약 (장 중 분석은 별도 스케줄)
                run_risk=False,
            )

            self.logger.info(
                "  ✓ AI Orchestration 완료 → 체제: %s | 오류: %d",
                result.regime_state.regime.value if result.regime_state else "unknown",
                len(result.errors),
            )

            # 기존 orders 구조 유지 (approved_orders 호환 키 추가)
            orders["approved_orders"] = orders.get("sized", {})
            orders["market_regime"]   = (
                result.regime_state.regime.value if result.regime_state else "unknown"
            )
            return orders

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

                # 3-1) Paper Trading 모드: 신호 생성 즉시 signals.log 에 기록
                broker_mode = self.cfg.get("broker", {}).get("mode", "paper")
                if broker_mode == "paper" and signals:
                    self._log_signals(signals)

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

    def _log_signals(self, signals: dict) -> None:
        """Paper Trading 모드에서 전략 신호를 logs/signals.log 에 기록."""
        import json as _json
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for strategy_name, signal_data in signals.items():
            if signal_data is None:
                continue
            # signal_data가 DataFrame인 경우 요약 정보만 기록
            if hasattr(signal_data, "to_dict"):
                try:
                    # 상위 5개 행만 직렬화
                    summary = signal_data.head(5).to_dict(orient="records") if hasattr(signal_data, "head") else str(signal_data)
                    self._signal_logger.info(
                        "[PAPER] strategy=%s | signals=%s",
                        strategy_name,
                        _json.dumps(summary, default=str, ensure_ascii=False),
                    )
                except Exception:
                    self._signal_logger.info("[PAPER] strategy=%s | signals=<직렬화 불가>", strategy_name)
            elif isinstance(signal_data, dict):
                self._signal_logger.info(
                    "[PAPER] strategy=%s | signals=%s",
                    strategy_name,
                    _json.dumps(signal_data, default=str, ensure_ascii=False),
                )
            else:
                self._signal_logger.info(
                    "[PAPER] strategy=%s | signals=%s", strategy_name, str(signal_data)
                )

    # ── Alpaca 주문 로거 초기화 (orders.log) ──────
    def _setup_order_logger(self) -> logging.Logger:
        """logs/orders.log 전용 로거."""
        log_dir = Path(self.cfg.get("logging", {}).get("log_dir", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)

        lgr = logging.getLogger("quant.orders")
        if lgr.handlers:
            return lgr

        handler = logging.FileHandler(log_dir / "orders.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        lgr.setLevel(logging.INFO)
        lgr.addHandler(handler)
        lgr.propagate = False
        return lgr

    def _execute_orders(self, orders: dict) -> None:
        broker_mode = self.cfg.get("broker", {}).get("mode", "paper")
        if not orders:
            return

        order_logger = self._setup_order_logger()
        self.logger.info("  주문 실행 [%s 모드] → %d건", broker_mode.upper(), len(orders))

        if broker_mode == "paper":
            self._execute_orders_alpaca_paper(orders, order_logger)
        elif broker_mode == "live":
            self.logger.warning("  Live 모드는 아직 활성화되지 않았습니다. Paper 모드로 폴백합니다.")
            self._execute_orders_alpaca_paper(orders, order_logger)
        else:
            # simulation 모드: 로그만 기록
            for symbol, order in orders.items():
                self.logger.info(
                    "    [SIM] %s | side=%s | qty=%s | price=%s",
                    symbol, order.get("side", "?"),
                    order.get("quantity", "?"), order.get("price", "market"),
                )

    def _execute_orders_alpaca_paper(self, orders: dict, order_logger: logging.Logger) -> None:
        """Alpaca Paper Trading API로 주문 전송 (alpaca-py 사용)."""
        import json as _json

        broker_cfg = self.cfg.get("broker", {})
        paper_cfg = broker_cfg.get("paper", {})
        order_cfg = broker_cfg.get("order", {})

        base_url = paper_cfg.get("base_url", "https://paper-api.alpaca.markets")
        api_key = os.environ.get("ALPACA_API_KEY", "")
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

        if not api_key or not secret_key:
            self.logger.error(
                "  ALPACA_API_KEY / ALPACA_SECRET_KEY 환경변수가 설정되지 않았습니다. "
                ".env 파일을 확인하세요."
            )
            order_logger.error("ORDER_SKIPPED | reason=missing_alpaca_credentials")
            return

        try:
            from alpaca.trading.client import TradingClient
            from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
        except ImportError:
            self.logger.error(
                "  alpaca-py 패키지가 설치되지 않았습니다. "
                "`pip install alpaca-py` 를 실행하세요."
            )
            order_logger.error("ORDER_SKIPPED | reason=alpaca_py_not_installed")
            return

        try:
            client = TradingClient(
                api_key=api_key,
                secret_key=secret_key,
                paper=True,
            )
        except Exception as e:
            self.logger.error("  Alpaca 클라이언트 초기화 실패: %s", e)
            order_logger.error("ORDER_SKIPPED | reason=client_init_failed | error=%s", e)
            return

        tif_map = {
            "day": TimeInForce.DAY,
            "gtc": TimeInForce.GTC,
            "ioc": TimeInForce.IOC,
            "fok": TimeInForce.FOK,
        }
        time_in_force = tif_map.get(
            order_cfg.get("time_in_force", "day"), TimeInForce.DAY
        )
        default_order_type = order_cfg.get("default_type", "market")
        retry_attempts = int(order_cfg.get("retry_attempts", 3))
        retry_delay = float(order_cfg.get("retry_delay_sec", 1))

        for symbol, order in orders.items():
            side_str = str(order.get("side", "buy")).lower()
            qty = order.get("quantity", 1)
            price = order.get("price")

            side = OrderSide.BUY if side_str == "buy" else OrderSide.SELL

            submitted = None
            last_error = None
            for attempt in range(1, retry_attempts + 1):
                try:
                    if default_order_type == "market" or price is None or price == "market":
                        req = MarketOrderRequest(
                            symbol=symbol,
                            qty=qty,
                            side=side,
                            time_in_force=time_in_force,
                        )
                    else:
                        req = LimitOrderRequest(
                            symbol=symbol,
                            qty=qty,
                            side=side,
                            limit_price=float(price),
                            time_in_force=time_in_force,
                        )
                    submitted = client.submit_order(req)
                    break
                except Exception as e:
                    last_error = e
                    self.logger.warning(
                        "  주문 재시도 [%d/%d] %s: %s", attempt, retry_attempts, symbol, e
                    )
                    if attempt < retry_attempts:
                        time.sleep(retry_delay)

            if submitted is not None:
                result_info = {
                    "status": "submitted",
                    "order_id": str(submitted.id),
                    "symbol": symbol,
                    "side": side_str,
                    "qty": qty,
                    "type": default_order_type,
                    "time_in_force": str(time_in_force),
                    "alpaca_status": str(submitted.status),
                }
                self.logger.info(
                    "    ✓ [PAPER] %s | side=%s | qty=%s | order_id=%s | status=%s",
                    symbol, side_str, qty, submitted.id, submitted.status,
                )
                order_logger.info(
                    "ORDER_SUBMITTED | %s", _json.dumps(result_info, default=str, ensure_ascii=False)
                )
            else:
                error_info = {
                    "status": "failed",
                    "symbol": symbol,
                    "side": side_str,
                    "qty": qty,
                    "error": str(last_error),
                }
                self.logger.error(
                    "    ✗ [PAPER] %s 주문 실패 (%d회 재시도): %s", symbol, retry_attempts, last_error
                )
                order_logger.error(
                    "ORDER_FAILED | %s", _json.dumps(error_info, default=str, ensure_ascii=False)
                )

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
                # ReportBuilder API: generate() 메서드 없음 — add_engine_result() + html() 사용
                for name, result in all_results.items():
                    try:
                        builder = report_gen.__class__()   # 전략별 새 ReportBuilder 인스턴스
                        builder.add_engine_result(result)
                        if benchmark is not None:
                            builder.add_benchmark(benchmark, name=benchmark_symbol if 'benchmark_symbol' in locals() else "SPY")
                        strat_report_path = output_path / f"backtest_report_{name}.html"
                        builder.html(output_path=str(strat_report_path))
                        self.logger.info("리포트 생성 완료 [%s] → %s", name, strat_report_path)
                    except Exception as e_inner:
                        self.logger.debug("리포트 생성 실패 [%s]: %s", name, e_inner)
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
