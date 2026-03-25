from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# NumpyEncoder (공통 모듈 사용)
# ─────────────────────────────────────────
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from utils.common import NumpyEncoder  # noqa: F401


# ─────────────────────────────────────────
# Enums
# ─────────────────────────────────────────
class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class SlippageModel(Enum):
    FIXED_SPREAD = "fixed_spread"
    LINEAR_IMPACT = "linear_impact"
    SQRT_IMPACT = "sqrt_impact"


# ─────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────
@dataclass
class Bar:
    """OHLCV bar — single symbol, single timestamp."""
    symbol: str
    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    adj_close: Optional[float] = None

    @property
    def typical_price(self) -> float:
        return (self.high + self.low + self.close) / 3.0


@dataclass
class Order:
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.MARKET
    quantity: float = 0.0
    limit_price: Optional[float] = None
    timestamp: Optional[pd.Timestamp] = None
    status: OrderStatus = OrderStatus.PENDING
    # execution result
    filled_quantity: float = 0.0
    filled_price: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    fill_timestamp: Optional[pd.Timestamp] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trade:
    trade_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    quantity: float = 0.0
    price: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    timestamp: Optional[pd.Timestamp] = None
    pnl: float = 0.0
    order_id: str = ""

    @property
    def gross_value(self) -> float:
        return self.quantity * self.price

    @property
    def net_cost(self) -> float:
        return self.gross_value + self.commission + self.slippage


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0
    avg_cost: float = 0.0
    realized_pnl: float = 0.0
    open_timestamp: Optional[pd.Timestamp] = None

    @property
    def is_flat(self) -> bool:
        return abs(self.quantity) < 1e-9

    def market_value(self, current_price: float) -> float:
        return self.quantity * current_price

    def unrealized_pnl(self, current_price: float) -> float:
        return (current_price - self.avg_cost) * self.quantity

    def update_on_fill(self, quantity: float, price: float) -> float:
        """Update position; returns realized PnL from this fill."""
        realized = 0.0
        if self.quantity == 0:
            self.avg_cost = price
            self.quantity = quantity
            self.open_timestamp = None
        elif (self.quantity > 0 and quantity > 0) or (self.quantity < 0 and quantity < 0):
            # Adding to position — update average cost
            total_cost = self.avg_cost * self.quantity + price * quantity
            self.quantity += quantity
            self.avg_cost = total_cost / self.quantity if self.quantity != 0 else 0.0
        else:
            # Reducing / reversing position
            close_qty = min(abs(quantity), abs(self.quantity))
            realized = (price - self.avg_cost) * close_qty * (1 if self.quantity > 0 else -1)
            self.quantity += quantity
            if abs(self.quantity) < 1e-9:
                self.quantity = 0.0
                self.avg_cost = 0.0
            elif (self.quantity > 0 and quantity > 0) or (self.quantity < 0 and quantity < 0):
                pass  # same direction after partial close – avg_cost unchanged
            else:
                # Reversed — new avg cost is fill price
                self.avg_cost = price
        self.realized_pnl += realized
        return realized


@dataclass
class PortfolioSnapshot:
    timestamp: pd.Timestamp
    cash: float
    equity: float
    positions: Dict[str, float]  # symbol -> quantity
    prices: Dict[str, float]
    total_value: float
    drawdown: float = 0.0


# ─────────────────────────────────────────
# Slippage / Commission models
# ─────────────────────────────────────────
class SlippageCalculator:
    """
    Three slippage models:
      1. fixed_spread  : half-spread × price
      2. linear_impact : k × (order_size / adv)
      3. sqrt_impact   : σ × √(order_size / adv)  (Almgren-Chriss)
    """

    def __init__(
        self,
        model: SlippageModel = SlippageModel.FIXED_SPREAD,
        fixed_spread_bps: float = 5.0,
        linear_impact_coef: float = 0.1,
        sqrt_impact_coef: float = 0.5,
        min_adv_ratio: float = 1e-6,
    ) -> None:
        self.model = model
        self.fixed_spread_bps = fixed_spread_bps
        self.linear_impact_coef = linear_impact_coef
        self.sqrt_impact_coef = sqrt_impact_coef
        self.min_adv_ratio = min_adv_ratio

    def compute(
        self,
        side: OrderSide,
        quantity: float,
        price: float,
        adv: float = 1.0,
        volatility: float = 0.01,
    ) -> Tuple[float, float]:
        """
        Returns (slippage_per_share, fill_price).
        """
        direction = 1 if side == OrderSide.BUY else -1

        if self.model == SlippageModel.FIXED_SPREAD:
            slip = price * (self.fixed_spread_bps / 10_000) * 0.5

        elif self.model == SlippageModel.LINEAR_IMPACT:
            participation = quantity / max(adv, 1)
            slip = price * self.linear_impact_coef * participation

        elif self.model == SlippageModel.SQRT_IMPACT:
            participation = quantity / max(adv, 1)
            slip = price * volatility * self.sqrt_impact_coef * np.sqrt(participation)

        else:
            slip = 0.0

        fill_price = price + direction * slip
        return slip, fill_price


class CommissionModel:
    """Tiered / flat commission model."""

    def __init__(
        self,
        commission_rate: float = 0.001,   # 0.1 %
        min_commission: float = 1.0,
        max_commission_rate: float = 0.05,
    ) -> None:
        self.rate = commission_rate
        self.min_commission = min_commission
        self.max_rate = max_commission_rate

    def compute(self, quantity: float, price: float) -> float:
        gross = abs(quantity * price)
        commission = max(gross * self.rate, self.min_commission)
        commission = min(commission, gross * self.max_rate)
        return commission


# ─────────────────────────────────────────
# Universe Manager  (survival-bias free)
# ─────────────────────────────────────────
class UniverseManager:
    """
    Manages the tradeable universe at each bar.
    Optionally tracks additions/removals to eliminate survivorship bias.
    """

    def __init__(self, symbols: List[str]) -> None:
        self._initial: List[str] = list(symbols)
        # {symbol: (add_date, remove_date)}
        self._schedule: Dict[str, Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]] = {
            s: (None, None) for s in symbols
        }

    def add_symbol(
        self,
        symbol: str,
        from_date: Optional[pd.Timestamp] = None,
    ) -> None:
        self._schedule[symbol] = (from_date, None)

    def remove_symbol(
        self,
        symbol: str,
        until_date: Optional[pd.Timestamp] = None,
    ) -> None:
        existing = self._schedule.get(symbol, (None, None))
        self._schedule[symbol] = (existing[0], until_date)

    def active_symbols(self, ts: pd.Timestamp) -> List[str]:
        active = []
        for sym, (add_dt, rem_dt) in self._schedule.items():
            if add_dt is not None and ts < add_dt:
                continue
            if rem_dt is not None and ts >= rem_dt:
                continue
            active.append(sym)
        return active


# ─────────────────────────────────────────
# Strategy Interface
# ─────────────────────────────────────────
class StrategyBase(ABC):
    """Base class every backtest strategy must implement."""

    def __init__(self, name: str = "Strategy") -> None:
        self.name = name
        self.engine: Optional["BacktestEngine"] = None  # injected by engine

    @abstractmethod
    def on_bar(self, bars: Dict[str, Bar], portfolio: "Portfolio") -> List[Order]:
        """Called once per bar. Return list of orders to submit."""
        ...

    def on_start(self) -> None:
        """Called once before the first bar."""

    def on_end(self) -> None:
        """Called once after the last bar."""


# ─────────────────────────────────────────
# Portfolio
# ─────────────────────────────────────────
class Portfolio:
    def __init__(self, initial_capital: float) -> None:
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.orders: List[Order] = []
        self.equity_curve: List[Dict[str, Any]] = []
        self._peak_value = initial_capital

    # ── accessor helpers ──
    def get_position(self, symbol: str) -> Position:
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)
        return self.positions[symbol]

    def total_value(self, prices: Dict[str, float]) -> float:
        market_val = sum(
            pos.market_value(prices[sym])
            for sym, pos in self.positions.items()
            if not pos.is_flat and sym in prices
        )
        return self.cash + market_val

    def current_drawdown(self, total_val: float) -> float:
        self._peak_value = max(self._peak_value, total_val)
        return (total_val - self._peak_value) / self._peak_value if self._peak_value > 0 else 0.0

    def record_snapshot(self, timestamp: pd.Timestamp, prices: Dict[str, float]) -> None:
        tv = self.total_value(prices)
        dd = self.current_drawdown(tv)
        self.equity_curve.append(
            {
                "timestamp": timestamp,
                "cash": self.cash,
                "equity": tv - self.cash,
                "total_value": tv,
                "drawdown": dd,
                "positions": {
                    sym: pos.quantity
                    for sym, pos in self.positions.items()
                    if not pos.is_flat
                },
            }
        )

    def equity_series(self) -> pd.Series:
        if not self.equity_curve:
            return pd.Series(dtype=float)
        df = pd.DataFrame(self.equity_curve)
        return df.set_index("timestamp")["total_value"]

    # ── apply fill ──
    def apply_fill(self, order: Order) -> Trade:
        pos = self.get_position(order.symbol)
        signed_qty = order.filled_quantity * (1 if order.side == OrderSide.BUY else -1)

        # Deduct cash (buy) or receive cash (sell)
        cash_impact = -signed_qty * order.filled_price - order.commission - order.slippage
        self.cash += cash_impact

        realized = pos.update_on_fill(signed_qty, order.filled_price)

        trade = Trade(
            symbol=order.symbol,
            side=order.side,
            quantity=order.filled_quantity,
            price=order.filled_price,
            commission=order.commission,
            slippage=order.slippage,
            timestamp=order.fill_timestamp,
            pnl=realized,
            order_id=order.order_id,
        )
        self.trades.append(trade)
        return trade


# ─────────────────────────────────────────
# BacktestEngine
# ─────────────────────────────────────────
class BacktestEngine:
    """
    Event-driven bar-by-bar backtesting engine.

    Features
    --------
    - Strict look-ahead bias prevention: strategy sees only current + past bars.
    - Three slippage models (fixed spread / linear impact / sqrt impact).
    - Integrated commission model.
    - Survivorship-bias-free universe management.
    - Parallel multi-strategy execution via ProcessPoolExecutor.
    - Full position / order / trade tracking.
    """

    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        slippage_model: SlippageModel = SlippageModel.SQRT_IMPACT,
        slippage_params: Optional[Dict[str, Any]] = None,
        commission_params: Optional[Dict[str, Any]] = None,
        data_frequency: str = "1D",
        benchmark_symbol: Optional[str] = None,
        max_workers: int = 4,
    ) -> None:
        self.initial_capital = initial_capital
        self.data_frequency = data_frequency
        self.benchmark_symbol = benchmark_symbol
        self.max_workers = max_workers

        sp = slippage_params or {}
        self.slippage_calc = SlippageCalculator(model=slippage_model, **sp)

        cp = commission_params or {}
        self.commission_model = CommissionModel(**cp)

        self._data: Optional[pd.DataFrame] = None       # MultiIndex: (timestamp, symbol)
        self._universe: Optional[UniverseManager] = None
        self._strategy: Optional[StrategyBase] = None
        self._portfolio: Optional[Portfolio] = None

        # ADV / volatility cache keyed by symbol
        self._adv_cache: Dict[str, float] = {}
        self._vol_cache: Dict[str, float] = {}

    # ─── data loading ───────────────────────────────────────────────────────
    def load_data(
        self,
        data: pd.DataFrame,
        price_col: str = "close",
        volume_col: str = "volume",
    ) -> None:
        """
        Expects DataFrame with MultiIndex (timestamp, symbol) or
        columns [timestamp, symbol, open, high, low, close, volume].
        """
        if not isinstance(data.index, pd.MultiIndex):
            required = {"timestamp", "symbol", "open", "high", "low", "close", "volume"}
            missing = required - set(data.columns)
            if missing:
                raise ValueError(f"Missing columns: {missing}")
            data = data.set_index(["timestamp", "symbol"]).sort_index()
        else:
            data = data.sort_index()

        self._data = data
        symbols = data.index.get_level_values("symbol").unique().tolist()
        self._universe = UniverseManager(symbols)
        logger.info(
            "Loaded %d bars for %d symbols (%s – %s)",
            len(data),
            len(symbols),
            data.index.get_level_values("timestamp").min(),
            data.index.get_level_values("timestamp").max(),
        )

    def set_universe_manager(self, manager: UniverseManager) -> None:
        self._universe = manager

    # ─── run single strategy ────────────────────────────────────────────────
    def run(
        self,
        strategy: StrategyBase,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self._data is None:
            raise RuntimeError("No data loaded. Call load_data() first.")

        self._strategy = strategy
        self._strategy.engine = self
        self._portfolio = Portfolio(self.initial_capital)

        timestamps = self._data.index.get_level_values("timestamp").unique().sort_values()
        if start_date:
            timestamps = timestamps[timestamps >= pd.Timestamp(start_date)]
        if end_date:
            timestamps = timestamps[timestamps <= pd.Timestamp(end_date)]

        strategy.on_start()
        t0 = time.time()

        for ts in timestamps:
            self._process_bar(ts)

        strategy.on_end()
        elapsed = time.time() - t0
        logger.info("Backtest complete in %.2f s  (%d bars)", elapsed, len(timestamps))

        return self._build_result(strategy.name, elapsed)

    def _process_bar(self, ts: pd.Timestamp) -> None:
        assert self._data is not None
        assert self._portfolio is not None
        assert self._universe is not None
        assert self._strategy is not None

        active_syms = self._universe.active_symbols(ts)

        # Build current bar dict (no look-ahead: only this bar's OHLCV)
        bars: Dict[str, Bar] = {}
        prices: Dict[str, float] = {}

        try:
            bar_slice = self._data.loc[ts]
        except KeyError:
            return

        for sym in active_syms:
            if sym not in bar_slice.index:
                continue
            row = bar_slice.loc[sym]
            bar = Bar(
                symbol=sym,
                timestamp=ts,
                open=float(row.get("open", row.get("close", 0))),
                high=float(row.get("high", row.get("close", 0))),
                low=float(row.get("low", row.get("close", 0))),
                close=float(row.get("close", 0)),
                volume=float(row.get("volume", 0)),
                adj_close=float(row["adj_close"]) if "adj_close" in row.index else None,
            )
            bars[sym] = bar
            prices[sym] = bar.close
            # Update rolling ADV / vol cache
            self._update_caches(sym, ts)

        # Strategy generates orders
        orders = self._strategy.on_bar(bars, self._portfolio)

        # Fill orders (market orders filled on current bar close)
        for order in orders:
            if order.order_type == OrderType.MARKET and order.symbol in prices:
                self._fill_order(order, prices[order.symbol], bars.get(order.symbol), ts)
            self._portfolio.orders.append(order)  # track all orders including REJECTED

        self._portfolio.record_snapshot(ts, prices)

    def _fill_order(
        self,
        order: Order,
        price: float,
        bar: Optional[Bar],
        ts: pd.Timestamp,
    ) -> None:
        adv = self._adv_cache.get(order.symbol, max(bar.volume if bar else 1, 1))
        if not (np.isfinite(adv) and adv > 0):   # guard: NaN/zero ADV → safe fallback
            adv = max(bar.volume if bar else 1, 1)
        vol = self._vol_cache.get(order.symbol, 0.01)
        if not (np.isfinite(vol) and vol > 0):   # guard: NaN vol → safe fallback
            vol = 0.01

        slip, fill_price = self.slippage_calc.compute(
            side=order.side,
            quantity=order.quantity,
            price=price,
            adv=adv,
            volatility=vol,
        )
        commission = self.commission_model.compute(order.quantity, fill_price)

        # Cash check — scale down BUY quantity if insufficient (avoid hard rejection)
        if order.side == OrderSide.BUY:
            available_cash = self._portfolio.cash * 0.99  # 1% buffer
            if available_cash <= 0:
                order.status = OrderStatus.REJECTED
                logger.warning("Order rejected (no cash): %s", order.symbol)
                return
            max_affordable = available_cash / (fill_price * 1.002)  # include ~0.2% cost buffer
            if max_affordable < 1.0:
                order.status = OrderStatus.REJECTED
                logger.warning("Order rejected (insufficient cash for min 1 share): %s", order.symbol)
                return
            if order.quantity > max_affordable:
                adjusted_qty = max(1.0, int(max_affordable))
                logger.debug(
                    "Order quantity reduced for %s: %.0f → %.0f (cash=%.0f)",
                    order.symbol, order.quantity, adjusted_qty, self._portfolio.cash
                )
                order.quantity = adjusted_qty
                # Recompute slippage/commission for adjusted quantity
                slip, fill_price = self.slippage_calc.compute(
                    side=order.side,
                    quantity=order.quantity,
                    price=fill_price,
                    adv=adv,
                    volatility=vol,
                )
                commission = self.commission_model.compute(order.quantity, fill_price)

        order.filled_quantity = order.quantity
        order.filled_price = fill_price
        order.slippage = slip * order.quantity
        order.commission = commission
        order.fill_timestamp = ts
        order.status = OrderStatus.FILLED

        self._portfolio.apply_fill(order)

    def _update_caches(self, symbol: str, ts: pd.Timestamp, window: int = 20) -> None:
        assert self._data is not None
        try:
            hist = self._data.xs(symbol, level="symbol")["close"]
            hist = hist[hist.index <= ts].tail(window)
            if len(hist) >= 3:  # need ≥3 rows so pct_change gives ≥2 returns → valid std
                returns = hist.pct_change().dropna()
                vol_val = float(returns.std())
                if np.isfinite(vol_val) and vol_val > 0:  # guard: only store valid values
                    self._vol_cache[symbol] = vol_val
        except (KeyError, Exception):
            pass  # vol cache: best-effort; safe to skip if data is unavailable

        try:
            vol_hist = self._data.xs(symbol, level="symbol")["volume"]
            vol_hist = vol_hist[vol_hist.index <= ts].tail(window)
            if len(vol_hist) > 0:
                adv_val = float(vol_hist.mean())
                if np.isfinite(adv_val) and adv_val > 0:  # guard: only store valid values
                    self._adv_cache[symbol] = adv_val
        except (KeyError, Exception):
            pass  # adv cache: best-effort; safe to skip if data is unavailable

    # ─── parallel multi-strategy run ────────────────────────────────────────
    def run_parallel(
        self,
        strategies: List[StrategyBase],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Run multiple strategies in parallel using ProcessPoolExecutor.
        Each worker gets a copy of data + engine config.
        """
        if self._data is None:
            raise RuntimeError("No data loaded.")

        configs = [
            _StrategyRunConfig(
                initial_capital=self.initial_capital,
                slippage_model=self.slippage_calc.model,
                slippage_params=_slippage_params_from(self.slippage_calc),
                commission_params=_commission_params_from(self.commission_model),
                data=self._data.copy(),
                strategy=strategy,
                start_date=start_date,
                end_date=end_date,
            )
            for strategy in strategies
        ]

        results = []
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_run_strategy_worker, cfg): cfg.strategy.name for cfg in configs}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info("Parallel strategy '%s' finished.", name)
                except Exception as exc:
                    logger.error("Strategy '%s' raised: %s", name, exc)
                    results.append({"strategy": name, "error": str(exc)})

        return results

    # ─── result builder ──────────────────────────────────────────────────────
    def _build_result(self, strategy_name: str, elapsed: float) -> Dict[str, Any]:
        assert self._portfolio is not None

        equity = self._portfolio.equity_series()
        trades_df = _trades_to_df(self._portfolio.trades)

        result = {
            "strategy": strategy_name,
            "elapsed_seconds": round(elapsed, 3),
            "initial_capital": self.initial_capital,
            "final_value": float(equity.iloc[-1]) if len(equity) > 0 else self.initial_capital,
            "total_return_pct": (
                float((equity.iloc[-1] / self.initial_capital - 1) * 100) if len(equity) > 0 else 0.0
            ),
            "num_trades": len(self._portfolio.trades),
            "equity_curve": equity,
            "trades": trades_df,
            "orders": self._portfolio.orders,
            "positions": {
                sym: {
                    "quantity": pos.quantity,
                    "avg_cost": pos.avg_cost,
                    "realized_pnl": pos.realized_pnl,
                }
                for sym, pos in self._portfolio.positions.items()
            },
            "portfolio": self._portfolio,
        }
        return result

    # ─── convenience: serialise result ──────────────────────────────────────
    @staticmethod
    def result_to_json(result: Dict[str, Any]) -> str:
        """Serialise backtest result to JSON-safe string."""
        safe: Dict[str, Any] = {}
        for k, v in result.items():
            if k in ("portfolio", "orders"):
                continue  # skip non-serialisable objects
            if isinstance(v, pd.Series):
                safe[k] = {str(idx): val for idx, val in v.items()}
            elif isinstance(v, pd.DataFrame):
                safe[k] = v.to_dict(orient="records")
            else:
                safe[k] = v
        return json.dumps(safe, cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Helpers for parallel execution
# ─────────────────────────────────────────
@dataclass
class _StrategyRunConfig:
    initial_capital: float
    slippage_model: SlippageModel
    slippage_params: Dict[str, Any]
    commission_params: Dict[str, Any]
    data: pd.DataFrame
    strategy: StrategyBase
    start_date: Optional[str]
    end_date: Optional[str]


def _run_strategy_worker(cfg: _StrategyRunConfig) -> Dict[str, Any]:
    """Top-level function for multiprocessing (must be picklable)."""
    engine = BacktestEngine(
        initial_capital=cfg.initial_capital,
        slippage_model=cfg.slippage_model,
        slippage_params=cfg.slippage_params,
        commission_params=cfg.commission_params,
    )
    engine._data = cfg.data
    symbols = cfg.data.index.get_level_values("symbol").unique().tolist()
    engine._universe = UniverseManager(symbols)
    return engine.run(cfg.strategy, cfg.start_date, cfg.end_date)


def _slippage_params_from(calc: SlippageCalculator) -> Dict[str, Any]:
    return {
        "fixed_spread_bps": calc.fixed_spread_bps,
        "linear_impact_coef": calc.linear_impact_coef,
        "sqrt_impact_coef": calc.sqrt_impact_coef,
    }


def _commission_params_from(model: CommissionModel) -> Dict[str, Any]:
    return {
        "commission_rate": model.rate,
        "min_commission": model.min_commission,
        "max_commission_rate": model.max_rate,
    }


def _trades_to_df(trades: List[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame(
            columns=["trade_id", "symbol", "side", "quantity", "price",
                     "commission", "slippage", "timestamp", "pnl"]
        )
    return pd.DataFrame(
        [
            {
                "trade_id": t.trade_id,
                "symbol": t.symbol,
                "side": t.side.value,
                "quantity": t.quantity,
                "price": t.price,
                "commission": t.commission,
                "slippage": t.slippage,
                "timestamp": t.timestamp,
                "pnl": t.pnl,
            }
            for t in trades
        ]
    )


# ─────────────────────────────────────────
# Simple example strategy (smoke test)
# ─────────────────────────────────────────
class SimpleMovingAverageCrossStrategy(StrategyBase):
    """
    Long when close > SMA(fast), flat otherwise.
    Demonstrates the StrategyBase interface.
    """

    def __init__(
        self,
        fast_period: int = 10,
        slow_period: int = 30,
        target_position_value: float = 100_000.0,
    ) -> None:
        super().__init__(name=f"SMA_{fast_period}_{slow_period}")
        self.fast = fast_period
        self.slow = slow_period
        self.target_pos_val = target_position_value
        self._price_history: Dict[str, List[float]] = defaultdict(list)

    def on_bar(self, bars: Dict[str, Bar], portfolio: "Portfolio") -> List[Order]:
        orders: List[Order] = []

        for sym, bar in bars.items():
            self._price_history[sym].append(bar.close)
            hist = self._price_history[sym]

            if len(hist) < self.slow:
                continue

            fast_ma = float(np.mean(hist[-self.fast:]))
            slow_ma = float(np.mean(hist[-self.slow:]))

            pos = portfolio.get_position(sym)
            target_qty = int(self.target_pos_val / bar.close) if bar.close > 0 else 0

            if fast_ma > slow_ma and pos.is_flat:
                orders.append(
                    Order(
                        symbol=sym,
                        side=OrderSide.BUY,
                        order_type=OrderType.MARKET,
                        quantity=float(target_qty),
                        timestamp=bar.timestamp,
                    )
                )
            elif fast_ma <= slow_ma and not pos.is_flat and pos.quantity > 0:
                orders.append(
                    Order(
                        symbol=sym,
                        side=OrderSide.SELL,
                        order_type=OrderType.MARKET,
                        quantity=abs(pos.quantity),
                        timestamp=bar.timestamp,
                    )
                )

        return orders


# ─────────────────────────────────────────
# Quick smoke-test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Generate synthetic OHLCV
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", "2023-12-31", freq="B")
    symbols = ["AAPL", "MSFT", "GOOGL"]

    rows = []
    for sym in symbols:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0003, 0.015)
            price *= 1 + ret
            rows.append(
                {
                    "timestamp": d,
                    "symbol": sym,
                    "open": price * (1 + rng.uniform(-0.002, 0.002)),
                    "high": price * (1 + rng.uniform(0, 0.01)),
                    "low": price * (1 - rng.uniform(0, 0.01)),
                    "close": price,
                    "volume": float(rng.integers(1_000_000, 10_000_000)),
                }
            )

    df = pd.DataFrame(rows)

    engine = BacktestEngine(
        initial_capital=1_000_000,
        slippage_model=SlippageModel.SQRT_IMPACT,
        slippage_params={"sqrt_impact_coef": 0.3},
        commission_params={"commission_rate": 0.0005},
    )
    engine.load_data(df)

    strategy = SimpleMovingAverageCrossStrategy(fast_period=10, slow_period=30)
    result = engine.run(strategy)

    print(f"\n{'='*60}")
    print(f"Strategy    : {result['strategy']}")
    print(f"Final Value : ${result['final_value']:,.0f}")
    print(f"Total Return: {result['total_return_pct']:.2f}%")
    print(f"Num Trades  : {result['num_trades']}")
    print(f"Elapsed     : {result['elapsed_seconds']:.3f}s")
    print(f"{'='*60}\n")

    # Serialise
    json_str = BacktestEngine.result_to_json(result)
    print("JSON preview (first 500 chars):")
    print(json_str[:500])
