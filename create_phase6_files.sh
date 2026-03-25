#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "📁 Phase 6 백테스팅 프레임워크 파일 생성 중..."

mkdir -p "backtesting"

echo "  → backtesting/engine.py"
cat > "backtesting/engine.py" << 'PHASE6_HEREDOC_END'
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
# NumpyEncoder
# ─────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime, date)):
            return str(obj)
        if isinstance(obj, pd.Series):
            return obj.tolist()
        return super().default(obj)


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
                self._portfolio.orders.append(order)

        self._portfolio.record_snapshot(ts, prices)

    def _fill_order(
        self,
        order: Order,
        price: float,
        bar: Optional[Bar],
        ts: pd.Timestamp,
    ) -> None:
        adv = self._adv_cache.get(order.symbol, max(bar.volume if bar else 1, 1))
        vol = self._vol_cache.get(order.symbol, 0.01)

        slip, fill_price = self.slippage_calc.compute(
            side=order.side,
            quantity=order.quantity,
            price=price,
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

        # Cash check — reject if insufficient
        if order.side == OrderSide.BUY:
            total_cost = order.filled_quantity * fill_price + commission + order.slippage
            if total_cost > self._portfolio.cash * 1.01:  # 1% tolerance
                order.status = OrderStatus.REJECTED
                return

        self._portfolio.apply_fill(order)

    def _update_caches(self, symbol: str, ts: pd.Timestamp, window: int = 20) -> None:
        assert self._data is not None
        try:
            hist = self._data.xs(symbol, level="symbol")["close"]
            hist = hist[hist.index <= ts].tail(window)
            if len(hist) >= 2:
                returns = hist.pct_change().dropna()
                self._vol_cache[symbol] = float(returns.std())
        except (KeyError, Exception):
            pass

        try:
            vol_hist = self._data.xs(symbol, level="symbol")["volume"]
            vol_hist = vol_hist[vol_hist.index <= ts].tail(window)
            if len(vol_hist) > 0:
                self._adv_cache[symbol] = float(vol_hist.mean())
        except (KeyError, Exception):
            pass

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
PHASE6_HEREDOC_END

echo "  → backtesting/performance.py"
cat > "backtesting/performance.py" << 'PHASE6_HEREDOC_END'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ─────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        return super().default(obj)


# ─────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────
@dataclass
class ReturnMetrics:
    total_return: float = 0.0
    annualized_return: float = 0.0
    annualized_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    omega_ratio: float = 0.0
    information_ratio: float = 0.0


@dataclass
class DrawdownMetrics:
    max_drawdown: float = 0.0
    max_drawdown_start: Optional[pd.Timestamp] = None
    max_drawdown_end: Optional[pd.Timestamp] = None
    max_drawdown_recovery: Optional[pd.Timestamp] = None
    avg_drawdown: float = 0.0
    max_drawdown_duration_days: int = 0
    recovery_duration_days: int = 0
    ulcer_index: float = 0.0


@dataclass
class TradeMetrics:
    num_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    win_loss_ratio: float = 0.0
    avg_holding_days: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    expectancy: float = 0.0
    avg_trade_pnl: float = 0.0
    total_commission: float = 0.0
    total_slippage: float = 0.0


@dataclass
class BenchmarkMetrics:
    alpha: float = 0.0
    beta: float = 0.0
    correlation: float = 0.0
    tracking_error: float = 0.0
    information_ratio: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    benchmark_return: float = 0.0


@dataclass
class PerformanceReport:
    strategy_name: str = ""
    start_date: str = ""
    end_date: str = ""
    num_bars: int = 0
    initial_capital: float = 0.0
    final_value: float = 0.0
    returns: ReturnMetrics = field(default_factory=ReturnMetrics)
    drawdown: DrawdownMetrics = field(default_factory=DrawdownMetrics)
    trades: TradeMetrics = field(default_factory=TradeMetrics)
    benchmark: Optional[BenchmarkMetrics] = None
    rolling_sharpe: Optional[pd.Series] = None
    monthly_returns: Optional[pd.DataFrame] = None
    annual_returns: Optional[pd.Series] = None
    strategy_contribution: Optional[pd.DataFrame] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "strategy_name": self.strategy_name,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "num_bars": self.num_bars,
            "initial_capital": self.initial_capital,
            "final_value": self.final_value,
            "returns": self.returns.__dict__,
            "drawdown": {
                k: str(v) if isinstance(v, pd.Timestamp) else v
                for k, v in self.drawdown.__dict__.items()
            },
            "trades": self.trades.__dict__,
        }
        if self.benchmark:
            d["benchmark"] = self.benchmark.__dict__
        if self.rolling_sharpe is not None:
            d["rolling_sharpe"] = {str(k): v for k, v in self.rolling_sharpe.items()}
        if self.monthly_returns is not None:
            d["monthly_returns"] = self.monthly_returns.to_dict()
        if self.annual_returns is not None:
            d["annual_returns"] = {str(k): v for k, v in self.annual_returns.items()}
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Core computation helpers
# ─────────────────────────────────────────
def _to_returns(equity: pd.Series) -> pd.Series:
    """Equity curve → simple daily returns, drop NaN."""
    return equity.pct_change().dropna()


def _annualisation_factor(freq: str = "1D") -> float:
    mapping = {
        "1D": 252.0, "D": 252.0,
        "1W": 52.0,  "W": 52.0,
        "1M": 12.0,  "M": 12.0,
        "1H": 252 * 6.5, "H": 252 * 6.5,
    }
    return mapping.get(freq, 252.0)


def compute_sharpe(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> float:
    ann = _annualisation_factor(freq)
    excess = returns - risk_free_rate / ann
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(ann))


def compute_sortino(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> float:
    ann = _annualisation_factor(freq)
    excess = returns - risk_free_rate / ann
    downside = excess[excess < 0]
    downside_std = downside.std()
    if downside_std == 0 or np.isnan(downside_std) or len(downside) == 0:
        return 0.0
    return float(excess.mean() / downside_std * np.sqrt(ann))


def compute_calmar(
    returns: pd.Series,
    freq: str = "1D",
) -> float:
    ann = _annualisation_factor(freq)
    ann_ret = (1 + returns).prod() ** (ann / len(returns)) - 1
    equity = (1 + returns).cumprod()
    dd = _max_drawdown_value(equity)
    if abs(dd) < 1e-9:
        return 0.0
    return float(ann_ret / abs(dd))


def compute_omega(
    returns: pd.Series,
    threshold: float = 0.0,
) -> float:
    excess = returns - threshold
    gains = excess[excess > 0].sum()
    losses = abs(excess[excess < 0].sum())
    if losses == 0:
        return float("inf")
    return float(gains / losses)


def _max_drawdown_value(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    return float(dd.min())


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    roll_max = equity.cummax()
    return (equity - roll_max) / roll_max


def compute_ulcer_index(equity: pd.Series) -> float:
    dd = compute_drawdown_series(equity)
    return float(np.sqrt((dd ** 2).mean()))


# ─────────────────────────────────────────
# Drawdown full analysis
# ─────────────────────────────────────────
def analyse_drawdowns(equity: pd.Series) -> DrawdownMetrics:
    dd_series = compute_drawdown_series(equity)
    mdd = float(dd_series.min())

    if mdd == 0.0:
        return DrawdownMetrics(max_drawdown=0.0, ulcer_index=0.0)

    # Locate worst drawdown period
    end_idx = dd_series.idxmin()
    peak_series = equity.loc[:end_idx]
    start_idx = peak_series.idxmax()

    # Recovery: first bar after end_idx where equity >= peak
    peak_val = equity[start_idx]
    after_trough = equity.loc[end_idx:]
    recovered = after_trough[after_trough >= peak_val]
    recovery_idx = recovered.index[0] if len(recovered) > 0 else None

    # Duration helpers
    def _days(a: Optional[pd.Timestamp], b: Optional[pd.Timestamp]) -> int:
        if a is None or b is None:
            return 0
        delta = b - a
        return int(getattr(delta, "days", 0))

    avg_dd = float(dd_series[dd_series < 0].mean()) if (dd_series < 0).any() else 0.0
    ulcer = compute_ulcer_index(equity)

    return DrawdownMetrics(
        max_drawdown=mdd,
        max_drawdown_start=start_idx,
        max_drawdown_end=end_idx,
        max_drawdown_recovery=recovery_idx,
        avg_drawdown=avg_dd,
        max_drawdown_duration_days=_days(start_idx, end_idx),
        recovery_duration_days=_days(end_idx, recovery_idx),
        ulcer_index=ulcer,
    )


# ─────────────────────────────────────────
# Rolling performance
# ─────────────────────────────────────────
def rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> pd.Series:
    ann = _annualisation_factor(freq)
    excess = returns - risk_free_rate / ann

    roll_mean = excess.rolling(window).mean()
    roll_std = excess.rolling(window).std()
    rs = roll_mean / roll_std * np.sqrt(ann)
    rs.name = f"rolling_sharpe_{window}d"
    return rs.dropna()


def rolling_returns(
    equity: pd.Series,
    window: int = 252,
) -> pd.Series:
    return equity.pct_change(window).dropna()


def rolling_volatility(
    returns: pd.Series,
    window: int = 63,
    freq: str = "1D",
) -> pd.Series:
    ann = _annualisation_factor(freq)
    return returns.rolling(window).std() * np.sqrt(ann)


# ─────────────────────────────────────────
# Benchmark analysis
# ─────────────────────────────────────────
def analyse_benchmark(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0,
    freq: str = "1D",
) -> BenchmarkMetrics:
    ann = _annualisation_factor(freq)

    # Align
    strat, bench = strategy_returns.align(benchmark_returns, join="inner")
    if len(strat) < 2:
        return BenchmarkMetrics()

    # Beta / Alpha via OLS
    cov_matrix = np.cov(strat.values, bench.values)
    bench_var = cov_matrix[1, 1]
    beta = float(cov_matrix[0, 1] / bench_var) if bench_var > 1e-12 else 0.0

    ann_strat = (1 + strat).prod() ** (ann / len(strat)) - 1
    ann_bench = (1 + bench).prod() ** (ann / len(bench)) - 1
    rf = risk_free_rate
    alpha = float(ann_strat - rf - beta * (ann_bench - rf))

    # Tracking error & IR
    active = strat - bench
    te = float(active.std() * np.sqrt(ann))
    ir = float(active.mean() / active.std() * np.sqrt(ann)) if active.std() > 0 else 0.0

    # Correlation
    corr = float(strat.corr(bench))

    # Up/Down capture
    up_mask = bench > 0
    down_mask = bench < 0
    up_capture = (
        float((1 + strat[up_mask]).prod() ** (ann / up_mask.sum()) - 1) /
        float((1 + bench[up_mask]).prod() ** (ann / up_mask.sum()) - 1)
        if up_mask.sum() > 0 and (1 + bench[up_mask]).prod() != 1 else 0.0
    )
    down_capture = (
        float((1 + strat[down_mask]).prod() ** (ann / down_mask.sum()) - 1) /
        float((1 + bench[down_mask]).prod() ** (ann / down_mask.sum()) - 1)
        if down_mask.sum() > 0 and (1 + bench[down_mask]).prod() != 1 else 0.0
    )

    return BenchmarkMetrics(
        alpha=alpha,
        beta=beta,
        correlation=corr,
        tracking_error=te,
        information_ratio=ir,
        up_capture=up_capture,
        down_capture=down_capture,
        benchmark_return=float(ann_bench),
    )


# ─────────────────────────────────────────
# Monthly / Annual return heatmap data
# ─────────────────────────────────────────
def monthly_returns_table(equity: pd.Series) -> pd.DataFrame:
    """
    Returns DataFrame(index=year, columns=month 1-12 + 'Annual').
    Values are percentage returns.
    """
    monthly = equity.resample("ME").last().pct_change().dropna()
    df = monthly.to_frame("ret")
    df["year"] = df.index.year
    df["month"] = df.index.month

    pivot = df.pivot_table(values="ret", index="year", columns="month", aggfunc="sum")
    pivot.columns = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][:len(pivot.columns)]

    # Fill full month grid
    all_months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    for m in all_months:
        if m not in pivot.columns:
            pivot[m] = np.nan
    pivot = pivot[all_months]

    # Annual column — align by year index
    annual = equity.resample("YE").last().pct_change().dropna()
    annual.index = annual.index.year
    pivot["Annual"] = pivot.index.map(lambda y: annual.get(y, np.nan))

    return (pivot * 100).round(2)


def annual_returns(equity: pd.Series) -> pd.Series:
    return equity.resample("YE").last().pct_change().dropna() * 100


# ─────────────────────────────────────────
# Trade analysis
# ─────────────────────────────────────────
def analyse_trades(trades_df: pd.DataFrame) -> TradeMetrics:
    if trades_df is None or len(trades_df) == 0:
        return TradeMetrics()

    pnl = trades_df["pnl"].values
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]

    win_rate = len(wins) / len(pnl) if len(pnl) > 0 else 0.0
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    profit_factor = (
        float(wins.sum() / abs(losses.sum()))
        if len(losses) > 0 and abs(losses.sum()) > 0
        else float("inf")
    )
    win_loss_ratio = float(abs(avg_win / avg_loss)) if avg_loss != 0 else float("inf")
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    # Holding period
    avg_holding = 0.0
    if "timestamp" in trades_df.columns and len(trades_df) >= 2:
        try:
            ts = pd.to_datetime(trades_df["timestamp"])
            avg_holding = float((ts.max() - ts.min()).days / max(len(ts) // 2, 1))
        except Exception:
            pass

    total_commission = float(trades_df["commission"].sum()) if "commission" in trades_df.columns else 0.0
    total_slippage = float(trades_df["slippage"].sum()) if "slippage" in trades_df.columns else 0.0

    return TradeMetrics(
        num_trades=len(trades_df),
        win_rate=float(win_rate),
        profit_factor=profit_factor,
        avg_win=avg_win,
        avg_loss=avg_loss,
        win_loss_ratio=win_loss_ratio,
        avg_holding_days=avg_holding,
        largest_win=float(wins.max()) if len(wins) > 0 else 0.0,
        largest_loss=float(losses.min()) if len(losses) > 0 else 0.0,
        expectancy=float(expectancy),
        avg_trade_pnl=float(pnl.mean()),
        total_commission=total_commission,
        total_slippage=total_slippage,
    )


# ─────────────────────────────────────────
# Strategy contribution (multi-strategy)
# ─────────────────────────────────────────
def strategy_contribution(
    strategy_equities: Dict[str, pd.Series],
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Given per-strategy equity curves, compute contribution metrics.
    Returns DataFrame with columns: strategy, total_return, sharpe, weight, contribution.
    """
    rows = []
    for name, eq in strategy_equities.items():
        if len(eq) < 2:
            continue
        rets = _to_returns(eq)
        total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1)
        sharpe = compute_sharpe(rets)
        weight = (weights or {}).get(name, 1.0 / len(strategy_equities))
        rows.append(
            {
                "strategy": name,
                "total_return_pct": round(total_ret * 100, 2),
                "sharpe": round(sharpe, 3),
                "weight": round(weight, 4),
                "weighted_return_pct": round(total_ret * weight * 100, 2),
            }
        )
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["contribution_pct"] = (
            df["weighted_return_pct"] / df["weighted_return_pct"].abs().sum() * 100
        ).round(2)
    return df


# ─────────────────────────────────────────
# Main PerformanceAnalyser
# ─────────────────────────────────────────
class PerformanceAnalyser:
    """
    Comprehensive performance measurement for a single backtest result.

    Usage
    -----
    analyser = PerformanceAnalyser(freq="1D", risk_free_rate=0.05)
    report = analyser.analyse(
        equity_curve   = result["equity_curve"],
        trades_df      = result["trades"],
        strategy_name  = result["strategy"],
        benchmark      = spy_equity_curve,   # optional
    )
    print(report.to_json())
    """

    def __init__(
        self,
        freq: str = "1D",
        risk_free_rate: float = 0.0,
        rolling_sharpe_window: int = 252,
    ) -> None:
        self.freq = freq
        self.rfr = risk_free_rate
        self.rs_window = rolling_sharpe_window

    # ── main entry ───────────────────────────────────────────────────────────
    def analyse(
        self,
        equity_curve: pd.Series,
        trades_df: Optional[pd.DataFrame] = None,
        strategy_name: str = "Strategy",
        benchmark: Optional[pd.Series] = None,
        initial_capital: Optional[float] = None,
    ) -> PerformanceReport:

        equity = equity_curve.dropna().sort_index()
        if len(equity) < 2:
            logger.warning("Equity curve too short for analysis.")
            return PerformanceReport(strategy_name=strategy_name)

        returns = _to_returns(equity)
        ann = _annualisation_factor(self.freq)

        # ── Return metrics ──
        total_ret = float(equity.iloc[-1] / equity.iloc[0] - 1)
        n = len(returns)
        ann_ret = float((1 + total_ret) ** (ann / n) - 1) if n > 0 else 0.0
        ann_vol = float(returns.std() * np.sqrt(ann))

        ret_metrics = ReturnMetrics(
            total_return=round(total_ret * 100, 4),
            annualized_return=round(ann_ret * 100, 4),
            annualized_volatility=round(ann_vol * 100, 4),
            sharpe_ratio=round(compute_sharpe(returns, self.rfr, self.freq), 4),
            sortino_ratio=round(compute_sortino(returns, self.rfr, self.freq), 4),
            calmar_ratio=round(compute_calmar(returns, self.freq), 4),
            omega_ratio=round(compute_omega(returns), 4),
            information_ratio=0.0,  # filled by benchmark section if available
        )

        # ── Drawdown metrics ──
        dd_metrics = analyse_drawdowns(equity)

        # ── Trade metrics ──
        trade_metrics = analyse_trades(trades_df) if trades_df is not None else TradeMetrics()

        # ── Benchmark ──
        bench_metrics: Optional[BenchmarkMetrics] = None
        if benchmark is not None:
            bench_ret = _to_returns(benchmark.dropna().sort_index())
            bench_metrics = analyse_benchmark(returns, bench_ret, self.rfr, self.freq)
            ret_metrics.information_ratio = round(bench_metrics.information_ratio, 4)

        # ── Rolling sharpe ──
        rs = rolling_sharpe(returns, self.rs_window, self.rfr, self.freq)

        # ── Monthly / annual tables ──
        monthly = monthly_returns_table(equity)
        annual = annual_returns(equity)

        cap = initial_capital if initial_capital is not None else float(equity.iloc[0])

        return PerformanceReport(
            strategy_name=strategy_name,
            start_date=str(equity.index[0]),
            end_date=str(equity.index[-1]),
            num_bars=len(equity),
            initial_capital=cap,
            final_value=float(equity.iloc[-1]),
            returns=ret_metrics,
            drawdown=dd_metrics,
            trades=trade_metrics,
            benchmark=bench_metrics,
            rolling_sharpe=rs,
            monthly_returns=monthly,
            annual_returns=annual,
        )

    # ── convenience: compare multiple strategies ─────────────────────────────
    def compare(
        self,
        results: List[Dict[str, Any]],
        benchmark: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Accept list of engine result dicts, return comparison DataFrame.
        """
        rows = []
        for res in results:
            eq = res.get("equity_curve")
            if eq is None or len(eq) < 2:
                continue
            report = self.analyse(
                equity_curve=eq,
                trades_df=res.get("trades"),
                strategy_name=res.get("strategy", "?"),
                benchmark=benchmark,
                initial_capital=res.get("initial_capital"),
            )
            r = report.returns
            d = report.drawdown
            t = report.trades
            row: Dict[str, Any] = {
                "strategy": report.strategy_name,
                "total_return_%": r.total_return,
                "ann_return_%": r.annualized_return,
                "ann_vol_%": r.annualized_volatility,
                "sharpe": r.sharpe_ratio,
                "sortino": r.sortino_ratio,
                "calmar": r.calmar_ratio,
                "omega": r.omega_ratio,
                "max_dd_%": round(d.max_drawdown * 100, 2),
                "ulcer_index": round(d.ulcer_index, 4),
                "num_trades": t.num_trades,
                "win_rate_%": round(t.win_rate * 100, 2),
                "profit_factor": t.profit_factor,
                "expectancy": t.expectancy,
            }
            if report.benchmark:
                row["alpha_%"] = round(report.benchmark.alpha * 100, 3)
                row["beta"] = round(report.benchmark.beta, 3)
                row["ir"] = round(report.benchmark.information_ratio, 3)
                row["tracking_err_%"] = round(report.benchmark.tracking_error * 100, 3)
            rows.append(row)

        return pd.DataFrame(rows).set_index("strategy") if rows else pd.DataFrame()

    # ── print summary ─────────────────────────────────────────────────────────
    @staticmethod
    def print_summary(report: PerformanceReport) -> str:
        r = report.returns
        d = report.drawdown
        t = report.trades
        lines = [
            "=" * 62,
            f"  PERFORMANCE REPORT — {report.strategy_name}",
            "=" * 62,
            f"  Period       : {report.start_date}  →  {report.end_date}",
            f"  Bars         : {report.num_bars}",
            f"  Capital      : ${report.initial_capital:>12,.0f}",
            f"  Final Value  : ${report.final_value:>12,.0f}",
            "-" * 62,
            "  RETURNS",
            f"    Total Return      : {r.total_return:>9.2f}%",
            f"    Annualised Return : {r.annualized_return:>9.2f}%",
            f"    Annualised Vol    : {r.annualized_volatility:>9.2f}%",
            f"    Sharpe Ratio      : {r.sharpe_ratio:>9.4f}",
            f"    Sortino Ratio     : {r.sortino_ratio:>9.4f}",
            f"    Calmar Ratio      : {r.calmar_ratio:>9.4f}",
            f"    Omega Ratio       : {r.omega_ratio:>9.4f}",
            "-" * 62,
            "  DRAWDOWN",
            f"    Max Drawdown      : {d.max_drawdown * 100:>9.2f}%",
            f"    Avg Drawdown      : {d.avg_drawdown * 100:>9.2f}%",
            f"    Max DD Duration   : {d.max_drawdown_duration_days:>9} days",
            f"    Recovery Duration : {d.recovery_duration_days:>9} days",
            f"    Ulcer Index       : {d.ulcer_index:>9.4f}",
            f"    DD Start          : {d.max_drawdown_start}",
            f"    DD End            : {d.max_drawdown_end}",
            f"    DD Recovery       : {d.max_drawdown_recovery}",
            "-" * 62,
            "  TRADES",
            f"    Num Trades        : {t.num_trades:>9}",
            f"    Win Rate          : {t.win_rate * 100:>9.2f}%",
            f"    Profit Factor     : {t.profit_factor:>9.4f}",
            f"    Avg Win           : ${t.avg_win:>10,.2f}",
            f"    Avg Loss          : ${t.avg_loss:>10,.2f}",
            f"    Win/Loss Ratio    : {t.win_loss_ratio:>9.4f}",
            f"    Expectancy        : ${t.expectancy:>10,.2f}",
            f"    Avg Holding (d)   : {t.avg_holding_days:>9.1f}",
            f"    Total Commission  : ${t.total_commission:>10,.2f}",
            f"    Total Slippage    : ${t.total_slippage:>10,.2f}",
        ]
        if report.benchmark:
            b = report.benchmark
            lines += [
                "-" * 62,
                "  BENCHMARK",
                f"    Alpha             : {b.alpha * 100:>9.3f}%",
                f"    Beta              : {b.beta:>9.4f}",
                f"    Correlation       : {b.correlation:>9.4f}",
                f"    Tracking Error    : {b.tracking_error * 100:>9.3f}%",
                f"    Information Ratio : {b.information_ratio:>9.4f}",
                f"    Up Capture        : {b.up_capture * 100:>9.2f}%",
                f"    Down Capture      : {b.down_capture * 100:>9.2f}%",
            ]
        if report.annual_returns is not None and len(report.annual_returns) > 0:
            lines += ["-" * 62, "  ANNUAL RETURNS"]
            for yr, ret in report.annual_returns.items():
                lines.append(f"    {str(yr)[:4]}              : {ret:>9.2f}%")
        lines.append("=" * 62)
        summary = "\n".join(lines)
        print(summary)
        return summary


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # ── Import engine and run quick backtest ──
    from backtesting.engine import (
        BacktestEngine, SlippageModel, SimpleMovingAverageCrossStrategy,
    )

    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-01-01", "2023-12-31", freq="B")
    symbols = ["AAPL", "MSFT"]
    rows = []
    for sym in symbols:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0004, 0.016)
            price = max(price * (1 + ret), 1)
            rows.append({
                "timestamp": d, "symbol": sym,
                "open": price, "high": price * 1.005, "low": price * 0.995,
                "close": price, "volume": float(rng.integers(500_000, 5_000_000)),
            })

    df = pd.DataFrame(rows)

    engine = BacktestEngine(
        initial_capital=1_000_000,
        slippage_model=SlippageModel.SQRT_IMPACT,
        commission_params={"commission_rate": 0.0005},
    )
    engine.load_data(df)
    result = engine.run(SimpleMovingAverageCrossStrategy(10, 30))

    # Benchmark: simple buy-and-hold AAPL
    bh_prices = df[df["symbol"] == "AAPL"].set_index("timestamp")["close"]
    bh_equity = bh_prices / bh_prices.iloc[0] * 1_000_000

    analyser = PerformanceAnalyser(freq="1D", risk_free_rate=0.04)
    report = analyser.analyse(
        equity_curve=result["equity_curve"],
        trades_df=result["trades"],
        strategy_name=result["strategy"],
        benchmark=bh_equity,
        initial_capital=result["initial_capital"],
    )

    PerformanceAnalyser.print_summary(report)

    print("\nMonthly Returns Table (last 3 years):")
    print(report.monthly_returns.tail(3).to_string())
PHASE6_HEREDOC_END

echo "  → backtesting/optimizer.py"
cat > "backtesting/optimizer.py" << 'PHASE6_HEREDOC_END'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import itertools
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ─────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        return super().default(obj)


# ─────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────
@dataclass
class WFOWindow:
    fold: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    best_params: Dict[str, Any]
    is_score: float
    oos_score: float
    efficiency: float          # oos_score / is_score
    is_trades: int = 0
    oos_trades: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fold": self.fold,
            "is_start": str(self.is_start),
            "is_end": str(self.is_end),
            "oos_start": str(self.oos_start),
            "oos_end": str(self.oos_end),
            "best_params": self.best_params,
            "is_score": round(self.is_score, 4),
            "oos_score": round(self.oos_score, 4),
            "efficiency": round(self.efficiency, 4),
            "is_trades": self.is_trades,
            "oos_trades": self.oos_trades,
        }


@dataclass
class WFOResult:
    windows: List[WFOWindow] = field(default_factory=list)
    combined_oos_equity: Optional[pd.Series] = None
    avg_efficiency: float = 0.0
    best_params_stability: Dict[str, Any] = field(default_factory=dict)
    degradation_ratio: float = 0.0   # avg oos / avg is

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_folds": len(self.windows),
            "avg_efficiency": round(self.avg_efficiency, 4),
            "degradation_ratio": round(self.degradation_ratio, 4),
            "best_params_stability": self.best_params_stability,
            "windows": [w.to_dict() for w in self.windows],
            "combined_oos_equity": (
                {str(k): v for k, v in self.combined_oos_equity.items()}
                if self.combined_oos_equity is not None else {}
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


@dataclass
class MonteCarloResult:
    n_simulations: int = 1000
    original_sharpe: float = 0.0
    original_max_dd: float = 0.0
    original_total_return: float = 0.0
    sharpe_percentile: float = 0.0      # original rank in simulations
    sharpe_distribution: Optional[np.ndarray] = None
    max_dd_distribution: Optional[np.ndarray] = None
    total_return_distribution: Optional[np.ndarray] = None
    p_value: float = 0.0                # prob that result is due to chance
    confidence_intervals: Dict[str, Dict[str, float]] = field(default_factory=dict)
    is_robust: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_simulations": self.n_simulations,
            "original_sharpe": round(self.original_sharpe, 4),
            "original_max_dd": round(self.original_max_dd, 4),
            "original_total_return": round(self.original_total_return, 4),
            "sharpe_percentile": round(self.sharpe_percentile, 4),
            "p_value": round(self.p_value, 4),
            "is_robust": self.is_robust,
            "confidence_intervals": {
                k: {ck: round(cv, 4) for ck, cv in v.items()}
                for k, v in self.confidence_intervals.items()
            },
            "sharpe_distribution": (
                self.sharpe_distribution.tolist()
                if self.sharpe_distribution is not None else []
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


@dataclass
class SensitivityResult:
    param_name: str
    param_values: List[Any]
    scores: List[float]
    best_value: Any
    best_score: float
    stability_score: float      # 1 - (std / mean of scores), higher = more stable
    gradient: List[float]       # derivative of score w.r.t. param

    def to_dict(self) -> Dict[str, Any]:
        return {
            "param_name": self.param_name,
            "param_values": self.param_values,
            "scores": [round(s, 4) for s in self.scores],
            "best_value": self.best_value,
            "best_score": round(self.best_score, 4),
            "stability_score": round(self.stability_score, 4),
            "gradient": [round(g, 6) for g in self.gradient],
        }


@dataclass
class CPCVResult:
    n_paths: int = 0
    n_combinations: int = 0
    backtest_overfitting_probability: float = 0.0   # PBO
    deflated_sharpe_ratio: float = 0.0              # DSR
    oos_sharpe_distribution: Optional[np.ndarray] = None
    is_sharpe_distribution: Optional[np.ndarray] = None
    median_oos_sharpe: float = 0.0
    pbo_interpretation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_paths": self.n_paths,
            "n_combinations": self.n_combinations,
            "backtest_overfitting_probability": round(self.backtest_overfitting_probability, 4),
            "deflated_sharpe_ratio": round(self.deflated_sharpe_ratio, 4),
            "median_oos_sharpe": round(self.median_oos_sharpe, 4),
            "pbo_interpretation": self.pbo_interpretation,
            "oos_sharpe_distribution": (
                self.oos_sharpe_distribution.tolist()
                if self.oos_sharpe_distribution is not None else []
            ),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Scoring functions
# ─────────────────────────────────────────
def _sharpe_score(equity: pd.Series, rfr: float = 0.0) -> float:
    if equity is None or len(equity) < 10:
        return -999.0
    rets = equity.pct_change().dropna()
    std = rets.std()
    if std < 1e-10:
        return 0.0
    return float(rets.mean() / std * np.sqrt(252))


def _calmar_score(equity: pd.Series) -> float:
    if equity is None or len(equity) < 10:
        return -999.0
    rets = equity.pct_change().dropna()
    ann_ret = float((1 + rets).prod() ** (252 / len(rets)) - 1)
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    mdd = abs(dd.min())
    return float(ann_ret / mdd) if mdd > 1e-9 else 0.0


def _total_return_score(equity: pd.Series) -> float:
    if equity is None or len(equity) < 2:
        return -999.0
    return float(equity.iloc[-1] / equity.iloc[0] - 1)


SCORING_FUNCTIONS: Dict[str, Callable[[pd.Series], float]] = {
    "sharpe": _sharpe_score,
    "calmar": _calmar_score,
    "total_return": _total_return_score,
}


# ─────────────────────────────────────────
# Internal worker helpers (must be top-level for pickle)
# ─────────────────────────────────────────
def _run_single(
    engine_cls: type,
    engine_kwargs: Dict[str, Any],
    strategy_cls: type,
    strategy_kwargs: Dict[str, Any],
    data: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
) -> Optional[pd.Series]:
    """Run one backtest; return equity curve or None on failure."""
    try:
        engine = engine_cls(**engine_kwargs)
        engine._data = data
        symbols = data.index.get_level_values("symbol").unique().tolist()
        from backtesting.engine import UniverseManager
        engine._universe = UniverseManager(symbols)
        strategy = strategy_cls(**strategy_kwargs)
        result = engine.run(strategy, start_date, end_date)
        return result.get("equity_curve")
    except Exception as exc:
        logger.debug("Worker failed: %s", exc)
        return None


def _mc_single(shuffled_returns: np.ndarray) -> Tuple[float, float, float]:
    """Compute (sharpe, max_dd, total_return) for one shuffled return path."""
    eq = pd.Series(np.cumprod(1 + shuffled_returns))
    rets = pd.Series(shuffled_returns)
    std = rets.std()
    sharpe = float(rets.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max
    max_dd = float(dd.min())
    total_ret = float(eq.iloc[-1] - 1)
    return sharpe, max_dd, total_ret


# ─────────────────────────────────────────
# StrategyOptimizer
# ─────────────────────────────────────────
class StrategyOptimizer:
    """
    Institutional-grade strategy optimization framework.

    Supports
    --------
    1. Walk-Forward Optimization (anchored & rolling)
    2. Monte Carlo robustness testing (return shuffle)
    3. Parameter sensitivity analysis
    4. Combinatorial Purged Cross-Validation (CPCV)
    """

    def __init__(
        self,
        engine_cls: type,
        strategy_cls: type,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        scoring: str = "sharpe",
        max_workers: int = 4,
        random_seed: int = 42,
    ) -> None:
        self.engine_cls = engine_cls
        self.strategy_cls = strategy_cls
        self.engine_kwargs = engine_kwargs or {}
        self.scoring_fn: Callable[[pd.Series], float] = SCORING_FUNCTIONS.get(
            scoring, _sharpe_score
        )
        self.scoring_name = scoring
        self.max_workers = max_workers
        self.rng = np.random.default_rng(random_seed)

    # ─── data normalisation ──────────────────────────────────────────────────
    @staticmethod
    def _normalize_data(data: pd.DataFrame) -> pd.DataFrame:
        """Ensure MultiIndex (timestamp, symbol) regardless of input format."""
        if isinstance(data.index, pd.MultiIndex):
            names = list(data.index.names)
            if names != ["timestamp", "symbol"]:
                data = data.copy()
                data.index.names = ["timestamp", "symbol"]
            return data.sort_index()
        for ts_col in ("timestamp", "date", "Timestamp", "Date"):
            if ts_col in data.columns:
                data = data.rename(columns={ts_col: "timestamp"})
                break
        if "timestamp" not in data.columns:
            raise ValueError("DataFrame must have a 'timestamp' column.")
        if "symbol" not in data.columns:
            raise ValueError("DataFrame must have a 'symbol' column.")
        return data.set_index(["timestamp", "symbol"]).sort_index()

    # ─── parameter grid ──────────────────────────────────────────────────────
    @staticmethod
    def _expand_grid(param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        keys = list(param_grid.keys())
        combos = list(itertools.product(*[param_grid[k] for k in keys]))
        return [{keys[i]: c[i] for i in range(len(keys))} for c in combos]

    # ─── single IS run ───────────────────────────────────────────────────────
    def _score_params(
        self,
        data: pd.DataFrame,
        params: Dict[str, Any],
        start_date: Optional[str],
        end_date: Optional[str],
    ) -> float:
        eq = _run_single(
            self.engine_cls, self.engine_kwargs,
            self.strategy_cls, params,
            data, start_date, end_date,
        )
        if eq is None or len(eq) < 10:
            return -999.0
        return self.scoring_fn(eq)

    # =========================================================================
    # 1. Walk-Forward Optimization
    # =========================================================================
    def walk_forward_optimize(
        self,
        data: pd.DataFrame,
        param_grid: Dict[str, List[Any]],
        n_splits: int = 5,
        oos_ratio: float = 0.2,
        anchored: bool = False,
        min_is_bars: int = 252,
    ) -> WFOResult:
        """
        Walk-Forward Optimization.

        Parameters
        ----------
        data        : full OHLCV DataFrame (MultiIndex timestamp/symbol)
        param_grid  : e.g. {"fast_period": [5,10,20], "slow_period": [20,40,60]}
        n_splits    : number of IS/OOS folds
        oos_ratio   : fraction of each window used as OOS
        anchored    : if True, IS start is always fixed (anchored WFO)
        min_is_bars : minimum bars in IS window
        """
        data = self._normalize_data(data)
        timestamps = data.index.get_level_values("timestamp").unique().sort_values()
        total = len(timestamps)
        window_size = total // (n_splits + int(n_splits * oos_ratio))
        oos_size = max(1, int(window_size * oos_ratio))
        is_size = window_size - oos_size

        if is_size < min_is_bars:
            logger.warning(
                "IS window (%d bars) < min_is_bars (%d). Consider reducing n_splits.",
                is_size, min_is_bars,
            )

        param_combos = self._expand_grid(param_grid)
        logger.info(
            "WFO: %d folds × %d param combos = %d fits",
            n_splits, len(param_combos), n_splits * len(param_combos),
        )

        windows: List[WFOWindow] = []
        combined_oos_pieces: List[pd.Series] = []

        for fold in range(n_splits):
            oos_end_idx = min(total - 1, is_size + (fold + 1) * oos_size)
            oos_start_idx = oos_end_idx - oos_size
            is_end_idx = oos_start_idx
            is_start_idx = 0 if anchored else max(0, is_end_idx - is_size)

            if is_end_idx <= is_start_idx or oos_end_idx <= oos_start_idx:
                continue

            is_start = timestamps[is_start_idx]
            is_end = timestamps[is_end_idx - 1]
            oos_start = timestamps[oos_start_idx]
            oos_end = timestamps[min(oos_end_idx, total - 1)]

            logger.info(
                "Fold %d/%d — IS: %s→%s | OOS: %s→%s",
                fold + 1, n_splits, is_start.date(), is_end.date(),
                oos_start.date(), oos_end.date(),
            )

            # IS optimization: find best params
            best_params, best_is_score = self._optimize_is(
                data, param_combos, str(is_start.date()), str(is_end.date())
            )

            # OOS evaluation with best params
            oos_eq = _run_single(
                self.engine_cls, self.engine_kwargs,
                self.strategy_cls, best_params,
                data, str(oos_start.date()), str(oos_end.date()),
            )
            oos_score = self.scoring_fn(oos_eq) if oos_eq is not None else -999.0
            efficiency = (oos_score / best_is_score) if abs(best_is_score) > 1e-9 else 0.0

            oos_trades = 0
            if oos_eq is not None:
                combined_oos_pieces.append(oos_eq)

            windows.append(
                WFOWindow(
                    fold=fold + 1,
                    is_start=is_start,
                    is_end=is_end,
                    oos_start=oos_start,
                    oos_end=oos_end,
                    best_params=best_params,
                    is_score=best_is_score,
                    oos_score=oos_score,
                    efficiency=efficiency,
                    oos_trades=oos_trades,
                )
            )

        # Stitch OOS equity curves
        combined_oos = _stitch_equity_curves(combined_oos_pieces)

        # Stability of best params across folds
        stability = _params_stability(windows)

        avg_eff = float(np.mean([w.efficiency for w in windows])) if windows else 0.0
        avg_is = float(np.mean([w.is_score for w in windows])) if windows else 0.0
        avg_oos = float(np.mean([w.oos_score for w in windows])) if windows else 0.0
        degradation = float(avg_oos / avg_is) if abs(avg_is) > 1e-9 else 0.0

        result = WFOResult(
            windows=windows,
            combined_oos_equity=combined_oos,
            avg_efficiency=avg_eff,
            best_params_stability=stability,
            degradation_ratio=degradation,
        )
        logger.info(
            "WFO complete. Avg efficiency=%.3f | Degradation=%.3f",
            avg_eff, degradation,
        )
        return result

    def _optimize_is(
        self,
        data: pd.DataFrame,
        param_combos: List[Dict[str, Any]],
        start: str,
        end: str,
    ) -> Tuple[Dict[str, Any], float]:
        """Parallel IS optimization over param grid."""
        best_params: Dict[str, Any] = param_combos[0]
        best_score = -float("inf")

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    _run_single,
                    self.engine_cls, self.engine_kwargs,
                    self.strategy_cls, params,
                    data, start, end,
                ): params
                for params in param_combos
            }
            for future in as_completed(futures):
                params = futures[future]
                try:
                    eq = future.result()
                    score = self.scoring_fn(eq) if eq is not None else -999.0
                    if score > best_score:
                        best_score = score
                        best_params = params
                except Exception as exc:
                    logger.debug("IS fit failed: %s", exc)

        return best_params, best_score

    # =========================================================================
    # 2. Monte Carlo Robustness
    # =========================================================================
    def monte_carlo(
        self,
        equity: pd.Series,
        n_simulations: int = 1000,
        robustness_threshold: float = 0.05,
    ) -> MonteCarloResult:
        """
        Monte Carlo robustness via return shuffling.

        Null hypothesis: strategy performance is due to random luck.
        p-value = fraction of simulations with Sharpe >= original.
        """
        returns = equity.pct_change().dropna().values
        n = len(returns)

        orig_sharpe = _sharpe_score(equity)
        orig_max_dd = float(
            ((1 + pd.Series(returns)).cumprod() -
             (1 + pd.Series(returns)).cumprod().cummax()).min()
        )
        orig_total_ret = float(np.prod(1 + returns) - 1)

        sharpes = np.empty(n_simulations)
        max_dds = np.empty(n_simulations)
        total_rets = np.empty(n_simulations)

        for i in range(n_simulations):
            shuffled = self.rng.permutation(returns)
            s, d, r = _mc_single(shuffled)
            sharpes[i] = s
            max_dds[i] = d
            total_rets[i] = r

        p_value = float(np.mean(sharpes >= orig_sharpe))
        sharpe_pct = float(np.mean(sharpes <= orig_sharpe))

        ci = {
            "sharpe": {
                "p5": float(np.percentile(sharpes, 5)),
                "p25": float(np.percentile(sharpes, 25)),
                "median": float(np.median(sharpes)),
                "p75": float(np.percentile(sharpes, 75)),
                "p95": float(np.percentile(sharpes, 95)),
            },
            "max_drawdown": {
                "p5": float(np.percentile(max_dds, 5)),
                "p25": float(np.percentile(max_dds, 25)),
                "median": float(np.median(max_dds)),
                "p75": float(np.percentile(max_dds, 75)),
                "p95": float(np.percentile(max_dds, 95)),
            },
            "total_return": {
                "p5": float(np.percentile(total_rets, 5)),
                "p25": float(np.percentile(total_rets, 25)),
                "median": float(np.median(total_rets)),
                "p75": float(np.percentile(total_rets, 75)),
                "p95": float(np.percentile(total_rets, 95)),
            },
        }

        result = MonteCarloResult(
            n_simulations=n_simulations,
            original_sharpe=orig_sharpe,
            original_max_dd=orig_max_dd,
            original_total_return=orig_total_ret,
            sharpe_percentile=sharpe_pct,
            sharpe_distribution=sharpes,
            max_dd_distribution=max_dds,
            total_return_distribution=total_rets,
            p_value=p_value,
            confidence_intervals=ci,
            is_robust=p_value < robustness_threshold,
        )
        logger.info(
            "Monte Carlo: original Sharpe=%.3f | p-value=%.4f | robust=%s",
            orig_sharpe, p_value, result.is_robust,
        )
        return result

    # =========================================================================
    # 3. Parameter Sensitivity Analysis
    # =========================================================================
    def sensitivity_analysis(
        self,
        data: pd.DataFrame,
        param_grid: Dict[str, List[Any]],
        fixed_params: Optional[Dict[str, Any]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[SensitivityResult]:
        """
        One-at-a-time (OAT) sensitivity analysis.
        For each parameter, vary it while holding others fixed at base values.
        """
        data = self._normalize_data(data)
        fixed = fixed_params or {}
        results: List[SensitivityResult] = []

        for param_name, values in param_grid.items():
            scores: List[float] = []
            for val in values:
                trial_params = {**fixed, param_name: val}
                score = self._score_params(data, trial_params, start_date, end_date)
                scores.append(score)

            valid = [(v, s) for v, s in zip(values, scores) if s > -999]
            if not valid:
                continue

            best_val, best_sc = max(valid, key=lambda x: x[1])
            sc_arr = np.array([s for _, s in valid])
            mean_sc = sc_arr.mean()
            std_sc = sc_arr.std()
            stability = float(1 - std_sc / abs(mean_sc)) if abs(mean_sc) > 1e-9 else 0.0
            stability = max(0.0, min(1.0, stability))

            # Gradient (finite difference)
            grad: List[float] = [0.0] * len(scores)
            for i in range(1, len(scores) - 1):
                if scores[i - 1] > -999 and scores[i + 1] > -999:
                    try:
                        dx = float(values[i + 1]) - float(values[i - 1])
                        grad[i] = (scores[i + 1] - scores[i - 1]) / dx if dx != 0 else 0.0
                    except (TypeError, ValueError):
                        grad[i] = 0.0

            results.append(
                SensitivityResult(
                    param_name=param_name,
                    param_values=list(values),
                    scores=scores,
                    best_value=best_val,
                    best_score=best_sc,
                    stability_score=stability,
                    gradient=grad,
                )
            )
            logger.info(
                "Sensitivity [%s]: best=%.4f @ %s | stability=%.3f",
                param_name, best_sc, best_val, stability,
            )

        return results

    # =========================================================================
    # 4. Combinatorial Purged Cross-Validation (CPCV)
    # =========================================================================
    def cpcv(
        self,
        data: pd.DataFrame,
        param_grid: Dict[str, List[Any]],
        n_splits: int = 6,
        n_test_splits: int = 2,
        purge_bars: int = 5,
        embargo_bars: int = 2,
        max_combinations: int = 50,
    ) -> CPCVResult:
        """
        Combinatorial Purged Cross-Validation (López de Prado 2018).

        For each C(n_splits, n_test_splits) combination of test folds:
        - Train on remaining folds (with purge + embargo gaps)
        - Evaluate on test folds
        - Compute PBO and Deflated Sharpe Ratio
        """
        data = self._normalize_data(data)
        timestamps = data.index.get_level_values("timestamp").unique().sort_values()
        total = len(timestamps)
        fold_size = total // n_splits

        # Create fold index ranges
        folds: List[Tuple[int, int]] = []
        for i in range(n_splits):
            start = i * fold_size
            end = start + fold_size if i < n_splits - 1 else total
            folds.append((start, end))

        # All combinations of test folds
        all_combos = list(itertools.combinations(range(n_splits), n_test_splits))
        if len(all_combos) > max_combinations:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(all_combos), max_combinations, replace=False)
            all_combos = [all_combos[i] for i in sorted(idx)]

        param_combos = self._expand_grid(param_grid)
        is_sharpes: List[float] = []
        oos_sharpes: List[float] = []

        n_total = len(all_combos)
        logger.info("CPCV: %d combinations × %d params", n_total, len(param_combos))

        for combo_idx, test_fold_ids in enumerate(all_combos):
            test_fold_set = set(test_fold_ids)
            train_fold_ids = [i for i in range(n_splits) if i not in test_fold_set]

            # Build train date range with purge/embargo
            train_ranges: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
            for fi in train_fold_ids:
                s, e = folds[fi]
                # Apply purge: skip bars adjacent to test folds
                purge_start = max(0, s - purge_bars)
                embargo_end = min(total - 1, e + embargo_bars)
                t_start = timestamps[purge_start]
                t_end = timestamps[min(embargo_end, total - 1)]
                train_ranges.append((t_start, t_end))

            # Build test date range
            test_start_idx = folds[min(test_fold_ids)][0]
            test_end_idx = folds[max(test_fold_ids)][1] - 1
            test_start = timestamps[test_start_idx]
            test_end = timestamps[min(test_end_idx, total - 1)]

            # IS: optimize on training folds (use first train range as proxy)
            if train_ranges:
                tr_start, tr_end = train_ranges[0]
                best_params, is_score = self._optimize_is(
                    data, param_combos,
                    str(tr_start.date()), str(tr_end.date()),
                )
            else:
                best_params = param_combos[0]
                is_score = -999.0

            # OOS: evaluate on test folds
            oos_eq = _run_single(
                self.engine_cls, self.engine_kwargs,
                self.strategy_cls, best_params,
                data, str(test_start.date()), str(test_end.date()),
            )
            oos_score = _sharpe_score(oos_eq) if oos_eq is not None else -999.0

            if is_score > -999 and oos_score > -999:
                is_sharpes.append(is_score)
                oos_sharpes.append(oos_score)

            logger.debug(
                "CPCV combo %d/%d — IS=%.3f OOS=%.3f",
                combo_idx + 1, n_total, is_score, oos_score,
            )

        if not oos_sharpes:
            return CPCVResult(n_paths=0, n_combinations=n_total)

        oos_arr = np.array(oos_sharpes)
        is_arr = np.array(is_sharpes)

        # PBO: probability that OOS median < IS median
        pbo = float(np.mean(oos_arr < np.median(is_arr)))

        # Deflated Sharpe Ratio (simplified Bailey et al. 2014)
        median_oos = float(np.median(oos_arr))
        std_oos = float(oos_arr.std())
        n_trials = len(param_combos)
        # Expected maximum Sharpe under multiple testing
        expected_max = (
            (1 - np.euler_gamma) * norm_ppf(1 - 1 / n_trials)
            + np.euler_gamma * norm_ppf(1 - 1 / (n_trials * np.e))
        ) if n_trials > 1 else 0.0
        dsr = (median_oos - expected_max) / std_oos if std_oos > 1e-9 else median_oos

        pbo_interp = (
            "Low overfit risk (PBO < 0.25)" if pbo < 0.25 else
            "Moderate overfit risk (PBO 0.25–0.50)" if pbo < 0.50 else
            "High overfit risk (PBO > 0.50)"
        )

        result = CPCVResult(
            n_paths=len(oos_sharpes),
            n_combinations=n_total,
            backtest_overfitting_probability=pbo,
            deflated_sharpe_ratio=float(dsr),
            oos_sharpe_distribution=oos_arr,
            is_sharpe_distribution=is_arr,
            median_oos_sharpe=median_oos,
            pbo_interpretation=pbo_interp,
        )
        logger.info(
            "CPCV complete. PBO=%.3f | DSR=%.3f | Median OOS Sharpe=%.3f",
            pbo, dsr, median_oos,
        )
        return result


# ─────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────
def _stitch_equity_curves(pieces: List[pd.Series]) -> Optional[pd.Series]:
    """Chain OOS equity curves so they start where the previous ended."""
    if not pieces:
        return None
    normalized: List[pd.Series] = []
    base = 1.0
    for piece in pieces:
        if len(piece) == 0:
            continue
        p = piece / piece.iloc[0] * base
        base = float(p.iloc[-1])
        normalized.append(p)
    if not normalized:
        return None
    combined = pd.concat(normalized)
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def _params_stability(windows: List[WFOWindow]) -> Dict[str, Any]:
    """Analyse how stable the best params are across WFO folds."""
    if not windows:
        return {}
    all_keys = set()
    for w in windows:
        all_keys.update(w.best_params.keys())

    stability: Dict[str, Any] = {}
    for key in all_keys:
        vals = [w.best_params.get(key) for w in windows if key in w.best_params]
        try:
            numeric = [float(v) for v in vals]
            stability[key] = {
                "values": vals,
                "mode": _mode(vals),
                "mean": round(float(np.mean(numeric)), 4),
                "std": round(float(np.std(numeric)), 4),
                "cv": round(float(np.std(numeric) / abs(np.mean(numeric))), 4)
                if abs(np.mean(numeric)) > 1e-9 else 0.0,
            }
        except (TypeError, ValueError):
            stability[key] = {"values": vals, "mode": _mode(vals)}
    return stability


def _mode(vals: list) -> Any:
    if not vals:
        return None
    counts: Dict[Any, int] = defaultdict(int)
    for v in vals:
        counts[v] += 1
    return max(counts, key=lambda k: counts[k])


def norm_ppf(p: float) -> float:
    """Approximation of normal percent-point function (no scipy needed)."""
    if p <= 0:
        return -float("inf")
    if p >= 1:
        return float("inf")
    # Rational approximation (Abramowitz & Stegun)
    c = [2.515517, 0.802853, 0.010328]
    d = [1.432788, 0.189269, 0.001308]
    if p < 0.5:
        t = np.sqrt(-2 * np.log(p))
        sign = -1
    else:
        t = np.sqrt(-2 * np.log(1 - p))
        sign = 1
    num = c[0] + c[1] * t + c[2] * t ** 2
    den = 1 + d[0] * t + d[1] * t ** 2 + d[2] * t ** 3
    return sign * (t - num / den)


# ─────────────────────────────────────────
# Summary printer
# ─────────────────────────────────────────
def print_optimization_summary(
    wfo: Optional[WFOResult] = None,
    mc: Optional[MonteCarloResult] = None,
    cpcv: Optional[CPCVResult] = None,
    sensitivity: Optional[List[SensitivityResult]] = None,
) -> None:
    sep = "=" * 62

    if wfo:
        print(sep)
        print("  WALK-FORWARD OPTIMIZATION")
        print(sep)
        print(f"  Folds           : {len(wfo.windows)}")
        print(f"  Avg Efficiency  : {wfo.avg_efficiency:.4f}")
        print(f"  Degradation     : {wfo.degradation_ratio:.4f}")
        print()
        print(f"  {'Fold':>4}  {'IS Score':>9}  {'OOS Score':>9}  {'Efficiency':>10}  Best Params")
        print("  " + "-" * 58)
        for w in wfo.windows:
            print(
                f"  {w.fold:>4}  {w.is_score:>9.4f}  {w.oos_score:>9.4f}"
                f"  {w.efficiency:>10.4f}  {w.best_params}"
            )
        print()
        print("  Parameter Stability:")
        for p, info in wfo.best_params_stability.items():
            mode = info.get("mode")
            cv = info.get("cv", "n/a")
            print(f"    {p}: mode={mode}  cv={cv}")

    if mc:
        print(sep)
        print("  MONTE CARLO ROBUSTNESS")
        print(sep)
        print(f"  Simulations     : {mc.n_simulations}")
        print(f"  Original Sharpe : {mc.original_sharpe:.4f}")
        print(f"  Sharpe Pct      : {mc.sharpe_percentile:.2%}")
        print(f"  p-value         : {mc.p_value:.4f}")
        print(f"  Robust          : {mc.is_robust}")
        ci = mc.confidence_intervals.get("sharpe", {})
        print(f"  Sharpe CI       : [{ci.get('p5', 0):.3f}, {ci.get('p95', 0):.3f}]")

    if cpcv:
        print(sep)
        print("  CPCV")
        print(sep)
        print(f"  Paths           : {cpcv.n_paths}")
        print(f"  Combinations    : {cpcv.n_combinations}")
        print(f"  PBO             : {cpcv.backtest_overfitting_probability:.4f}")
        print(f"  DSR             : {cpcv.deflated_sharpe_ratio:.4f}")
        print(f"  Median OOS Sharpe: {cpcv.median_oos_sharpe:.4f}")
        print(f"  Interpretation  : {cpcv.pbo_interpretation}")

    if sensitivity:
        print(sep)
        print("  PARAMETER SENSITIVITY")
        print(sep)
        print(f"  {'Parameter':20}  {'Best Val':>10}  {'Best Score':>10}  {'Stability':>10}")
        print("  " + "-" * 58)
        for s in sensitivity:
            print(
                f"  {s.param_name:20}  {str(s.best_value):>10}"
                f"  {s.best_score:>10.4f}  {s.stability_score:>10.4f}"
            )
    print(sep)


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from backtesting.engine import (
        BacktestEngine, SlippageModel, SimpleMovingAverageCrossStrategy,
    )

    # Synthetic data
    rng = np.random.default_rng(7)
    dates = pd.date_range("2017-01-01", "2023-12-31", freq="B")
    rows = []
    for sym in ["AAPL", "MSFT"]:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0004, 0.015)
            price = max(price * (1 + ret), 1)
            rows.append({
                "timestamp": d, "symbol": sym,
                "open": price, "high": price * 1.005, "low": price * 0.995,
                "close": price, "volume": float(rng.integers(500_000, 5_000_000)),
            })
    df = pd.DataFrame(rows)

    engine_kwargs = {
        "initial_capital": 500_000,
        "slippage_model": SlippageModel.SQRT_IMPACT,
        "commission_params": {"commission_rate": 0.0005},
    }
    param_grid = {
        "fast_period": [5, 10, 15],
        "slow_period": [20, 30, 40],
    }

    optimizer = StrategyOptimizer(
        engine_cls=BacktestEngine,
        strategy_cls=SimpleMovingAverageCrossStrategy,
        engine_kwargs=engine_kwargs,
        scoring="sharpe",
        max_workers=2,
    )

    # ── WFO
    print("\nRunning Walk-Forward Optimization (3 folds)...")
    wfo_result = optimizer.walk_forward_optimize(df, param_grid, n_splits=3, oos_ratio=0.25)

    # ── Monte Carlo (on combined OOS equity)
    mc_result = None
    if wfo_result.combined_oos_equity is not None and len(wfo_result.combined_oos_equity) > 20:
        print("\nRunning Monte Carlo (200 simulations)...")
        mc_result = optimizer.monte_carlo(wfo_result.combined_oos_equity, n_simulations=200)

    # ── Sensitivity
    print("\nRunning Sensitivity Analysis...")
    sens_result = optimizer.sensitivity_analysis(
        df, param_grid,
        start_date="2021-01-01", end_date="2023-12-31",
    )

    print_optimization_summary(
        wfo=wfo_result,
        mc=mc_result,
        sensitivity=sens_result,
    )

    # JSON round-trip
    j = wfo_result.to_json()
    assert json.loads(j)["num_folds"] == len(wfo_result.windows)
    print("\nJSON serialisation: OK")
PHASE6_HEREDOC_END

echo "  → backtesting/report.py"
cat > "backtesting/report.py" << 'PHASE6_HEREDOC_END'
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# NumpyEncoder
# ─────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        if isinstance(obj, pd.Series):
            return obj.tolist()
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        return super().default(obj)


# ─────────────────────────────────────────
# Report data container
# ─────────────────────────────────────────
@dataclass
class BacktestReportData:
    strategy_name: str = "Strategy"
    generated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    # core results
    engine_result: Dict[str, Any] = field(default_factory=dict)
    performance_report: Optional[Any] = None          # PerformanceReport
    wfo_result: Optional[Any] = None                  # WFOResult
    mc_result: Optional[Any] = None                   # MonteCarloResult
    cpcv_result: Optional[Any] = None                 # CPCVResult
    sensitivity_results: Optional[List[Any]] = None   # List[SensitivityResult]
    benchmark_equity: Optional[pd.Series] = None
    benchmark_name: str = "Benchmark"
    strategy_equities: Optional[Dict[str, pd.Series]] = None  # multi-strategy


# ─────────────────────────────────────────
# Text / JSON report
# ─────────────────────────────────────────
class TextReporter:
    """Plain-text + JSON summary output."""

    @staticmethod
    def summary(data: BacktestReportData) -> str:
        lines: List[str] = []
        pr = data.performance_report
        sep = "=" * 70

        lines += [
            sep,
            f"  BACKTEST REPORT  —  {data.strategy_name}",
            f"  Generated : {data.generated_at}",
            sep,
        ]

        if pr is not None:
            r, d, t = pr.returns, pr.drawdown, pr.trades
            lines += [
                "  ── PERFORMANCE SUMMARY ──────────────────────────────────────────",
                f"  Period            : {pr.start_date}  →  {pr.end_date}",
                f"  Bars              : {pr.num_bars}",
                f"  Initial Capital   : ${pr.initial_capital:>14,.0f}",
                f"  Final Value       : ${pr.final_value:>14,.0f}",
                f"  Total Return      : {r.total_return:>10.2f}%",
                f"  Ann. Return       : {r.annualized_return:>10.2f}%",
                f"  Ann. Volatility   : {r.annualized_volatility:>10.2f}%",
                f"  Sharpe Ratio      : {r.sharpe_ratio:>10.4f}",
                f"  Sortino Ratio     : {r.sortino_ratio:>10.4f}",
                f"  Calmar Ratio      : {r.calmar_ratio:>10.4f}",
                f"  Omega Ratio       : {r.omega_ratio:>10.4f}",
                "  ── DRAWDOWN ─────────────────────────────────────────────────────",
                f"  Max Drawdown      : {d.max_drawdown * 100:>10.2f}%",
                f"  Ulcer Index       : {d.ulcer_index:>10.4f}",
                f"  Max DD Duration   : {d.max_drawdown_duration_days:>10} days",
                f"  Recovery Duration : {d.recovery_duration_days:>10} days",
                "  ── TRADES ───────────────────────────────────────────────────────",
                f"  Num Trades        : {t.num_trades:>10}",
                f"  Win Rate          : {t.win_rate * 100:>10.2f}%",
                f"  Profit Factor     : {t.profit_factor:>10.4f}",
                f"  Expectancy        : ${t.expectancy:>13,.2f}",
                f"  Total Commission  : ${t.total_commission:>13,.2f}",
                f"  Total Slippage    : ${t.total_slippage:>13,.2f}",
            ]
            if pr.benchmark:
                b = pr.benchmark
                lines += [
                    "  ── BENCHMARK ────────────────────────────────────────────────────",
                    f"  Alpha             : {b.alpha * 100:>10.3f}%",
                    f"  Beta              : {b.beta:>10.4f}",
                    f"  Information Ratio : {b.information_ratio:>10.4f}",
                    f"  Tracking Error    : {b.tracking_error * 100:>10.3f}%",
                    f"  Up Capture        : {b.up_capture * 100:>10.2f}%",
                    f"  Down Capture      : {b.down_capture * 100:>10.2f}%",
                ]
            if pr.annual_returns is not None and len(pr.annual_returns) > 0:
                lines += ["  ── ANNUAL RETURNS ───────────────────────────────────────────────"]
                for yr, ret in pr.annual_returns.items():
                    lines.append(f"    {str(yr)[:4]}  :  {ret:>8.2f}%")

        if data.wfo_result is not None:
            wfo = data.wfo_result
            lines += [
                "  ── WALK-FORWARD OPTIMIZATION ────────────────────────────────────",
                f"  Folds             : {len(wfo.windows)}",
                f"  Avg Efficiency    : {wfo.avg_efficiency:.4f}",
                f"  Degradation Ratio : {wfo.degradation_ratio:.4f}",
            ]
            for w in wfo.windows:
                lines.append(
                    f"    Fold {w.fold}: IS={w.is_score:.3f}  OOS={w.oos_score:.3f}"
                    f"  eff={w.efficiency:.3f}  params={w.best_params}"
                )

        if data.mc_result is not None:
            mc = data.mc_result
            lines += [
                "  ── MONTE CARLO ──────────────────────────────────────────────────",
                f"  Simulations       : {mc.n_simulations}",
                f"  Original Sharpe   : {mc.original_sharpe:.4f}",
                f"  p-value           : {mc.p_value:.4f}",
                f"  Robust            : {mc.is_robust}",
            ]

        if data.cpcv_result is not None:
            cpcv = data.cpcv_result
            lines += [
                "  ── CPCV ─────────────────────────────────────────────────────────",
                f"  PBO               : {cpcv.backtest_overfitting_probability:.4f}",
                f"  Deflated Sharpe   : {cpcv.deflated_sharpe_ratio:.4f}",
                f"  Median OOS Sharpe : {cpcv.median_oos_sharpe:.4f}",
                f"  Interpretation    : {cpcv.pbo_interpretation}",
            ]

        lines.append(sep)
        return "\n".join(lines)

    @staticmethod
    def to_json(data: BacktestReportData) -> str:
        payload: Dict[str, Any] = {"strategy_name": data.strategy_name, "generated_at": data.generated_at}
        if data.performance_report is not None:
            payload["performance"] = data.performance_report.to_dict()
        if data.wfo_result is not None:
            payload["wfo"] = data.wfo_result.to_dict()
        if data.mc_result is not None:
            payload["monte_carlo"] = data.mc_result.to_dict()
        if data.cpcv_result is not None:
            payload["cpcv"] = data.cpcv_result.to_dict()
        if data.sensitivity_results:
            payload["sensitivity"] = [s.to_dict() for s in data.sensitivity_results]
        er = data.engine_result
        if er:
            payload["engine"] = {
                k: v for k, v in er.items()
                if k not in ("equity_curve", "trades", "orders", "portfolio")
            }
        return json.dumps(payload, cls=NumpyEncoder, indent=2)


# ─────────────────────────────────────────
# Monthly / annual table helpers
# ─────────────────────────────────────────
def _cell_color(val: float) -> str:
    """Return a CSS background colour based on return magnitude."""
    if math.isnan(val):
        return "#f0f0f0"
    if val >= 5:
        return "#1a7a3e"
    if val >= 3:
        return "#2d9e57"
    if val >= 1:
        return "#5bbf7f"
    if val >= 0:
        return "#a8dbb8"
    if val >= -1:
        return "#f9b8b8"
    if val >= -3:
        return "#e87070"
    if val >= -5:
        return "#d43f3f"
    return "#a80000"


def _text_color(val: float) -> str:
    return "#ffffff" if abs(val) >= 3 else "#222222"


def _fmt(val: float) -> str:
    if math.isnan(val):
        return "—"
    return f"{val:+.1f}%"


def _monthly_table_html(monthly_df: pd.DataFrame) -> str:
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Annual"]
    header = "".join(f'<th class="th-month">{m}</th>' for m in months)
    rows_html = ""
    for yr, row in monthly_df.iterrows():
        cells = ""
        for m in months:
            val = row.get(m, float("nan"))
            try:
                v = float(val)
            except (TypeError, ValueError):
                v = float("nan")
            bg = _cell_color(v)
            fg = _text_color(v)
            weight = "bold" if m == "Annual" else "normal"
            cells += (
                f'<td style="background:{bg};color:{fg};font-weight:{weight};">'
                f'{_fmt(v)}</td>'
            )
        rows_html += f"<tr><td class='td-year'>{yr}</td>{cells}</tr>\n"
    return f"""
<table class="monthly-table">
  <thead><tr><th>Year</th>{header}</tr></thead>
  <tbody>{rows_html}</tbody>
</table>"""


# ─────────────────────────────────────────
# Inline SVG charts (no external deps)
# ─────────────────────────────────────────
def _equity_svg(
    equity: pd.Series,
    benchmark: Optional[pd.Series],
    width: int = 900,
    height: int = 280,
) -> str:
    """Render normalised equity curve (and optional benchmark) as inline SVG."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    def norm(s: pd.Series) -> pd.Series:
        return s / s.iloc[0] * 100

    def to_xy(s: pd.Series) -> List[str]:
        n = len(s)
        xs = [pad_l + i / (n - 1) * w for i in range(n)]
        mn, mx = s.min(), s.max()
        rng = mx - mn if mx != mn else 1
        ys = [pad_t + h - (v - mn) / rng * h for v in s]
        return [f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)]

    ns = norm(equity)
    pts = " ".join(to_xy(ns))
    lines = f'<polyline points="{pts}" fill="none" stroke="#2563eb" stroke-width="2"/>'
    bench_line = ""
    if benchmark is not None and len(benchmark) > 1:
        nb = norm(benchmark.reindex(equity.index, method="ffill").dropna())
        if len(nb) > 1:
            bpts = " ".join(to_xy(nb))
            bench_line = f'<polyline points="{bpts}" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="5,3"/>'

    # Y axis ticks
    y_ticks = ""
    mn_v, mx_v = float(ns.min()), float(ns.max())
    for tick in np.linspace(mn_v, mx_v, 5):
        rng = mx_v - mn_v if mx_v != mn_v else 1
        y = pad_t + h - (tick - mn_v) / rng * h
        y_ticks += (
            f'<line x1="{pad_l-5}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#999"/>'
            f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.0f}</text>'
        )

    # X axis ticks (every ~20% of series)
    x_ticks = ""
    idx = equity.index
    step = max(1, len(idx) // 5)
    for i in range(0, len(idx), step):
        x = pad_l + i / (len(idx) - 1) * w
        label = str(idx[i])[:10]
        x_ticks += (
            f'<line x1="{x:.1f}" y1="{pad_t+h}" x2="{x:.1f}" y2="{pad_t+h+5}" stroke="#999"/>'
            f'<text x="{x:.1f}" y="{pad_t+h+18}" text-anchor="middle" font-size="10" fill="#666">{label}</text>'
        )

    legend = (
        '<rect x="70" y="5" width="12" height="3" fill="#2563eb"/>'
        '<text x="86" y="14" font-size="11" fill="#333">Strategy</text>'
    )
    if benchmark is not None:
        legend += (
            '<rect x="160" y="5" width="12" height="3" fill="#f59e0b"/>'
            '<text x="176" y="14" font-size="11" fill="#333">Benchmark</text>'
        )

    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  {y_ticks}{x_ticks}{lines}{bench_line}{legend}
</svg>"""


def _drawdown_svg(equity: pd.Series, width: int = 900, height: int = 180) -> str:
    """Render drawdown series as a filled area SVG."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 10, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    roll_max = equity.cummax()
    dd = ((equity - roll_max) / roll_max * 100).values
    n = len(dd)

    def xi(i: int) -> float:
        return pad_l + i / (n - 1) * w

    mn = min(dd.min(), -0.01)
    pts_top = f"{xi(0):.1f},{pad_t+h}"
    pts_fill = pts_top
    for i, v in enumerate(dd):
        y = pad_t + h - (v - mn) / (-mn) * h
        pts_fill += f" {xi(i):.1f},{y:.1f}"
    pts_fill += f" {xi(n-1):.1f},{pad_t+h}"

    # Y axis
    y_ticks = ""
    for tick in [0, mn * 0.25, mn * 0.5, mn * 0.75, mn]:
        rng = -mn if mn != 0 else 1
        y = pad_t + h - (tick - mn) / rng * h
        y_ticks += (
            f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.1f}%</text>'
            f'<line x1="{pad_l-4}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#bbb"/>'
        )

    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  <polygon points="{pts_fill}" fill="#ef444466"/>
  <polyline points="{' '.join(f'{xi(i):.1f},{pad_t+h-(dd[i]-mn)/(-mn)*h:.1f}' for i in range(n))}"
            fill="none" stroke="#ef4444" stroke-width="1.5"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  {y_ticks}
</svg>"""


def _rolling_sharpe_svg(rs: pd.Series, width: int = 900, height: int = 160) -> str:
    pad_l, pad_r, pad_t, pad_b = 60, 20, 10, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b
    vals = rs.values
    n = len(vals)
    if n < 2:
        return ""
    mn, mx = float(vals.min()), float(vals.max())
    rng = mx - mn if mx != mn else 1

    def xi(i: int) -> float:
        return pad_l + i / (n - 1) * w

    def yi(v: float) -> float:
        return pad_t + h - (v - mn) / rng * h

    pts = " ".join(f"{xi(i):.1f},{yi(v):.1f}" for i, v in enumerate(vals))
    zero_y = yi(0.0)
    zero_line = (
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{pad_l+w}" y2="{zero_y:.1f}"'
        f' stroke="#9ca3af" stroke-dasharray="4,3" stroke-width="1"/>'
        if mn < 0 < mx else ""
    )
    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  {zero_line}
  <polyline points="{pts}" fill="none" stroke="#7c3aed" stroke-width="1.8"/>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  <text x="{pad_l-8}" y="{yi(mx)+4:.1f}" text-anchor="end" font-size="10" fill="#666">{mx:.2f}</text>
  <text x="{pad_l-8}" y="{yi(mn)+4:.1f}" text-anchor="end" font-size="10" fill="#666">{mn:.2f}</text>
  <text x="72" y="22" font-size="11" fill="#555">12M Rolling Sharpe</text>
</svg>"""


def _wfo_bar_svg(windows: list, width: int = 900, height: int = 200) -> str:
    """IS vs OOS score bar chart for WFO folds."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 50
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b
    n = len(windows)
    if n == 0:
        return ""

    all_scores = [w.is_score for w in windows] + [w.oos_score for w in windows]
    mn = min(0, min(all_scores))
    mx = max(all_scores) * 1.1 if max(all_scores) > 0 else 1
    rng = mx - mn if mx != mn else 1

    bar_w = w / n / 3
    bars = ""
    labels = ""
    for i, win in enumerate(windows):
        cx = pad_l + (i + 0.5) / n * w
        # IS bar
        is_h = abs(win.is_score - mn) / rng * h
        is_y = pad_t + h - (max(win.is_score, mn) - mn) / rng * h
        bars += f'<rect x="{cx - bar_w - 2:.1f}" y="{is_y:.1f}" width="{bar_w:.1f}" height="{is_h:.1f}" fill="#3b82f6" rx="2"/>'
        # OOS bar
        oos_h = abs(win.oos_score - mn) / rng * h
        oos_y = pad_t + h - (max(win.oos_score, mn) - mn) / rng * h
        oos_col = "#10b981" if win.oos_score >= 0 else "#ef4444"
        bars += f'<rect x="{cx + 2:.1f}" y="{oos_y:.1f}" width="{bar_w:.1f}" height="{oos_h:.1f}" fill="{oos_col}" rx="2"/>'
        labels += f'<text x="{cx:.1f}" y="{pad_t+h+18}" text-anchor="middle" font-size="10" fill="#555">Fold {win.fold}</text>'

    zero_y = pad_t + h - (0 - mn) / rng * h
    legend = (
        '<rect x="70" y="5" width="12" height="10" fill="#3b82f6" rx="2"/>'
        '<text x="86" y="14" font-size="11" fill="#333">IS</text>'
        '<rect x="110" y="5" width="12" height="10" fill="#10b981" rx="2"/>'
        '<text x="126" y="14" font-size="11" fill="#333">OOS</text>'
    )
    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  <line x1="{pad_l}" y1="{zero_y:.1f}" x2="{pad_l+w}" y2="{zero_y:.1f}" stroke="#9ca3af" stroke-dasharray="4,3"/>
  {bars}{labels}{legend}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
</svg>"""


def _mc_hist_svg(sharpes: np.ndarray, orig: float, width: int = 900, height: int = 200) -> str:
    """Monte Carlo Sharpe distribution histogram."""
    pad_l, pad_r, pad_t, pad_b = 60, 20, 20, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    # Guard: need meaningful variance
    finite = sharpes[np.isfinite(sharpes)]
    if len(finite) < 5 or (finite.max() - finite.min()) < 1e-9:
        return '<svg viewBox="0 0 900 200" xmlns="http://www.w3.org/2000/svg"><text x="50" y="50" font-size="13" fill="#999">Insufficient variance for histogram</text></svg>'

    n_bins = min(40, max(10, len(finite) // 10))
    counts, edges = np.histogram(finite, bins=n_bins)
    mx_cnt = counts.max()
    bin_w = w / n_bins

    bars = ""
    for i, cnt in enumerate(counts):
        bh = cnt / mx_cnt * h
        bx = pad_l + i * bin_w
        by = pad_t + h - bh
        col = "#ef4444" if edges[i] >= orig else "#93c5fd"
        bars += f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bin_w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.8"/>'

    # Original line
    orig_x = pad_l + (orig - edges[0]) / (edges[-1] - edges[0]) * w
    orig_line = (
        f'<line x1="{orig_x:.1f}" y1="{pad_t}" x2="{orig_x:.1f}" y2="{pad_t+h}"'
        f' stroke="#1d4ed8" stroke-width="2" stroke-dasharray="5,3"/>'
        f'<text x="{orig_x+4:.1f}" y="{pad_t+14}" font-size="10" fill="#1d4ed8">orig={orig:.2f}</text>'
    )
    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  {bars}{orig_line}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  <text x="72" y="14" font-size="11" fill="#555">Monte Carlo Sharpe Distribution</text>
</svg>"""


def _sensitivity_svg(sens_results: list, width: int = 900, height: int = 200) -> str:
    """Line chart: param value vs score for each parameter."""
    if not sens_results:
        return ""
    colors = ["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"]
    pad_l, pad_r, pad_t, pad_b = 70, 150, 20, 50
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    all_scores = [s for sr in sens_results for s in sr.scores if s > -999]
    if not all_scores:
        return ""
    mn_s = min(all_scores)
    mx_s = max(all_scores)
    rng_s = mx_s - mn_s if mx_s != mn_s else 1

    lines_svg = ""
    legend_svg = ""
    for idx, sr in enumerate(sens_results[:5]):
        col = colors[idx % len(colors)]
        valid = [(v, s) for v, s in zip(sr.param_values, sr.scores) if s > -999]
        if len(valid) < 2:
            continue
        n = len(valid)
        pts = []
        for j, (v, s) in enumerate(valid):
            x = pad_l + j / (n - 1) * w
            y = pad_t + h - (s - mn_s) / rng_s * h
            pts.append(f"{x:.1f},{y:.1f}")
        lines_svg += f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2"/>'
        legend_svg += (
            f'<rect x="{width-140}" y="{8+idx*18}" width="10" height="10" fill="{col}" rx="2"/>'
            f'<text x="{width-126}" y="{17+idx*18}" font-size="10" fill="#333">{sr.param_name}</text>'
        )

    y_ticks = ""
    for tick in np.linspace(mn_s, mx_s, 5):
        y = pad_t + h - (tick - mn_s) / rng_s * h
        y_ticks += (
            f'<line x1="{pad_l-4}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="#bbb"/>'
            f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#666">{tick:.2f}</text>'
        )

    return f"""<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart-svg">
  <rect width="{width}" height="{height}" fill="#fafafa" rx="6"/>
  {y_ticks}{lines_svg}{legend_svg}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc"/>
  <text x="72" y="14" font-size="11" fill="#555">Parameter Sensitivity</text>
</svg>"""


# ─────────────────────────────────────────
# Stat card helpers
# ─────────────────────────────────────────
def _stat_card(label: str, value: str, sub: str = "", color: str = "#2563eb") -> str:
    return f"""
<div class="stat-card">
  <div class="stat-label">{label}</div>
  <div class="stat-value" style="color:{color};">{value}</div>
  <div class="stat-sub">{sub}</div>
</div>"""


def _section(title: str, content: str) -> str:
    return f"""
<section class="report-section">
  <h2 class="section-title">{title}</h2>
  {content}
</section>"""


# ─────────────────────────────────────────
# HTML Report Generator
# ─────────────────────────────────────────
class HTMLReporter:
    """
    Generates a self-contained single-file HTML backtest report.
    No external CDN dependencies — everything is inline.
    """

    # ── CSS ──────────────────────────────────────────────────────────────────
    _CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #f1f5f9; color: #1e293b; font-size: 14px; }
.page-wrap { max-width: 1100px; margin: 0 auto; padding: 24px; }
header { background: linear-gradient(135deg,#1e3a5f,#2563eb);
         color:#fff; padding: 28px 32px; border-radius: 12px; margin-bottom: 24px; }
header h1 { font-size: 24px; font-weight: 700; letter-spacing: -.5px; }
header p  { opacity: .75; font-size: 13px; margin-top: 4px; }
.stat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px,1fr)); gap: 12px; margin-bottom: 16px; }
.stat-card { background: #fff; border-radius: 10px; padding: 16px 18px;
             box-shadow: 0 1px 4px rgba(0,0,0,.08); }
.stat-label { font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: .6px; }
.stat-value { font-size: 22px; font-weight: 700; margin: 6px 0 2px; }
.stat-sub   { font-size: 11px; color: #94a3b8; }
.report-section { background: #fff; border-radius: 12px; padding: 22px 24px;
                  margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }
.section-title { font-size: 16px; font-weight: 600; color: #1e3a5f;
                 margin-bottom: 16px; padding-bottom: 8px;
                 border-bottom: 2px solid #e2e8f0; }
.chart-svg { width: 100%; height: auto; display: block; border-radius: 8px; }
.monthly-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
.monthly-table th, .monthly-table td { text-align: center; padding: 5px 6px; border: 1px solid #e2e8f0; }
.monthly-table th { background: #f8fafc; font-weight: 600; color: #475569; }
.th-month { min-width: 46px; }
.td-year  { background: #f8fafc; font-weight: 600; color: #334155; }
.metrics-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.metrics-table tr:nth-child(even) td { background: #f8fafc; }
.metrics-table td { padding: 7px 12px; border-bottom: 1px solid #e2e8f0; }
.metrics-table td:first-child { color: #64748b; font-weight: 500; width: 50%; }
.metrics-table td:last-child  { font-weight: 600; text-align: right; }
.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.badge { display: inline-block; padding: 2px 10px; border-radius: 20px;
         font-size: 11px; font-weight: 600; }
.badge-green { background:#dcfce7; color:#15803d; }
.badge-red   { background:#fee2e2; color:#b91c1c; }
.badge-amber { background:#fef3c7; color:#b45309; }
.wfo-table { width:100%; border-collapse:collapse; font-size:12px; }
.wfo-table th,.wfo-table td { padding:6px 10px; border:1px solid #e2e8f0; text-align:center; }
.wfo-table th { background:#f8fafc; font-weight:600; color:#475569; }
@media (max-width:700px) { .two-col { grid-template-columns:1fr; } .stat-grid { grid-template-columns:1fr 1fr; } }
"""

    # ── build ────────────────────────────────────────────────────────────────
    def generate(
        self,
        data: BacktestReportData,
        output_path: Optional[str] = None,
    ) -> str:
        """Build the HTML string; optionally write to file."""
        pr = data.performance_report
        equity = data.engine_result.get("equity_curve")

        sections_html = ""

        # ── Key metrics row ──────────────────────────────────────────────────
        if pr:
            r, d, t = pr.returns, pr.drawdown, pr.trades
            total_col = "#10b981" if r.total_return >= 0 else "#ef4444"
            sharpe_col = "#10b981" if r.sharpe_ratio >= 1 else ("#f59e0b" if r.sharpe_ratio >= 0 else "#ef4444")
            dd_col = "#ef4444" if d.max_drawdown < -0.15 else ("#f59e0b" if d.max_drawdown < -0.05 else "#10b981")
            cards = (
                _stat_card("Total Return", f"{r.total_return:+.2f}%", f"Ann: {r.annualized_return:+.2f}%", total_col) +
                _stat_card("Sharpe Ratio", f"{r.sharpe_ratio:.3f}", f"Sortino: {r.sortino_ratio:.3f}", sharpe_col) +
                _stat_card("Max Drawdown", f"{d.max_drawdown*100:.2f}%", f"Ulcer: {d.ulcer_index:.4f}", dd_col) +
                _stat_card("Calmar Ratio", f"{r.calmar_ratio:.3f}", f"Omega: {r.omega_ratio:.3f}") +
                _stat_card("Ann. Vol", f"{r.annualized_volatility:.2f}%", f"Bars: {pr.num_bars}") +
                _stat_card("Num Trades", f"{t.num_trades}", f"Win: {t.win_rate*100:.1f}%") +
                _stat_card("Profit Factor", f"{t.profit_factor:.3f}" if t.profit_factor < 1e6 else "∞",
                           f"Expect: ${t.expectancy:,.0f}") +
                _stat_card("Commission", f"${t.total_commission:,.0f}", f"Slip: ${t.total_slippage:,.0f}", "#64748b")
            )
            sections_html += f'<div class="stat-grid">{cards}</div>'

        # ── Equity curve ─────────────────────────────────────────────────────
        if equity is not None and len(equity) > 1:
            svg = _equity_svg(equity, data.benchmark_equity)
            bench_label = f' vs <span style="color:#f59e0b">{data.benchmark_name}</span>' if data.benchmark_equity is not None else ""
            sections_html += _section(
                f"Equity Curve{bench_label}",
                f'<p style="font-size:12px;color:#94a3b8;margin-bottom:8px;">Base = 100 (normalised)</p>{svg}',
            )

        # ── Drawdown ─────────────────────────────────────────────────────────
        if equity is not None and len(equity) > 1 and pr:
            d = pr.drawdown
            dd_svg = _drawdown_svg(equity)
            dd_table = f"""
<table class="metrics-table" style="margin-top:14px;max-width:500px;">
  <tr><td>Max Drawdown</td><td>{d.max_drawdown*100:.2f}%</td></tr>
  <tr><td>Avg Drawdown</td><td>{d.avg_drawdown*100:.2f}%</td></tr>
  <tr><td>Max DD Duration</td><td>{d.max_drawdown_duration_days} days</td></tr>
  <tr><td>Recovery Duration</td><td>{d.recovery_duration_days} days</td></tr>
  <tr><td>Ulcer Index</td><td>{d.ulcer_index:.4f}</td></tr>
  <tr><td>DD Start</td><td>{d.max_drawdown_start}</td></tr>
  <tr><td>DD End</td><td>{d.max_drawdown_end}</td></tr>
  <tr><td>Recovery Date</td><td>{d.max_drawdown_recovery if d.max_drawdown_recovery else 'Not yet'}</td></tr>
</table>"""
            sections_html += _section("Drawdown Analysis", dd_svg + dd_table)

        # ── Rolling Sharpe ───────────────────────────────────────────────────
        if pr and pr.rolling_sharpe is not None and len(pr.rolling_sharpe) > 1:
            rs_svg = _rolling_sharpe_svg(pr.rolling_sharpe)
            sections_html += _section("Rolling Sharpe (12M)", rs_svg)

        # ── Full metrics two-col table ────────────────────────────────────────
        if pr:
            r, t = pr.returns, pr.trades
            left = f"""
<table class="metrics-table">
  <tr><td>Total Return</td><td>{r.total_return:+.2f}%</td></tr>
  <tr><td>Annualised Return</td><td>{r.annualized_return:+.2f}%</td></tr>
  <tr><td>Annualised Volatility</td><td>{r.annualized_volatility:.2f}%</td></tr>
  <tr><td>Sharpe Ratio</td><td>{r.sharpe_ratio:.4f}</td></tr>
  <tr><td>Sortino Ratio</td><td>{r.sortino_ratio:.4f}</td></tr>
  <tr><td>Calmar Ratio</td><td>{r.calmar_ratio:.4f}</td></tr>
  <tr><td>Omega Ratio</td><td>{r.omega_ratio:.4f}</td></tr>
  <tr><td>Information Ratio</td><td>{r.information_ratio:.4f}</td></tr>
</table>"""
            right = f"""
<table class="metrics-table">
  <tr><td>Num Trades</td><td>{t.num_trades}</td></tr>
  <tr><td>Win Rate</td><td>{t.win_rate*100:.2f}%</td></tr>
  <tr><td>Profit Factor</td><td>{t.profit_factor:.4f}</td></tr>
  <tr><td>Avg Win</td><td>${t.avg_win:,.2f}</td></tr>
  <tr><td>Avg Loss</td><td>${t.avg_loss:,.2f}</td></tr>
  <tr><td>Win/Loss Ratio</td><td>{t.win_loss_ratio:.4f}</td></tr>
  <tr><td>Expectancy</td><td>${t.expectancy:,.2f}</td></tr>
  <tr><td>Avg Holding (days)</td><td>{t.avg_holding_days:.1f}</td></tr>
</table>"""
            sections_html += _section(
                "Detailed Metrics",
                f'<div class="two-col">{left}{right}</div>',
            )

        # ── Benchmark metrics ─────────────────────────────────────────────────
        if pr and pr.benchmark:
            b = pr.benchmark
            up_badge = f'<span class="badge badge-green">{b.up_capture*100:.1f}%</span>'
            dn_badge = f'<span class="badge badge-red">{b.down_capture*100:.1f}%</span>'
            bm_table = f"""
<table class="metrics-table" style="max-width:500px;">
  <tr><td>Alpha</td><td>{b.alpha*100:+.3f}%</td></tr>
  <tr><td>Beta</td><td>{b.beta:.4f}</td></tr>
  <tr><td>Correlation</td><td>{b.correlation:.4f}</td></tr>
  <tr><td>Tracking Error</td><td>{b.tracking_error*100:.3f}%</td></tr>
  <tr><td>Information Ratio</td><td>{b.information_ratio:.4f}</td></tr>
  <tr><td>Up Capture</td><td>{up_badge}</td></tr>
  <tr><td>Down Capture</td><td>{dn_badge}</td></tr>
  <tr><td>Benchmark Return (ann.)</td><td>{b.benchmark_return*100:.2f}%</td></tr>
</table>"""
            sections_html += _section(f"Benchmark — {data.benchmark_name}", bm_table)

        # ── Monthly returns heatmap ───────────────────────────────────────────
        if pr and pr.monthly_returns is not None and len(pr.monthly_returns) > 0:
            sections_html += _section(
                "Monthly Returns (%)",
                _monthly_table_html(pr.monthly_returns),
            )

        # ── Annual returns table ──────────────────────────────────────────────
        if pr and pr.annual_returns is not None and len(pr.annual_returns) > 0:
            rows = ""
            for yr, ret in pr.annual_returns.items():
                col = "#10b981" if ret >= 0 else "#ef4444"
                rows += f'<tr><td>{str(yr)[:4]}</td><td style="color:{col};font-weight:700;">{ret:+.2f}%</td></tr>'
            sections_html += _section(
                "Annual Returns",
                f'<table class="metrics-table" style="max-width:280px;">{rows}</table>',
            )

        # ── WFO ──────────────────────────────────────────────────────────────
        if data.wfo_result is not None:
            wfo = data.wfo_result
            wfo_svg = _wfo_bar_svg(wfo.windows)
            wfo_rows = ""
            for win in wfo.windows:
                eff_col = "#10b981" if win.efficiency >= 0.5 else ("#f59e0b" if win.efficiency >= 0 else "#ef4444")
                wfo_rows += (
                    f"<tr><td>{win.fold}</td>"
                    f"<td>{win.is_start.date()} → {win.is_end.date()}</td>"
                    f"<td>{win.oos_start.date()} → {win.oos_end.date()}</td>"
                    f"<td>{win.is_score:.4f}</td>"
                    f"<td>{win.oos_score:.4f}</td>"
                    f'<td style="color:{eff_col};font-weight:600;">{win.efficiency:.4f}</td>'
                    f"<td>{win.best_params}</td></tr>"
                )
            wfo_summary = f"""
<div class="stat-grid" style="margin-bottom:14px;">
  {_stat_card("Avg Efficiency", f"{wfo.avg_efficiency:.4f}", "OOS/IS ratio")}
  {_stat_card("Degradation", f"{wfo.degradation_ratio:.4f}", "avg OOS / avg IS")}
  {_stat_card("Folds", str(len(wfo.windows)))}
</div>
{wfo_svg}
<table class="wfo-table" style="margin-top:14px;">
  <thead><tr><th>Fold</th><th>IS Period</th><th>OOS Period</th><th>IS Score</th><th>OOS Score</th><th>Efficiency</th><th>Best Params</th></tr></thead>
  <tbody>{wfo_rows}</tbody>
</table>"""
            sections_html += _section("Walk-Forward Optimization", wfo_summary)

        # ── Monte Carlo ───────────────────────────────────────────────────────
        if data.mc_result is not None:
            mc = data.mc_result
            robust_badge = (
                '<span class="badge badge-green">ROBUST</span>'
                if mc.is_robust else
                '<span class="badge badge-red">NOT ROBUST</span>'
            )
            mc_svg = (
                _mc_hist_svg(mc.sharpe_distribution, mc.original_sharpe)
                if mc.sharpe_distribution is not None else ""
            )
            ci = mc.confidence_intervals.get("sharpe", {})
            mc_table = f"""
<div style="margin-bottom:12px;">{robust_badge}</div>
{mc_svg}
<table class="metrics-table" style="margin-top:14px;max-width:420px;">
  <tr><td>Simulations</td><td>{mc.n_simulations}</td></tr>
  <tr><td>Original Sharpe</td><td>{mc.original_sharpe:.4f}</td></tr>
  <tr><td>Sharpe Percentile</td><td>{mc.sharpe_percentile:.2%}</td></tr>
  <tr><td>p-value</td><td>{mc.p_value:.4f}</td></tr>
  <tr><td>Sharpe CI (5th–95th)</td><td>[{ci.get('p5',0):.3f}, {ci.get('p95',0):.3f}]</td></tr>
</table>"""
            sections_html += _section("Monte Carlo Robustness", mc_table)

        # ── CPCV ─────────────────────────────────────────────────────────────
        if data.cpcv_result is not None:
            cpcv = data.cpcv_result
            pbo = cpcv.backtest_overfitting_probability
            pbo_badge = (
                '<span class="badge badge-green">Low Overfit Risk</span>' if pbo < 0.25 else
                '<span class="badge badge-amber">Moderate Risk</span>' if pbo < 0.50 else
                '<span class="badge badge-red">High Overfit Risk</span>'
            )
            cpcv_content = f"""
{pbo_badge}
<table class="metrics-table" style="margin-top:12px;max-width:420px;">
  <tr><td>Paths Evaluated</td><td>{cpcv.n_paths}</td></tr>
  <tr><td>Combinations</td><td>{cpcv.n_combinations}</td></tr>
  <tr><td>PBO</td><td>{pbo:.4f}</td></tr>
  <tr><td>Deflated Sharpe Ratio</td><td>{cpcv.deflated_sharpe_ratio:.4f}</td></tr>
  <tr><td>Median OOS Sharpe</td><td>{cpcv.median_oos_sharpe:.4f}</td></tr>
  <tr><td>Interpretation</td><td>{cpcv.pbo_interpretation}</td></tr>
</table>"""
            sections_html += _section("CPCV — Overfit Analysis", cpcv_content)

        # ── Sensitivity ───────────────────────────────────────────────────────
        if data.sensitivity_results:
            sens_svg = _sensitivity_svg(data.sensitivity_results)
            sens_rows = ""
            for sr in data.sensitivity_results:
                stab_col = "#10b981" if sr.stability_score > 0.7 else ("#f59e0b" if sr.stability_score > 0.4 else "#ef4444")
                sens_rows += (
                    f"<tr><td>{sr.param_name}</td>"
                    f"<td>{sr.best_value}</td>"
                    f"<td>{sr.best_score:.4f}</td>"
                    f'<td style="color:{stab_col};font-weight:600;">{sr.stability_score:.4f}</td></tr>'
                )
            sens_content = f"""
{sens_svg}
<table class="metrics-table" style="margin-top:14px;max-width:550px;">
  <thead style="background:#f8fafc;">
    <tr><td><b>Parameter</b></td><td><b>Best Value</b></td><td><b>Best Score</b></td><td><b>Stability</b></td></tr>
  </thead>
  <tbody>{sens_rows}</tbody>
</table>"""
            sections_html += _section("Parameter Sensitivity", sens_content)

        # ── Multi-strategy contribution ───────────────────────────────────────
        if data.strategy_equities and len(data.strategy_equities) > 1:
            from backtesting.performance import strategy_contribution
            contrib_df = strategy_contribution(data.strategy_equities)
            if len(contrib_df) > 0:
                rows_html = ""
                for _, row in contrib_df.iterrows():
                    col = "#10b981" if row.get("weighted_return_pct", 0) >= 0 else "#ef4444"
                    rows_html += (
                        f"<tr><td>{row['strategy']}</td>"
                        f"<td>{row.get('total_return_pct', 0):+.2f}%</td>"
                        f"<td>{row.get('sharpe', 0):.3f}</td>"
                        f"<td>{row.get('weight', 0):.3f}</td>"
                        f'<td style="color:{col};font-weight:600;">{row.get("weighted_return_pct", 0):+.2f}%</td>'
                        f"<td>{row.get('contribution_pct', 0):+.1f}%</td></tr>"
                    )
                contrib_content = f"""
<table class="metrics-table">
  <thead style="background:#f8fafc;">
    <tr><td><b>Strategy</b></td><td><b>Return</b></td><td><b>Sharpe</b></td>
    <td><b>Weight</b></td><td><b>Wtd Return</b></td><td><b>Contribution</b></td></tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>"""
                sections_html += _section("Strategy Contribution", contrib_content)

        # ── Assemble full page ────────────────────────────────────────────────
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Backtest Report — {data.strategy_name}</title>
  <style>{self._CSS}</style>
</head>
<body>
<div class="page-wrap">
  <header>
    <h1>📊 Backtest Report — {data.strategy_name}</h1>
    <p>Generated: {data.generated_at}</p>
  </header>
  {sections_html}
  <footer style="text-align:center;color:#94a3b8;font-size:11px;padding:16px 0;">
    Quant AI Agent · Backtesting Framework · {data.generated_at}
  </footer>
</div>
</body>
</html>"""

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_text(html, encoding="utf-8")
            logger.info("HTML report written → %s", output_path)

        return html


# ─────────────────────────────────────────
# ReportBuilder  (facade)
# ─────────────────────────────────────────
class ReportBuilder:
    """
    High-level facade that wires together engine result,
    PerformanceAnalyser, and optional optimizer results into
    text / JSON / HTML reports.

    Usage
    -----
    builder = ReportBuilder()
    builder.add_engine_result(result)
    builder.add_benchmark(spy_equity, "SPY")
    builder.add_wfo(wfo_result)
    builder.add_monte_carlo(mc_result)
    builder.add_cpcv(cpcv_result)
    builder.add_sensitivity(sens_list)

    text   = builder.text()
    js     = builder.json()
    html   = builder.html(output_path="report.html")
    """

    def __init__(
        self,
        freq: str = "1D",
        risk_free_rate: float = 0.0,
    ) -> None:
        self.freq = freq
        self.rfr = risk_free_rate
        self._data = BacktestReportData()

    def add_engine_result(self, result: Dict[str, Any]) -> "ReportBuilder":
        self._data.engine_result = result
        self._data.strategy_name = result.get("strategy", "Strategy")
        self._data.performance_report = self._build_perf(result)
        return self

    def add_benchmark(self, equity: pd.Series, name: str = "Benchmark") -> "ReportBuilder":
        self._data.benchmark_equity = equity
        self._data.benchmark_name = name
        # Recompute performance with benchmark
        if self._data.engine_result:
            self._data.performance_report = self._build_perf(
                self._data.engine_result, equity
            )
        return self

    def add_wfo(self, wfo: Any) -> "ReportBuilder":
        self._data.wfo_result = wfo
        return self

    def add_monte_carlo(self, mc: Any) -> "ReportBuilder":
        self._data.mc_result = mc
        return self

    def add_cpcv(self, cpcv: Any) -> "ReportBuilder":
        self._data.cpcv_result = cpcv
        return self

    def add_sensitivity(self, sens: List[Any]) -> "ReportBuilder":
        self._data.sensitivity_results = sens
        return self

    def add_strategy_equities(self, equities: Dict[str, pd.Series]) -> "ReportBuilder":
        self._data.strategy_equities = equities
        return self

    def _build_perf(
        self,
        result: Dict[str, Any],
        benchmark: Optional[pd.Series] = None,
    ) -> Any:
        from backtesting.performance import PerformanceAnalyser
        analyser = PerformanceAnalyser(freq=self.freq, risk_free_rate=self.rfr)
        return analyser.analyse(
            equity_curve=result["equity_curve"],
            trades_df=result.get("trades"),
            strategy_name=result.get("strategy", "Strategy"),
            benchmark=benchmark if benchmark is not None else self._data.benchmark_equity,
            initial_capital=result.get("initial_capital"),
        )

    def text(self) -> str:
        return TextReporter.summary(self._data)

    def json(self) -> str:
        return TextReporter.to_json(self._data)

    def html(self, output_path: Optional[str] = None) -> str:
        return HTMLReporter().generate(self._data, output_path=output_path)


# ─────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    from backtesting.engine import (
        BacktestEngine, SlippageModel, SimpleMovingAverageCrossStrategy,
    )
    from backtesting.optimizer import StrategyOptimizer

    rng = np.random.default_rng(5)
    dates = pd.date_range("2018-01-01", "2023-12-31", freq="B")
    rows = []
    for sym in ["AAPL", "MSFT"]:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0005, 0.015)
            price = max(price * (1 + ret), 1)
            rows.append({
                "timestamp": d, "symbol": sym,
                "open": price, "high": price*1.006, "low": price*0.994,
                "close": price, "volume": float(rng.integers(1_000_000, 8_000_000)),
            })
    df = pd.DataFrame(rows)

    engine = BacktestEngine(
        initial_capital=1_000_000,
        slippage_model=SlippageModel.SQRT_IMPACT,
        commission_params={"commission_rate": 0.0005},
    )
    engine.load_data(df)
    result = engine.run(SimpleMovingAverageCrossStrategy(10, 30))

    # Benchmark
    bh = df[df["symbol"] == "AAPL"].set_index("timestamp")["close"]
    bh_equity = bh / bh.iloc[0] * 1_000_000

    # WFO
    engine_kwargs = {"initial_capital": 1_000_000, "slippage_model": SlippageModel.SQRT_IMPACT,
                     "commission_params": {"commission_rate": 0.0005}}
    optimizer = StrategyOptimizer(BacktestEngine, SimpleMovingAverageCrossStrategy,
                                  engine_kwargs, scoring="sharpe", max_workers=2)
    wfo = optimizer.walk_forward_optimize(
        df, {"fast_period": [5, 10], "slow_period": [20, 30]},
        n_splits=3, oos_ratio=0.25,
    )

    mc = None
    if wfo.combined_oos_equity is not None and len(wfo.combined_oos_equity) > 20:
        mc = optimizer.monte_carlo(wfo.combined_oos_equity, n_simulations=300)

    # Build & export
    builder = (
        ReportBuilder(freq="1D", risk_free_rate=0.04)
        .add_engine_result(result)
        .add_benchmark(bh_equity, "AAPL B&H")
        .add_wfo(wfo)
    )
    if mc:
        builder.add_monte_carlo(mc)

    print(builder.text())

    json_str = builder.json()
    assert json.loads(json_str)
    print("\nJSON serialisation: OK")

    html = builder.html(output_path="/mnt/user-data/outputs/backtest_report.html")
    print(f"HTML report: {len(html):,} chars  →  /mnt/user-data/outputs/backtest_report.html")
PHASE6_HEREDOC_END

echo ""
echo "✅ Phase 6 파일 생성 완료!"
