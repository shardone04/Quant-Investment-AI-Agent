"""
strategies/momentum/__init__.py
"""

from strategies.momentum.dual_momentum import DualMomentumStrategy
from strategies.momentum.cross_sectional_momentum import CrossSectionalMomentumStrategy
from strategies.momentum.time_series_momentum import (
    TimeSeriesMomentumStrategy,
    MomentumCrashDefense,
)

__all__ = [
    "DualMomentumStrategy",
    "CrossSectionalMomentumStrategy",
    "TimeSeriesMomentumStrategy",
    "MomentumCrashDefense",
]
