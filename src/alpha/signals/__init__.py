"""Signals: each maps a price panel to a cross-sectional score (higher = long)."""

from alpha.signals.base import Signal, get_signal, register
from alpha.signals.composite import CompositeSignal, xs_rank
from alpha.signals.lowvol import LowVolatility
from alpha.signals.momentum import Momentum
from alpha.signals.reversal import ShortTermReversal

__all__ = [
    "Signal",
    "get_signal",
    "register",
    "Momentum",
    "LowVolatility",
    "ShortTermReversal",
    "CompositeSignal",
    "xs_rank",
]
