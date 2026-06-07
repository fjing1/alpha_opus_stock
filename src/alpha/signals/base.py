"""Signal base class and a small name->signal registry.

A Signal turns a wide close-price panel (dates x tickers) into a score panel of
the same shape. Higher score = more attractive to hold long. Every signal must
be **causal**: the score at date *t* may only use prices up to and including *t*
(enforced in practice by using only ``.shift()`` of past data). This is what
``tests/test_signals.py`` checks.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

_REGISTRY: dict[str, "Signal"] = {}


def register(signal: "Signal") -> "Signal":
    _REGISTRY[signal.name] = signal
    return signal


def get_signal(name: str) -> "Signal":
    if name not in _REGISTRY:
        raise KeyError(f"unknown signal {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


class Signal(ABC):
    name: str = "base"

    @abstractmethod
    def compute(self, close: pd.DataFrame) -> pd.DataFrame:
        """Return a score panel aligned to ``close`` (higher = long)."""
        raise NotImplementedError
