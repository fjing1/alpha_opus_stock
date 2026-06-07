"""Evaluation: performance metrics, information coefficient, tearsheets."""

from alpha.eval.ic import decile_spread, information_coefficient
from alpha.eval.metrics import alpha_beta, summary
from alpha.eval.robustness import (
    breakeven_cost,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    plateau_summary,
    probabilistic_sharpe_ratio,
    signal_decay,
    subperiod_stats,
    sweep_signal,
)
from alpha.eval.walkforward import adaptive_composite_scores, daily_ic

__all__ = [
    "summary",
    "alpha_beta",
    "information_coefficient",
    "decile_spread",
    "adaptive_composite_scores",
    "daily_ic",
    "sweep_signal",
    "plateau_summary",
    "probabilistic_sharpe_ratio",
    "expected_max_sharpe",
    "deflated_sharpe_ratio",
    "breakeven_cost",
    "signal_decay",
    "subperiod_stats",
]
