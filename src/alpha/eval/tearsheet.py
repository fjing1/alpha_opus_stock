"""Tearsheet: a console metrics table + an equity/drawdown PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def print_metrics_table(rows: dict[str, dict[str, float]]) -> None:
    """Pretty-print {label: {metric: value}} as an aligned console table."""
    if not rows:
        return
    metrics = list(next(iter(rows.values())).keys())
    label_w = max(len(k) for k in rows) + 2
    header = " " * label_w + "".join(f"{m:>13}" for m in metrics)
    print(header)
    print("-" * len(header))
    pct = {"CAGR", "Vol", "MaxDD", "TotalReturn", "Alpha(ann)"}
    for label, vals in rows.items():
        line = f"{label:<{label_w}}"
        for m in metrics:
            v = vals.get(m, float("nan"))
            cell = f"{v*100:.1f}%" if m in pct else f"{v:.2f}"
            line += f"{cell:>13}"
        print(line)


def save_tearsheet(
    strategy: pd.Series,
    benchmarks: dict[str, pd.Series],
    path: str | Path,
    title: str = "Strategy",
) -> Path:
    """Equity curves (log scale) + strategy drawdown; returns the saved path."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), height_ratios=[3, 1], sharex=True)

    eq = (1.0 + strategy.fillna(0)).cumprod()
    ax1.plot(eq.index, eq.values, label=title, linewidth=1.8, color="#1f77b4")
    for name, bench in benchmarks.items():
        beq = (1.0 + bench.reindex(strategy.index).fillna(0)).cumprod()
        ax1.plot(beq.index, beq.values, label=name, linewidth=1.2, alpha=0.8)
    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of $1 (log)")
    ax1.legend(loc="upper left")
    ax1.grid(True, which="both", alpha=0.2)
    ax1.set_title(f"{title}: equity curve vs benchmarks")

    dd = eq / eq.cummax() - 1.0
    ax2.fill_between(dd.index, dd.values, 0, color="#d62728", alpha=0.4)
    ax2.set_ylabel("Drawdown")
    ax2.grid(True, alpha=0.2)

    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
