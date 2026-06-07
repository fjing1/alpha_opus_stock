"""Phase-2 research CLI: compare signals, blends, and a regime overlay.

Runs each individual signal, a static composite, a walk-forward IC-weighted
adaptive composite, and that adaptive composite under a 200-day market regime
filter — all on the same universe, scored vs the equal-weight benchmark.

Examples:
    uv run python -m alpha.research --synthetic
    uv run python -m alpha.research --start 2015-01-01 --train 504
"""
from __future__ import annotations

import argparse

import pandas as pd

from alpha.backtest import equal_weight_index, run_backtest
from alpha.backtest.regime import market_proxy, trend_filter
from alpha.config import REPORTS_DIR
from alpha.data.loader import load_dataset
from alpha.eval import summary
from alpha.eval.walkforward import adaptive_composite_scores
from alpha.eval.tearsheet import print_metrics_table, save_tearsheet
from alpha.signals import CompositeSignal, LowVolatility, Momentum, ShortTermReversal


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--top-n", type=int, default=50, dest="top_n")
    p.add_argument("--rebalance", type=int, default=21)
    p.add_argument("--cost-bps", type=float, default=10.0, dest="cost_bps")
    p.add_argument("--min-dollar-vol", type=float, default=5e6, dest="min_dollar_vol")
    p.add_argument("--train", type=int, default=504, help="trailing window for IC-based blend weights")
    p.add_argument("--horizon", type=int, default=21, help="forward horizon for IC (use ~rebalance)")
    p.add_argument("--no-regime", action="store_true", help="skip the regime-filtered variant")
    args = p.parse_args()

    ds = load_dataset(
        synthetic=args.synthetic, seed=args.seed, start=args.start, end=args.end,
        refresh=args.refresh, min_dollar_vol=args.min_dollar_vol,
    )
    close, eligible, spy_ret = ds.close, ds.eligible, ds.spy_returns
    ew = equal_weight_index(close, eligible)

    bt = dict(eligible=eligible, top_n=args.top_n, rebalance_days=args.rebalance, cost_bps=args.cost_bps)

    # Build the regime exposure from SPY if we have it, else a universe proxy.
    market_price = (1.0 + spy_ret.fillna(0.0)).cumprod() if spy_ret is not None else market_proxy(close, eligible)
    exposure = trend_filter(market_price, window=200)

    signals = [Momentum(), LowVolatility(), ShortTermReversal()]
    adaptive_scores, weight_hist = adaptive_composite_scores(
        close, signals, eligible=eligible, train=args.train, horizon=args.horizon,
    )
    static_composite = CompositeSignal([Momentum(), LowVolatility()])

    # name -> (scores, exposure_or_None)
    runs = {
        "momentum": (Momentum().compute(close), None),
        "lowvol": (LowVolatility().compute(close), None),
        "reversal": (ShortTermReversal().compute(close), None),
        "composite(static)": (static_composite.compute(close), None),
        "composite(adaptive)": (adaptive_scores, None),
    }
    if not args.no_regime:
        runs["composite(adaptive)+regime"] = (adaptive_scores, exposure)

    # Evaluate over the window where adaptive weights are live, for a fair compare.
    cut = close.index[min(args.train + args.horizon, len(close) - 1)]

    results = {name: run_backtest(close, sc, exposure=ex, **bt) for name, (sc, ex) in runs.items()}
    rows = {"EqualWeight univ": summary(ew.loc[cut:])}
    for name, res in results.items():
        rows[name] = summary(res.returns.loc[cut:], bench=ew.loc[cut:])

    print(f"\n=== Performance (from {cut.date()}, alpha/beta vs EqualWeight) ===")
    print_metrics_table(rows)
    print("\nAvg one-sided turnover per rebalance:")
    for name, res in results.items():
        print(f"  {name:<28} {res.avg_turnover:6.1%}")

    mean_w = weight_hist.loc[cut:].mean()
    print("\n=== Adaptive blend weights (mean over eval window) ===")
    for sig, w in mean_w.items():
        print(f"  {sig:<10} {w:5.1%}")

    # Comparison tearsheet: regime-overlaid adaptive vs its building blocks.
    main_name = "composite(adaptive)+regime" if not args.no_regime else "composite(adaptive)"
    benchmarks = {"EqualWeight univ": ew, "momentum": results["momentum"].returns,
                  "composite(adaptive)": results["composite(adaptive)"].returns}
    if spy_ret is not None:
        benchmarks["SPY"] = spy_ret
    out = save_tearsheet(results[main_name].returns.loc[cut:],
                         {k: v.loc[cut:] for k, v in benchmarks.items()},
                         REPORTS_DIR / "research_compare.png", title=main_name)
    print(f"\nComparison tearsheet saved to {out}")


if __name__ == "__main__":
    main()
