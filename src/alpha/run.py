"""CLI: load data -> compute a signal -> backtest -> metrics + tearsheet.

Examples:
    uv run python -m alpha.run --synthetic --signal momentum
    uv run python -m alpha.run --signal lowvol --top-n 50 --start 2015-01-01
"""
from __future__ import annotations

import argparse

from alpha.backtest import equal_weight_index, run_backtest
from alpha.config import REPORTS_DIR
from alpha.data.loader import load_dataset
from alpha.eval import information_coefficient, summary
from alpha.eval.ic import decile_spread
from alpha.eval.tearsheet import print_metrics_table, save_tearsheet
from alpha.signals import get_signal


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--signal", default="momentum", help="momentum | lowvol | reversal | composite")
    p.add_argument("--synthetic", action="store_true", help="use offline synthetic data")
    p.add_argument("--seed", type=int, default=0, help="synthetic data seed")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--refresh", action="store_true", help="re-download even if cached")
    p.add_argument("--top-n", type=int, default=50, dest="top_n")
    p.add_argument("--rebalance", type=int, default=21, help="rebalance every N trading days")
    p.add_argument("--cost-bps", type=float, default=10.0, dest="cost_bps")
    p.add_argument("--min-dollar-vol", type=float, default=5e6, dest="min_dollar_vol")
    args = p.parse_args()

    ds = load_dataset(
        synthetic=args.synthetic, seed=args.seed, start=args.start, end=args.end,
        refresh=args.refresh, min_dollar_vol=args.min_dollar_vol,
    )
    close, eligible, spy_ret = ds.close, ds.eligible, ds.spy_returns
    signal = get_signal(args.signal)
    scores = signal.compute(close)

    result = run_backtest(
        close, scores,
        eligible=eligible,
        top_n=args.top_n,
        rebalance_days=args.rebalance,
        cost_bps=args.cost_bps,
    )
    ew = equal_weight_index(close, eligible)

    # Metrics: strategy vs the equal-weight universe; alpha measured vs EW.
    rows = {
        f"{args.signal} top{args.top_n}": summary(result.returns, bench=ew),
        "EqualWeight univ": summary(ew),
    }
    if spy_ret is not None:
        rows["SPY"] = summary(spy_ret)

    print("\n=== Performance ===")
    print_metrics_table(rows)
    print(f"\nAvg one-sided turnover per rebalance: {result.avg_turnover:.1%}")

    ic = information_coefficient(scores, close, horizon=args.rebalance, eligible=eligible)
    ds_spread = decile_spread(scores, close, horizon=args.rebalance, eligible=eligible)
    print("\n=== Signal diagnostics ===")
    print(f"Mean rank-IC: {ic['mean_ic']:.4f}   IC-IR: {ic['ic_ir']:.2f}   ({ic['n_periods']} periods)")
    print(f"Top-bottom decile fwd-return spread ({args.rebalance}d): {ds_spread['spread']*100:.2f}%")

    benchmarks = {"EqualWeight univ": ew}
    if spy_ret is not None:
        benchmarks["SPY"] = spy_ret
    out = save_tearsheet(result.returns, benchmarks, REPORTS_DIR / f"tearsheet_{args.signal}.png",
                         title=f"{args.signal} top{args.top_n}")
    print(f"\nTearsheet saved to {out}")


if __name__ == "__main__":
    main()
