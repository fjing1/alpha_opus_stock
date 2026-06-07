"""Phase-3 robustness CLI: stress-test a signal so we don't fool ourselves.

Runs a parameter sweep (plateau vs lucky cell), a multiple-testing-corrected
significance check (deflated Sharpe), breakeven transaction cost, a signal-decay
curve, per-year stability, and a comparison of regime rules (plain / hysteresis
band / dual-MA) to show whipsaw reduction.

Examples:
    uv run python -m alpha.robustness --synthetic
    uv run python -m alpha.robustness --start 2015-01-01
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np  # noqa: E402

from alpha.backtest import equal_weight_index, run_backtest  # noqa: E402
from alpha.backtest.regime import dual_ma_filter, market_proxy, trend_filter  # noqa: E402
from alpha.config import REPORTS_DIR  # noqa: E402
from alpha.config import TRADING_DAYS as ANN  # noqa: E402
from alpha.data.loader import load_dataset  # noqa: E402
from alpha.eval import summary  # noqa: E402
from alpha.eval.robustness import (  # noqa: E402
    breakeven_cost,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    plateau_summary,
    probabilistic_sharpe_ratio,
    signal_decay,
    subperiod_stats,
    sweep_signal,
)
from alpha.signals import Momentum  # noqa: E402

SQRT_ANN = np.sqrt(ANN)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--min-dollar-vol", type=float, default=5e6, dest="min_dollar_vol")
    args = p.parse_args()

    ds = load_dataset(
        synthetic=args.synthetic, seed=args.seed, start=args.start, end=args.end,
        refresh=args.refresh, min_dollar_vol=args.min_dollar_vol,
    )
    close, eligible = ds.close, ds.eligible
    ew = equal_weight_index(close, eligible)

    # ---- 1) Parameter sweep (momentum) ----------------------------------- #
    sig_grid = {"lookback": [126, 189, 252, 315], "skip": [0, 21]}
    bt_grid = {"top_n": [30, 50], "rebalance_days": [21, 63], "cost_bps": [10.0]}
    df = sweep_signal(close, lambda **kw: Momentum(**kw), sig_grid, bt_grid, eligible=eligible, ew=ew)

    plat = plateau_summary(df, "Sharpe")
    print(f"\n=== Parameter sweep: {plat['n_trials']} configs (momentum, alpha vs EW) ===")
    print(f"  Sharpe  median {plat['median']:.2f}  [p25 {plat['p25']:.2f}, p75 {plat['p75']:.2f}]"
          f"  range [{plat['worst']:.2f}, {plat['best']:.2f}]")
    print(f"  Fraction of configs with positive Sharpe: {plat['frac_positive']:.0%}")
    print("  -> a broad positive plateau is good; one lucky peak among negatives is a red flag")

    # ---- 2) Multiple-testing-corrected significance (deflated Sharpe) ----- #
    best_idx = df["Sharpe"].idxmax()
    best = df.loc[best_idx]
    best_scores = Momentum(lookback=int(best["lookback"]), skip=int(best["skip"])).compute(close)
    best_res = run_backtest(close, best_scores, eligible=eligible, top_n=int(best["top_n"]),
                            rebalance_days=int(best["rebalance_days"]), cost_bps=float(best["cost_bps"]))
    trial_pp = (df["Sharpe"] / SQRT_ANN).to_numpy()
    psr = probabilistic_sharpe_ratio(best_res.returns, 0.0)
    emax_ann = expected_max_sharpe(trial_pp, n_trials=len(df)) * SQRT_ANN
    dsr = deflated_sharpe_ratio(best_res.returns, trial_pp, n_trials=len(df))
    print("\n=== Best config & deflated Sharpe (corrects for searching) ===")
    print(f"  best: lookback={int(best['lookback'])} skip={int(best['skip'])} "
          f"top_n={int(best['top_n'])} rebal={int(best['rebalance_days'])}  "
          f"Sharpe(ann)={best['Sharpe']:.2f}")
    print(f"  PSR (vs 0, single test):           {psr:.3f}")
    print(f"  E[max Sharpe] from {len(df)} noise trials: {emax_ann:.2f} (ann)")
    print(f"  Deflated Sharpe Ratio (DSR):       {dsr:.3f}")
    print("  -> DSR > ~0.95 = best survives multiple testing; lower = likely luck")

    # ---- 3) Breakeven transaction cost ----------------------------------- #
    be = breakeven_cost(close, best_scores, eligible=eligible, ew=ew,
                        top_n=int(best["top_n"]), rebalance_days=int(best["rebalance_days"]))
    be_str = ">160 bps (survives full grid)" if not np.isfinite(be["breakeven_bps"]) \
        else f"{be['breakeven_bps']:.0f} bps"
    print("\n=== Cost tolerance ===")
    print(f"  Alpha at zero cost: {be['alpha_at_zero_cost']*100:.1f}%   Breakeven cost: {be_str}")

    # ---- 4) Signal decay across horizons --------------------------------- #
    decay = signal_decay(best_scores, close, eligible=eligible)
    print("\n=== Signal decay (mean rank-IC by forward horizon) ===")
    print("  " + "  ".join(f"{h}d:{ic:+.3f}" for h, ic in decay.items()))

    # ---- 5) Per-year stability ------------------------------------------- #
    sub = subperiod_stats(best_res.returns, ew=ew)
    print("\n=== Per-year stability (best config) ===")
    with_cols = [c for c in ("Sharpe", "Return", "EW_Return") if c in sub.columns]
    print(sub[with_cols].round(3).to_string())

    # ---- 6) Regime rule comparison (whipsaw reduction) ------------------- #
    market_price = (1.0 + ds.spy_returns.fillna(0.0)).cumprod() if ds.spy_returns is not None \
        else market_proxy(close, eligible)
    regimes = {
        "none": None,
        "trend(200)": trend_filter(market_price, 200),
        "trend(200,band3%)": trend_filter(market_price, 200, band=0.03),
        "dual-MA(50/200)": dual_ma_filter(market_price, 50, 200),
    }
    print("\n=== Regime overlays on best config (flips = exposure switches) ===")
    print(f"  {'rule':<20}{'Sharpe':>8}{'MaxDD':>9}{'Turnover':>10}{'Flips':>7}")
    for name, expo in regimes.items():
        res = run_backtest(close, best_scores, eligible=eligible, top_n=int(best["top_n"]),
                           rebalance_days=int(best["rebalance_days"]), cost_bps=float(best["cost_bps"]),
                           exposure=expo)
        s = summary(res.returns)
        flips = 0 if expo is None else int((expo.diff().abs() > 0).sum())
        print(f"  {name:<20}{s['Sharpe']:>8.2f}{s['MaxDD']*100:>8.1f}%{res.avg_turnover*100:>9.1f}%{flips:>7}")

    # ---- Heatmap of the sweep -------------------------------------------- #
    pivot = df.pivot_table(index="lookback", columns="top_n", values="Sharpe", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", origin="lower")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("top_n"); ax.set_ylabel("momentum lookback")
    ax.set_title("Sharpe across parameter grid (mean over other dims)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Sharpe")
    fig.tight_layout()
    out = REPORTS_DIR / "robustness_momentum.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\nSweep heatmap saved to {out}")


if __name__ == "__main__":
    main()
