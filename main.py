import argparse
import json
import sys
from datetime import date

from backtest.metrics import print_summary, save_html_report
from backtest.optimizer import grid_search
from backtest.runner import run
from data.fetcher import fetch_spy
from strategies.rsi_mean_revert import RSIMeanRevert
from strategies.sma_cross import SMACross

STRATEGIES = {
    "sma_cross": SMACross,
    "rsi_mean_revert": RSIMeanRevert,
}


def _default_output(strategy_name: str) -> str:
    return f"reports/{strategy_name}_{date.today().strftime('%Y%m%d')}.html"


def cmd_run(args) -> int:
    if args.strategy not in STRATEGIES:
        print(f"Unknown strategy '{args.strategy}'. Available: {', '.join(STRATEGIES)}", file=sys.stderr)
        return 1

    strategy_class = STRATEGIES[args.strategy]
    params = json.loads(args.params) if args.params else None
    output = args.output or _default_output(args.strategy)

    data = fetch_spy(args.start, args.to, force_refresh=args.force_refresh)
    stats = run(strategy_class, data, cash=args.cash, commission=args.commission, params=params)

    print(f"\nStrategy: {args.strategy}  |  {args.start} → {args.to}\n")
    print_summary(stats)
    save_html_report(stats, output)
    print(f"\nHTML report saved to: {output}")
    return 0


def cmd_compare(args) -> int:
    data = fetch_spy(args.start, args.to, force_refresh=args.force_refresh)
    all_stats = {}

    for name, cls in STRATEGIES.items():
        try:
            all_stats[name] = run(cls, data, cash=args.cash, commission=args.commission)
        except Exception as exc:
            print(f"  {name} failed: {exc}", file=sys.stderr)

    print(f"\nComparison: {args.start} → {args.to}\n")
    for name, stats in all_stats.items():
        print(f"{'='*40}")
        print(f"Strategy: {name}")
        print_summary(stats)

    return 0


def cmd_optimize(args) -> int:
    if args.strategy not in STRATEGIES:
        print(f"Unknown strategy '{args.strategy}'. Available: {', '.join(STRATEGIES)}", file=sys.stderr)
        return 1

    strategy_class = STRATEGIES[args.strategy]
    param_grid = json.loads(args.param_grid)

    data = fetch_spy(args.start, args.to, force_refresh=args.force_refresh)
    results = grid_search(strategy_class, data, param_grid, metric=args.metric)

    print(f"\nOptimization results for {args.strategy} ({args.metric}):\n")
    print(results.to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SPY Backtesting Engine")
    sub = parser.add_subparsers(dest="command")

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--from", dest="start", required=True, metavar="DATE")
    shared.add_argument("--to", required=True, metavar="DATE")
    shared.add_argument("--cash", type=float, default=100_000)
    shared.add_argument("--commission", type=float, default=0.001)
    shared.add_argument("--force-refresh", action="store_true")

    p_run = sub.add_parser("run", parents=[shared])
    p_run.add_argument("--strategy", required=True)
    p_run.add_argument("--params", default=None)
    p_run.add_argument("--output", default=None)

    p_compare = sub.add_parser("compare", parents=[shared])  # noqa: F841

    p_opt = sub.add_parser("optimize", parents=[shared])
    p_opt.add_argument("--strategy", required=True)
    p_opt.add_argument("--param-grid", required=True)
    p_opt.add_argument("--metric", default="sharpe")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        if args.command == "run":
            return cmd_run(args)
        elif args.command == "compare":
            return cmd_compare(args)
        elif args.command == "optimize":
            return cmd_optimize(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
