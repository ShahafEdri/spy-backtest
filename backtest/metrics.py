import os

import quantstats as qs


def print_summary(stats: dict) -> None:
    rows = [
        ("Total Return %",      f"{stats['total_return_pct']:.2f}%"),
        ("Buy & Hold Return %", f"{stats['buy_hold_return_pct']:.2f}%"),
        ("CAGR %",              f"{stats['cagr_pct']:.2f}%"),
        ("Sharpe Ratio",        f"{stats['sharpe']:.3f}"),
        ("Max Drawdown %",      f"{stats['max_drawdown_pct']:.2f}%"),
        ("Win Rate %",          f"{stats['win_rate_pct']:.2f}%"),
        ("Num Trades",          str(stats['num_trades'])),
    ]
    width = max(len(r[0]) for r in rows) + 2
    print("-" * (width + 16))
    for label, value in rows:
        print(f"  {label:<{width}} {value:>12}")
    print("-" * (width + 16))


def save_html_report(stats: dict, output_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    returns = stats["equity_curve"].pct_change().dropna()
    returns.index = returns.index.normalize()
    qs.reports.html(returns, output=output_path, title="SPY Backtest Report")
