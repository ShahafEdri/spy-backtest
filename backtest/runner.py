import pandas as pd
from backtesting import Backtest


def run(
    strategy_class: type,
    data: pd.DataFrame,
    cash: float = 100_000,
    commission: float = 0.001,
    params: dict = None,
) -> dict:
    bt = Backtest(data, strategy_class, cash=cash, commission=commission, exclusive_orders=True, finalize_trades=True)
    stats = bt.run(**(params or {}))

    buy_hold = (data["Close"].iloc[-1] / data["Close"].iloc[0] - 1) * 100

    equity_curve = stats["_equity_curve"]["Equity"]
    trades = stats["_trades"] if "_trades" in stats else pd.DataFrame()

    win_rate = stats.get("Win Rate [%]", 0.0)
    if pd.isna(win_rate):
        win_rate = 0.0

    return {
        "total_return_pct": float(stats["Return [%]"]),
        "cagr_pct": float(stats["CAGR [%]"]),
        "sharpe": float(stats["Sharpe Ratio"]),
        "max_drawdown_pct": float(stats["Max. Drawdown [%]"]),
        "win_rate_pct": float(win_rate),
        "num_trades": int(stats["# Trades"]),
        "buy_hold_return_pct": float(buy_hold),
        "equity_curve": equity_curve,
        "trades": trades,
    }
