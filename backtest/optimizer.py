import itertools
from datetime import timedelta

import pandas as pd
from dateutil.relativedelta import relativedelta

from .runner import run


def grid_search(
    strategy_class: type,
    data: pd.DataFrame,
    param_grid: dict,
    metric: str = "sharpe",
) -> pd.DataFrame:
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    results = []

    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        try:
            stats = run(strategy_class, data, params=params)
            row = {**params, metric: stats[metric] if metric in stats else stats.get(f"{metric}_pct", float("nan"))}
        except Exception:
            row = {**params, metric: float("nan")}
        results.append(row)

    df = pd.DataFrame(results)
    return df.sort_values(metric, ascending=False).reset_index(drop=True)


def walk_forward(
    strategy_class: type,
    data: pd.DataFrame,
    param_grid: dict,
    train_months: int = 24,
    test_months: int = 6,
) -> dict:
    windows = []
    start = data.index[0]
    end = data.index[-1]

    cursor = start
    while True:
        train_end = cursor + relativedelta(months=train_months)
        test_end = train_end + relativedelta(months=test_months)

        if test_end > end:
            break

        train_data = data.loc[cursor:train_end]
        test_data = data.loc[train_end:test_end]

        if len(train_data) < 50 or len(test_data) < 10:
            cursor += relativedelta(months=test_months)
            continue

        best = grid_search(strategy_class, train_data, param_grid)
        best_params = best.iloc[0].drop(labels=best.columns[-1]).to_dict()
        best_params = {k: type(param_grid[k][0])(v) for k, v in best_params.items() if k in param_grid}

        try:
            oos_stats = run(strategy_class, test_data, params=best_params)
        except Exception:
            cursor += relativedelta(months=test_months)
            continue

        windows.append({
            "train_start": cursor,
            "train_end": train_end,
            "test_start": train_end,
            "test_end": test_end,
            "best_params": best_params,
            "stats": oos_stats,
        })

        cursor += relativedelta(months=test_months)

    if not windows:
        return {"windows": [], "combined_return_pct": 0.0, "combined_sharpe": 0.0}

    combined_return = sum(w["stats"]["total_return_pct"] for w in windows) / len(windows)
    combined_sharpe = sum(w["stats"]["sharpe"] for w in windows) / len(windows)

    return {
        "windows": windows,
        "combined_return_pct": combined_return,
        "combined_sharpe": combined_sharpe,
    }
