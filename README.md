# spy-backtest

A Python backtesting framework for SPY (S&P 500 ETF) using historical price data. Supports multiple trading strategies, performance reporting via QuantStats, and interactive charts via Plotly.

---

## Quickstart

```bash
# Install dependencies (requires uv)
uv sync

# Run a backtest
python main.py run --strategy sma_cross --from 2015-01-01 --to 2024-01-01
```

---

## Strategies

| Strategy key   | Description                                                   |
|----------------|---------------------------------------------------------------|
| `sma_cross`    | Simple moving average crossover (fast/slow SMA)               |
| `rsi_mean_rev` | RSI-based mean reversion (buy oversold, sell overbought)      |
| `buy_and_hold` | Baseline buy-and-hold benchmark                               |
| `macd`         | MACD signal-line crossover                                    |
| `bollinger`    | Bollinger Band breakout / mean-reversion                      |

---

## CLI Commands

```bash
# Run a backtest for a given strategy and date range
python main.py run --strategy <strategy_key> --from <YYYY-MM-DD> --to <YYYY-MM-DD>

# List all available strategies
python main.py list-strategies

# Generate a QuantStats HTML report for the last run
python main.py report --output reports/report.html

# Fetch and cache SPY price data locally (Parquet)
python main.py fetch --from 2010-01-01 --to 2024-01-01

# Run all strategies and compare results
python main.py compare --from 2015-01-01 --to 2024-01-01
```

---

## Project Layout

```
spy-backtest/
├── data/
│   └── cache/          # Cached Parquet price files (gitignored)
├── reports/            # Generated HTML/PNG reports (gitignored except .gitkeep)
├── strategies/         # One module per strategy
├── tests/              # pytest test suite
├── main.py             # CLI entry point
└── pyproject.toml
```

---

## Development

```bash
# Install with dev extras
uv sync --extra dev

# Lint and format
ruff check .
ruff format .

# Run tests
pytest
```
