import numpy as np
from backtesting.lib import crossover

from .base import BaseStrategy


def compute_rsi(close, period):
    delta = np.diff(close.astype(float))
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    rsi = np.full(len(close), np.nan)
    if len(delta) < period:
        return rsi

    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()

    for i in range(period, len(delta)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        rs = avg_gain / avg_loss if avg_loss != 0 else np.inf
        rsi[i + 1] = 100 - (100 / (1 + rs))

    return rsi


class RSIMeanRevert(BaseStrategy):
    rsi_period = 14
    oversold = 30
    overbought = 70

    def init(self):
        self.rsi = self.I(compute_rsi, self.data.Close, self.rsi_period)

    def next(self):
        if crossover(self.rsi, self.oversold):
            if not self.position:
                self.buy()
        elif crossover(self.rsi, self.overbought):
            if self.position:
                self.position.close()
