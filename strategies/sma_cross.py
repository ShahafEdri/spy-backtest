import numpy as np
from backtesting.lib import crossover

from .base import BaseStrategy


def _sma(arr, period):
    result = np.full(len(arr), np.nan)
    for i in range(period - 1, len(arr)):
        result[i] = arr[i - period + 1 : i + 1].mean()
    return result


class SMACross(BaseStrategy):
    fast_window = 50
    slow_window = 200

    def init(self):
        close = self.data.Close
        self.fast_sma = self.I(_sma, close, self.fast_window)
        self.slow_sma = self.I(_sma, close, self.slow_window)

    def next(self):
        if crossover(self.fast_sma, self.slow_sma):
            if not self.position:
                self.buy()
        elif crossover(self.slow_sma, self.fast_sma):
            if self.position:
                self.position.close()
