"""
Algorithmic Trading and Backtesting Framework

A modular framework for developing, testing, and analyzing trading strategies.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from .data import DataProvider, YahooDataProvider, DataManager
from .strategy import Strategy, MovingAverageStrategy, MeanReversionStrategy, BuyAndHoldStrategy
from .backtest import BacktestEngine
from .portfolio import Portfolio, Position
from .metrics import PerformanceMetrics

__all__ = [
    "DataProvider",
    "YahooDataProvider",
    "DataManager",
    "Strategy",
    "MovingAverageStrategy",
    "MeanReversionStrategy",
    "BuyAndHoldStrategy",
    "BacktestEngine",
    "Portfolio",
    "Position",
    "PerformanceMetrics"
]