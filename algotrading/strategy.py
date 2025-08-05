"""
Trading strategy implementations.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import pandas as pd
import numpy as np
from enum import Enum


class Signal(Enum):
    """Trading signals."""
    BUY = 1
    SELL = -1
    HOLD = 0


class Strategy(ABC):
    """Abstract base class for trading strategies."""
    
    def __init__(self, name: str, parameters: Optional[Dict[str, Any]] = None):
        self.name = name
        self.parameters = parameters or {}
        self.signals = pd.DataFrame()
        
    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals based on data.
        
        Args:
            data: DataFrame with OHLCV data and indicators
            
        Returns:
            DataFrame with signal column (-1: sell, 0: hold, 1: buy)
        """
        pass
    
    def get_signal_at_date(self, date: datetime) -> Signal:
        """Get the trading signal for a specific date."""
        if self.signals.empty or date not in self.signals.index:
            return Signal.HOLD
        
        signal_value = self.signals.loc[date, 'signal']
        return Signal(signal_value)
    
    def validate_parameters(self) -> bool:
        """Validate strategy parameters."""
        return True


class MovingAverageStrategy(Strategy):
    """Simple moving average crossover strategy."""
    
    def __init__(self, fast_period: int = 20, slow_period: int = 50):
        super().__init__(
            name="Moving Average Crossover",
            parameters={"fast_period": fast_period, "slow_period": slow_period}
        )
        self.fast_period = fast_period
        self.slow_period = slow_period
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on moving average crossover."""
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data['Close']
        
        # Calculate moving averages
        signals['fast_ma'] = data['Close'].rolling(window=self.fast_period).mean()
        signals['slow_ma'] = data['Close'].rolling(window=self.slow_period).mean()
        
        # Generate signals
        signals['signal'] = 0
        signals.iloc[self.slow_period:, signals.columns.get_loc('signal')] = np.where(
            signals['fast_ma'].iloc[self.slow_period:] > signals['slow_ma'].iloc[self.slow_period:], 1, 0
        )
        
        # Generate position changes
        signals['positions'] = signals['signal'].diff()
        
        self.signals = signals
        return signals
    
    def validate_parameters(self) -> bool:
        """Validate strategy parameters."""
        return (self.fast_period > 0 and 
                self.slow_period > 0 and 
                self.fast_period < self.slow_period)


class MeanReversionStrategy(Strategy):
    """Mean reversion strategy using Bollinger Bands."""
    
    def __init__(self, window: int = 20, num_std: float = 2.0, rsi_period: int = 14):
        super().__init__(
            name="Mean Reversion",
            parameters={"window": window, "num_std": num_std, "rsi_period": rsi_period}
        )
        self.window = window
        self.num_std = num_std
        self.rsi_period = rsi_period
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on Bollinger Bands and RSI."""
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data['Close']
        
        # Calculate Bollinger Bands
        signals['sma'] = data['Close'].rolling(window=self.window).mean()
        signals['std'] = data['Close'].rolling(window=self.window).std()
        signals['upper_band'] = signals['sma'] + (signals['std'] * self.num_std)
        signals['lower_band'] = signals['sma'] - (signals['std'] * self.num_std)
        
        # Calculate RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / loss
        signals['rsi'] = 100 - (100 / (1 + rs))
        
        # Generate signals
        signals['signal'] = 0
        
        # Buy when price is below lower band and RSI < 30 (oversold)
        buy_condition = (data['Close'] < signals['lower_band']) & (signals['rsi'] < 30)
        signals.loc[buy_condition, 'signal'] = 1
        
        # Sell when price is above upper band and RSI > 70 (overbought)
        sell_condition = (data['Close'] > signals['upper_band']) & (signals['rsi'] > 70)
        signals.loc[sell_condition, 'signal'] = -1
        
        # Generate position changes
        signals['positions'] = signals['signal'].diff()
        
        self.signals = signals
        return signals


class MomentumStrategy(Strategy):
    """Momentum strategy using MACD and RSI."""
    
    def __init__(self, fast_ema: int = 12, slow_ema: int = 26, signal_ema: int = 9, rsi_period: int = 14):
        super().__init__(
            name="Momentum Strategy", 
            parameters={
                "fast_ema": fast_ema,
                "slow_ema": slow_ema, 
                "signal_ema": signal_ema,
                "rsi_period": rsi_period
            }
        )
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.signal_ema = signal_ema
        self.rsi_period = rsi_period
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate signals based on MACD and RSI momentum."""
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data['Close']
        
        # Calculate MACD
        ema_fast = data['Close'].ewm(span=self.fast_ema).mean()
        ema_slow = data['Close'].ewm(span=self.slow_ema).mean()
        signals['macd'] = ema_fast - ema_slow
        signals['macd_signal'] = signals['macd'].ewm(span=self.signal_ema).mean()
        signals['macd_histogram'] = signals['macd'] - signals['macd_signal']
        
        # Calculate RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        rs = gain / loss
        signals['rsi'] = 100 - (100 / (1 + rs))
        
        # Generate signals
        signals['signal'] = 0
        
        # Buy when MACD crosses above signal line and RSI > 50
        macd_bullish = (signals['macd'] > signals['macd_signal']) & (signals['macd'].shift(1) <= signals['macd_signal'].shift(1))
        buy_condition = macd_bullish & (signals['rsi'] > 50)
        signals.loc[buy_condition, 'signal'] = 1
        
        # Sell when MACD crosses below signal line and RSI < 50
        macd_bearish = (signals['macd'] < signals['macd_signal']) & (signals['macd'].shift(1) >= signals['macd_signal'].shift(1))
        sell_condition = macd_bearish & (signals['rsi'] < 50)
        signals.loc[sell_condition, 'signal'] = -1
        
        # Generate position changes
        signals['positions'] = signals['signal'].diff()
        
        self.signals = signals
        return signals


class BuyAndHoldStrategy(Strategy):
    """Simple buy and hold strategy for baseline comparison."""
    
    def __init__(self):
        super().__init__(
            name="Buy and Hold",
            parameters={}
        )
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate buy and hold signals - buy once at the beginning."""
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data['Close']
        
        # Initialize signal column
        signals['signal'] = 0
        
        # Buy signal on the first valid day (after any NaN values)
        first_valid_idx = data['Close'].first_valid_index()
        if first_valid_idx is not None:
            signals.loc[first_valid_idx, 'signal'] = 1
        
        # Generate position changes
        signals['positions'] = signals['signal'].diff()
        
        self.signals = signals
        return signals
    
    def validate_parameters(self) -> bool:
        """Validate strategy parameters."""
        return True  # No parameters to validate


class StrategyManager:
    """Manages multiple strategies and their execution."""
    
    def __init__(self):
        self.strategies = {}
    
    def add_strategy(self, strategy: Strategy) -> None:
        """Add a strategy to the manager."""
        self.strategies[strategy.name] = strategy
    
    def remove_strategy(self, name: str) -> None:
        """Remove a strategy from the manager."""
        if name in self.strategies:
            del self.strategies[name]
    
    def run_all_strategies(self, data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Run all strategies and return their signals."""
        results = {}
        for name, strategy in self.strategies.items():
            try:
                signals = strategy.generate_signals(data)
                results[name] = signals
            except Exception as e:
                print(f"Error running strategy {name}: {e}")
        
        return results
    
    def get_strategy(self, name: str) -> Optional[Strategy]:
        """Get a strategy by name."""
        return self.strategies.get(name)