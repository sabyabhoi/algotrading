"""
Data providers for fetching and managing market data.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Union
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf


class DataProvider(ABC):
    """Abstract base class for data providers."""
    
    @abstractmethod
    def get_data(self, 
                 symbol: str, 
                 start_date: datetime, 
                 end_date: datetime,
                 interval: str = "1d") -> pd.DataFrame:
        """Fetch historical data for a symbol."""
        pass
    
    @abstractmethod
    def get_multiple_data(self,
                         symbols: List[str],
                         start_date: datetime,
                         end_date: datetime,
                         interval: str = "1d") -> pd.DataFrame:
        """Fetch historical data for multiple symbols."""
        pass


class YahooDataProvider(DataProvider):
    """Yahoo Finance data provider using yfinance."""
    
    def get_data(self, 
                 symbol: str, 
                 start_date: datetime, 
                 end_date: datetime,
                 interval: str = "1d") -> pd.DataFrame:
        """
        Fetch historical data for a single symbol from Yahoo Finance.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL', 'GOOGL')
            start_date: Start date for data
            end_date: End date for data
            interval: Data interval ('1d', '1h', '5m', etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        ticker = yf.Ticker(symbol)
        data = ticker.history(start=start_date, end=end_date, interval=interval)
        
        if data.empty:
            raise ValueError(f"No data found for symbol {symbol}")
            
        data.index.name = 'Date'
        return data
    
    def get_multiple_data(self,
                         symbols: List[str],
                         start_date: datetime,
                         end_date: datetime,
                         interval: str = "1d") -> pd.DataFrame:
        """
        Fetch historical data for multiple symbols.
        
        Args:
            symbols: List of stock symbols
            start_date: Start date for data
            end_date: End date for data
            interval: Data interval
            
        Returns:
            DataFrame with MultiIndex columns (symbol, OHLCV)
        """
        data = yf.download(symbols, start=start_date, end=end_date, interval=interval)
        
        if data.empty:
            raise ValueError(f"No data found for symbols {symbols}")
            
        return data


class DataManager:
    """Manages data caching and preprocessing."""
    
    def __init__(self, provider: DataProvider):
        self.provider = provider
        self._cache = {}
    
    def get_data(self,
                 symbol: str,
                 start_date: datetime,
                 end_date: datetime,
                 interval: str = "1d",
                 use_cache: bool = True) -> pd.DataFrame:
        """Get data with optional caching."""
        
        cache_key = (symbol, start_date, end_date, interval)
        
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key].copy()
        
        data = self.provider.get_data(symbol, start_date, end_date, interval)
        
        if use_cache:
            self._cache[cache_key] = data.copy()
        
        return data
    
    def add_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add common technical indicators to the data."""
        df = data.copy()
        
        # Simple Moving Averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # Exponential Moving Averages
        df['EMA_12'] = df['Close'].ewm(span=12).mean()
        df['EMA_26'] = df['Close'].ewm(span=26).mean()
        
        # MACD
        df['MACD'] = df['EMA_12'] - df['EMA_26']
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        
        return df
    
    def clear_cache(self):
        """Clear the data cache."""
        self._cache.clear()