"""
Data providers for fetching and managing market data.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Union
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf
import os
import hashlib
from pathlib import Path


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
    
    def __init__(self, provider: DataProvider, cache_dir: str = ".cache/data"):
        self.provider = provider
        self._cache = {}  # In-memory cache for faster access
        self.cache_dir = Path(cache_dir)
        self._ensure_cache_dir()
    
    def get_data(self,
                 symbol: str,
                 start_date: datetime,
                 end_date: datetime,
                 interval: str = "1d",
                 use_cache: bool = True) -> pd.DataFrame:
        """Get data with optional caching (memory and disk)."""
        
        cache_key = (symbol, start_date, end_date, interval)
        
        # Check in-memory cache first (fastest)
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key].copy()
        
        # Check disk cache second (faster than network)
        if use_cache:
            disk_data = self._load_from_disk_cache(symbol, start_date, end_date, interval)
            if disk_data is not None:
                # Load into memory cache for next time
                self._cache[cache_key] = disk_data.copy()
                return disk_data.copy()
        
        # Fetch from provider (slowest)
        data = self.provider.get_data(symbol, start_date, end_date, interval)
        
        # Save to both caches
        if use_cache:
            self._cache[cache_key] = data.copy()
            self._save_to_disk_cache(data, symbol, start_date, end_date, interval)
        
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
    
    def _ensure_cache_dir(self):
        """Ensure cache directory exists."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_cache_filename(self, symbol: str, start_date: datetime, end_date: datetime, interval: str) -> Path:
        """Generate cache filename for given parameters."""
        # Create a hash of the parameters for a clean filename
        params_str = f"{symbol}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}_{interval}"
        # Replace any problematic characters
        safe_params = params_str.replace(":", "_").replace("/", "_")
        return self.cache_dir / f"{safe_params}.parquet"
    
    def _load_from_disk_cache(self, symbol: str, start_date: datetime, end_date: datetime, interval: str) -> Optional[pd.DataFrame]:
        """Load data from disk cache if available."""
        cache_file = self._get_cache_filename(symbol, start_date, end_date, interval)
        
        if cache_file.exists():
            try:
                data = pd.read_parquet(cache_file)
                # Ensure the index is datetime
                if not isinstance(data.index, pd.DatetimeIndex):
                    data.index = pd.to_datetime(data.index)
                # Reset frequency to match original data format
                if hasattr(data.index, 'freq') and data.index.freq is None:
                    data.index.freq = pd.infer_freq(data.index)
                return data
            except Exception as e:
                print(f"Warning: Failed to load cache file {cache_file}: {e}")
                # Remove corrupted cache file
                try:
                    cache_file.unlink()
                except:
                    pass
        return None
    
    def _save_to_disk_cache(self, data: pd.DataFrame, symbol: str, start_date: datetime, end_date: datetime, interval: str):
        """Save data to disk cache."""
        cache_file = self._get_cache_filename(symbol, start_date, end_date, interval)
        
        try:
            # Ensure index name is set for proper parquet serialization
            if data.index.name is None:
                data.index.name = 'Date'
            data.to_parquet(cache_file)
        except Exception as e:
            print(f"Warning: Failed to save cache file {cache_file}: {e}")
    
    def clear_cache(self):
        """Clear both in-memory and disk cache."""
        # Clear in-memory cache
        self._cache.clear()
        
        # Clear disk cache
        try:
            for cache_file in self.cache_dir.glob("*.parquet"):
                cache_file.unlink()
        except Exception as e:
            print(f"Warning: Failed to clear disk cache: {e}")
    
    def get_cache_size(self) -> dict:
        """Get cache size information."""
        memory_size = len(self._cache)
        
        disk_files = list(self.cache_dir.glob("*.parquet"))
        disk_size = sum(f.stat().st_size for f in disk_files) / (1024 * 1024)  # MB
        
        return {
            "memory_entries": memory_size,
            "disk_files": len(disk_files),
            "disk_size_mb": round(disk_size, 2)
        }
    
    def clear_symbol_cache(self, symbol: str):
        """Clear cache for a specific symbol."""
        # Clear from memory cache
        keys_to_remove = [key for key in self._cache.keys() if key[0] == symbol]
        for key in keys_to_remove:
            del self._cache[key]
        
        # Clear from disk cache
        try:
            for cache_file in self.cache_dir.glob(f"{symbol}_*.parquet"):
                cache_file.unlink()
        except Exception as e:
            print(f"Warning: Failed to clear symbol cache for {symbol}: {e}")
    
    def clear_old_cache(self, days_old: int = 7):
        """Clear cache files older than specified days."""
        from datetime import datetime, timedelta
        
        cutoff_time = datetime.now() - timedelta(days=days_old)
        
        try:
            for cache_file in self.cache_dir.glob("*.parquet"):
                if cache_file.stat().st_mtime < cutoff_time.timestamp():
                    cache_file.unlink()
                    print(f"Removed old cache file: {cache_file.name}")
        except Exception as e:
            print(f"Warning: Failed to clear old cache files: {e}")
    
    def invalidate_cache_entry(self, symbol: str, start_date: datetime, end_date: datetime, interval: str = "1d"):
        """Invalidate a specific cache entry."""
        cache_key = (symbol, start_date, end_date, interval)
        
        # Remove from memory cache
        if cache_key in self._cache:
            del self._cache[cache_key]
        
        # Remove from disk cache
        cache_file = self._get_cache_filename(symbol, start_date, end_date, interval)
        try:
            if cache_file.exists():
                cache_file.unlink()
        except Exception as e:
            print(f"Warning: Failed to invalidate cache entry: {e}")