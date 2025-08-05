"""
Unit tests for DataManager caching functionality.
"""

import unittest
import tempfile
import shutil
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch
import sys
import os

# Add the parent directory to sys.path so we can import algotrading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from algotrading.data import DataManager, DataProvider


class MockDataProvider(DataProvider):
    """Mock data provider for testing."""
    
    def __init__(self):
        self.call_count = 0
        self.test_data = self._create_test_data()
    
    def _create_test_data(self):
        """Create sample test data."""
        dates = pd.date_range('2023-01-01', periods=100, freq='D')
        data = pd.DataFrame({
            'Open': range(100, 200),
            'High': range(105, 205),
            'Low': range(95, 195),
            'Close': range(100, 200),
            'Volume': range(1000, 1100)
        }, index=dates)
        data.index.name = 'Date'
        return data
    
    def get_data(self, symbol, start_date, end_date, interval="1d"):
        """Mock get_data implementation."""
        self.call_count += 1
        
        # Filter data based on date range
        mask = (self.test_data.index >= start_date) & (self.test_data.index <= end_date)
        filtered_data = self.test_data.loc[mask].copy()
        
        if filtered_data.empty:
            raise ValueError(f"No data found for symbol {symbol}")
        
        return filtered_data
    
    def get_multiple_data(self, symbols, start_date, end_date, interval="1d"):
        """Mock get_multiple_data implementation."""
        return self.get_data(symbols[0], start_date, end_date, interval)


class TestDataManagerCaching(unittest.TestCase):
    """Test cases for DataManager caching functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.provider = MockDataProvider()
        self.data_manager = DataManager(self.provider, cache_dir=self.temp_dir)
        
        # Test parameters
        self.symbol = "TEST"
        self.start_date = datetime(2023, 1, 1)
        self.end_date = datetime(2023, 1, 31)
        self.interval = "1d"
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_cache_directory_creation(self):
        """Test that cache directory is created on initialization."""
        self.assertTrue(Path(self.temp_dir).exists())
        self.assertTrue(Path(self.temp_dir).is_dir())
    
    def test_memory_cache_basic_functionality(self):
        """Test basic memory caching functionality."""
        # First call should hit the provider
        data1 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 1)
        
        # Second call should hit memory cache
        data2 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 1)  # No additional provider calls
        
        # Data should be identical (ignore frequency differences)
        pd.testing.assert_frame_equal(data1, data2, check_freq=False)
    
    def test_cache_disabled(self):
        """Test that caching can be disabled."""
        # Two calls with caching disabled should both hit the provider
        data1 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, 
                                          self.interval, use_cache=False)
        data2 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, 
                                          self.interval, use_cache=False)
        
        self.assertEqual(self.provider.call_count, 2)
        pd.testing.assert_frame_equal(data1, data2)
    
    def test_cache_key_uniqueness(self):
        """Test that different parameters create different cache entries."""
        # Different symbols
        data1 = self.data_manager.get_data("SYMBOL1", self.start_date, self.end_date, self.interval)
        data2 = self.data_manager.get_data("SYMBOL2", self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 2)
        
        # Different date ranges
        end_date2 = self.end_date + timedelta(days=1)
        data3 = self.data_manager.get_data(self.symbol, self.start_date, end_date2, self.interval)
        self.assertEqual(self.provider.call_count, 3)
        
        # Different intervals
        data4 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, "1h")
        self.assertEqual(self.provider.call_count, 4)


class TestDataManagerDiskCaching(unittest.TestCase):
    """Test cases for disk caching functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.provider = MockDataProvider()
        self.data_manager = DataManager(self.provider, cache_dir=self.temp_dir)
        
        # Test parameters
        self.symbol = "TEST"
        self.start_date = datetime(2023, 1, 1)
        self.end_date = datetime(2023, 1, 31)
        self.interval = "1d"
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_disk_cache_file_creation(self):
        """Test that parquet files are created on disk."""
        # Get data to trigger caching
        data = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        
        # Check that parquet file was created
        cache_files = list(Path(self.temp_dir).glob("*.parquet"))
        self.assertEqual(len(cache_files), 1)
        
        # Verify filename format
        expected_filename = f"{self.symbol}_{self.start_date.strftime('%Y%m%d')}_{self.end_date.strftime('%Y%m%d')}_{self.interval}.parquet"
        self.assertEqual(cache_files[0].name, expected_filename)
    
    def test_disk_cache_loading(self):
        """Test that data can be loaded from disk cache."""
        # First call creates cache
        data1 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 1)
        
        # Clear memory cache but keep disk cache
        self.data_manager._cache.clear()
        
        # Second call should load from disk cache
        data2 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 1)  # No additional provider calls
        
        # Data should be identical (ignore frequency differences)
        pd.testing.assert_frame_equal(data1, data2, check_freq=False)
    
    def test_new_data_manager_loads_existing_cache(self):
        """Test that a new DataManager instance can load existing disk cache."""
        # Create cache with first data manager
        data1 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        
        # Create new data manager with same cache directory
        new_provider = MockDataProvider()
        new_data_manager = DataManager(new_provider, cache_dir=self.temp_dir)
        
        # Should load from existing disk cache
        data2 = new_data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(new_provider.call_count, 0)  # No provider calls
        
        # Data should be identical (ignore frequency differences)
        pd.testing.assert_frame_equal(data1, data2, check_freq=False)
    
    def test_corrupted_cache_file_handling(self):
        """Test that corrupted cache files are handled gracefully."""
        # Create a corrupted cache file
        cache_file = self.data_manager._get_cache_filename(
            self.symbol, self.start_date, self.end_date, self.interval
        )
        cache_file.write_bytes(b"corrupted parquet data")
        
        # Should fall back to provider and recreate cache
        data = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 1)
        
        # Cache file should be recreated properly
        self.assertTrue(cache_file.exists())
        
        # Verify we can load the recreated cache
        data2 = self.data_manager.get_data(self.symbol, self.start_date, self.end_date, self.interval)
        self.assertEqual(self.provider.call_count, 1)  # Should use cache, not provider
        pd.testing.assert_frame_equal(data, data2, check_freq=False)


class TestDataManagerCacheManagement(unittest.TestCase):
    """Test cases for cache management methods."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.provider = MockDataProvider()
        self.data_manager = DataManager(self.provider, cache_dir=self.temp_dir)
        
        # Create some test cache entries
        self.symbol1 = "TEST1"
        self.symbol2 = "TEST2"
        self.start_date = datetime(2023, 1, 1)
        self.end_date = datetime(2023, 1, 31)
        self.interval = "1d"
        
        # Populate cache
        self.data_manager.get_data(self.symbol1, self.start_date, self.end_date, self.interval)
        self.data_manager.get_data(self.symbol2, self.start_date, self.end_date, self.interval)
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_clear_cache(self):
        """Test clearing both memory and disk cache."""
        # Verify cache exists
        self.assertEqual(len(self.data_manager._cache), 2)
        cache_files = list(Path(self.temp_dir).glob("*.parquet"))
        self.assertEqual(len(cache_files), 2)
        
        # Clear cache
        self.data_manager.clear_cache()
        
        # Verify cache is cleared
        self.assertEqual(len(self.data_manager._cache), 0)
        cache_files = list(Path(self.temp_dir).glob("*.parquet"))
        self.assertEqual(len(cache_files), 0)
    
    def test_clear_symbol_cache(self):
        """Test clearing cache for a specific symbol."""
        # Clear cache for symbol1 only
        self.data_manager.clear_symbol_cache(self.symbol1)
        
        # Verify symbol1 cache is cleared
        symbol1_keys = [key for key in self.data_manager._cache.keys() if key[0] == self.symbol1]
        self.assertEqual(len(symbol1_keys), 0)
        
        # Verify symbol2 cache still exists
        symbol2_keys = [key for key in self.data_manager._cache.keys() if key[0] == self.symbol2]
        self.assertEqual(len(symbol2_keys), 1)
        
        # Check disk cache
        symbol1_files = list(Path(self.temp_dir).glob(f"{self.symbol1}_*.parquet"))
        symbol2_files = list(Path(self.temp_dir).glob(f"{self.symbol2}_*.parquet"))
        self.assertEqual(len(symbol1_files), 0)
        self.assertEqual(len(symbol2_files), 1)
    
    def test_invalidate_cache_entry(self):
        """Test invalidating a specific cache entry."""
        # Invalidate specific entry
        self.data_manager.invalidate_cache_entry(
            self.symbol1, self.start_date, self.end_date, self.interval
        )
        
        # Verify specific entry is removed from memory cache
        cache_key = (self.symbol1, self.start_date, self.end_date, self.interval)
        self.assertNotIn(cache_key, self.data_manager._cache)
        
        # Verify other entry still exists
        cache_key2 = (self.symbol2, self.start_date, self.end_date, self.interval)
        self.assertIn(cache_key2, self.data_manager._cache)
        
        # Check disk cache
        cache_file1 = self.data_manager._get_cache_filename(
            self.symbol1, self.start_date, self.end_date, self.interval
        )
        cache_file2 = self.data_manager._get_cache_filename(
            self.symbol2, self.start_date, self.end_date, self.interval
        )
        self.assertFalse(cache_file1.exists())
        self.assertTrue(cache_file2.exists())
    
    def test_get_cache_size(self):
        """Test cache size reporting."""
        cache_info = self.data_manager.get_cache_size()
        
        # Verify structure
        self.assertIn('memory_entries', cache_info)
        self.assertIn('disk_files', cache_info)
        self.assertIn('disk_size_mb', cache_info)
        
        # Verify values
        self.assertEqual(cache_info['memory_entries'], 2)
        self.assertEqual(cache_info['disk_files'], 2)
        self.assertGreater(cache_info['disk_size_mb'], 0)
    
    def test_clear_old_cache(self):
        """Test clearing old cache files."""
        # Create an old cache file by modifying its timestamp
        cache_files = list(Path(self.temp_dir).glob("*.parquet"))
        if cache_files:
            old_file = cache_files[0]
            # Set modification time to 10 days ago
            old_timestamp = (datetime.now() - timedelta(days=10)).timestamp()
            os.utime(old_file, (old_timestamp, old_timestamp))
        
        # Clear cache files older than 7 days
        with patch('builtins.print'):  # Suppress print output during test
            self.data_manager.clear_old_cache(days_old=7)
        
        # Verify old file was removed
        remaining_files = list(Path(self.temp_dir).glob("*.parquet"))
        self.assertEqual(len(remaining_files), 1)  # Only one file should remain


if __name__ == '__main__':
    unittest.main()