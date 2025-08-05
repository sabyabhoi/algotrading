"""
Basic example of using the algorithmic trading framework.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
import pandas as pd
import matplotlib.pyplot as plt

from algotrading import (
    YahooDataProvider, 
    DataManager,
    MovingAverageStrategy, 
    MeanReversionStrategy,
    BacktestEngine
)


def main():
    """Run basic example backtest."""
    
    # Setup data provider
    data_provider = YahooDataProvider()
    data_manager = DataManager(data_provider)
    
    # Define date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * 2)  # 2 years of data
    
    # Fetch data for Apple stock
    symbol = "AAPL"
    print(f"Fetching data for {symbol}...")
    
    try:
        data = data_manager.get_data(symbol, start_date, end_date)
        print(f"Downloaded {len(data)} days of data")
        
        # Add technical indicators
        data = data_manager.add_technical_indicators(data)
        print("Added technical indicators")
        
        # Create strategies
        ma_strategy = MovingAverageStrategy(fast_period=20, slow_period=50)
        mr_strategy = MeanReversionStrategy(window=20, num_std=2.0)
        
        # Setup backtesting engine
        backtest_engine = BacktestEngine(
            initial_cash=100000,
            commission=0.001,  # 0.1% commission
            slippage=0.0005    # 0.05% slippage
        )
        
        print("\nRunning backtests...")
        
        # Run backtests
        ma_results = backtest_engine.run_backtest(ma_strategy, data, symbol)
        mr_results = backtest_engine.run_backtest(mr_strategy, data, symbol)
        
        # Print results
        print("\n" + "="*50)
        print("MOVING AVERAGE STRATEGY RESULTS")
        print("="*50)
        print(f"Total Return: {ma_results['total_return']:.2f}%")
        print(f"Final Value: ${ma_results['final_value']:,.2f}")
        print(f"Number of Trades: {len(ma_results['trades'])}")
        
        metrics = ma_results['metrics']
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"Max Drawdown: {metrics['max_drawdown']:.2f}%")
        print(f"Win Rate: {metrics['win_rate']:.2f}%")
        
        print("\n" + "="*50)
        print("MEAN REVERSION STRATEGY RESULTS")
        print("="*50)
        print(f"Total Return: {mr_results['total_return']:.2f}%")
        print(f"Final Value: ${mr_results['final_value']:,.2f}")
        print(f"Number of Trades: {len(mr_results['trades'])}")
        
        metrics = mr_results['metrics']
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        print(f"Max Drawdown: {metrics['max_drawdown']:.2f}%")
        print(f"Win Rate: {metrics['win_rate']:.2f}%")
        
        # Compare strategies
        print("\n" + "="*50)
        print("STRATEGY COMPARISON")
        print("="*50)
        
        comparison = backtest_engine.compare_strategies(
            [ma_strategy, mr_strategy], data, symbol
        )
        print(comparison.to_string(index=False))
        
        # Plot results
        plot_results(ma_results, mr_results, data, symbol)
        
    except Exception as e:
        print(f"Error: {e}")


def plot_results(ma_results, mr_results, data, symbol):
    """Plot comparison of strategy results."""
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # Plot 1: Price and signals
    axes[0].plot(data.index, data['Close'], label='Price', alpha=0.7)
    
    # MA strategy signals
    ma_signals = ma_results['signals']
    buy_signals = ma_signals[ma_signals['positions'] == 2]
    sell_signals = ma_signals[ma_signals['positions'] == -2]
    
    axes[0].scatter(buy_signals.index, data.loc[buy_signals.index, 'Close'], 
                   color='green', marker='^', s=100, label='MA Buy')
    axes[0].scatter(sell_signals.index, data.loc[sell_signals.index, 'Close'], 
                   color='red', marker='v', s=100, label='MA Sell')
    
    axes[0].set_title(f'{symbol} Price and Trading Signals')
    axes[0].set_ylabel('Price ($)')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot 2: Portfolio values
    ma_portfolio = ma_results['portfolio_history']
    mr_portfolio = mr_results['portfolio_history']
    
    axes[1].plot(ma_portfolio.index, ma_portfolio['total_value'], 
                label='Moving Average Strategy', linewidth=2)
    axes[1].plot(mr_portfolio.index, mr_portfolio['total_value'], 
                label='Mean Reversion Strategy', linewidth=2)
    
    # Buy and hold benchmark
    initial_cash = ma_results['initial_cash']
    initial_price = data['Close'].iloc[0]
    shares = initial_cash / initial_price
    benchmark_value = data['Close'] * shares
    
    axes[1].plot(data.index, benchmark_value, 
                label='Buy & Hold', linestyle='--', alpha=0.7)
    
    axes[1].set_title('Portfolio Value Comparison')
    axes[1].set_ylabel('Portfolio Value ($)')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot 3: Drawdowns
    ma_values = ma_portfolio['total_value']
    ma_peak = ma_values.expanding(min_periods=1).max()
    ma_drawdown = (ma_values - ma_peak) / ma_peak * 100
    
    mr_values = mr_portfolio['total_value']
    mr_peak = mr_values.expanding(min_periods=1).max()
    mr_drawdown = (mr_values - mr_peak) / mr_peak * 100
    
    axes[2].fill_between(ma_drawdown.index, ma_drawdown, 0, 
                        alpha=0.5, color='blue', label='MA Strategy')
    axes[2].fill_between(mr_drawdown.index, mr_drawdown, 0, 
                        alpha=0.5, color='red', label='MR Strategy')
    
    axes[2].set_title('Drawdown Comparison')
    axes[2].set_ylabel('Drawdown (%)')
    axes[2].set_xlabel('Date')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()