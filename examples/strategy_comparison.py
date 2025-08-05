"""
Strategy comparison example including Buy and Hold baseline.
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
    BuyAndHoldStrategy,
    BacktestEngine
)


def main():
    """Run strategy comparison with Buy and Hold baseline."""
    
    # Setup data provider
    data_provider = YahooDataProvider()
    data_manager = DataManager(data_provider)
    
    # Define date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)  # 1 year of data
    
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
        strategies = [
            BuyAndHoldStrategy(),
            MovingAverageStrategy(fast_period=20, slow_period=50),
            MeanReversionStrategy(window=20, num_std=2.0)
        ]
        
        # Setup backtesting engine
        backtest_engine = BacktestEngine(
            initial_cash=100000,
            commission=0.001,  # 0.1% commission
            slippage=0.0005    # 0.05% slippage
        )
        
        print("\nRunning backtests...")
        
        # Run backtests for all strategies
        results = {}
        for strategy in strategies:
            print(f"Testing {strategy.name}...")
            strategy_results = backtest_engine.run_backtest(strategy, data, symbol)
            results[strategy.name] = strategy_results
        
        # Print results comparison
        print("\n" + "="*80)
        print("STRATEGY COMPARISON RESULTS")
        print("="*80)
        
        comparison_data = []
        for strategy_name, result in results.items():
            metrics = result['metrics']
            comparison_data.append({
                'Strategy': strategy_name,
                'Total Return (%)': f"{result['total_return']:.2f}",
                'Final Value ($)': f"{result['final_value']:,.2f}",
                'Sharpe Ratio': f"{metrics['sharpe_ratio']:.2f}",
                'Max Drawdown (%)': f"{metrics['max_drawdown']:.2f}",
                'Win Rate (%)': f"{metrics['win_rate']:.2f}",
                'Total Trades': len(result['trades'])
            })
        
        # Create comparison DataFrame and print
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # Export results to CSV
        print(f"\nExporting results to CSV files...")
        
        # Export individual strategy returns
        for strategy_name, result in results.items():
            filename = f"{symbol}_{strategy_name.replace(' ', '_').lower()}_returns.csv"
            backtest_engine.export_strategy_returns_csv(result, filename)
        
        # Export strategy comparison
        comparison_file, summary_file = backtest_engine.export_strategy_comparison_csv(
            strategies, data, symbol, f"{symbol}_strategy_comparison.csv"
        )
        
        # Plot comparison
        plot_strategy_comparison(results, data, symbol)
        
        print(f"\n\nKey Insights:")
        print(f"- Buy and Hold provides a simple baseline for comparison")
        print(f"- Active strategies may outperform or underperform depending on market conditions")
        print(f"- Consider transaction costs and complexity when choosing strategies")
        print(f"- CSV files generated in 'results/' directory for further analysis")
        
    except Exception as e:
        print(f"Error: {e}")


def plot_strategy_comparison(results, data, symbol):
    """Plot comparison of all strategy results."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Strategy Comparison for {symbol}', fontsize=16)
    
    # Plot 1: Portfolio values over time
    ax1 = axes[0, 0]
    for strategy_name, result in results.items():
        portfolio = result['portfolio_history']
        ax1.plot(portfolio.index, portfolio['total_value'], 
                label=strategy_name, linewidth=2)
    
    ax1.set_title('Portfolio Value Over Time')
    ax1.set_ylabel('Portfolio Value ($)')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: Cumulative returns
    ax2 = axes[0, 1]
    for strategy_name, result in results.items():
        portfolio = result['portfolio_history']
        initial_value = result['initial_cash']
        cumulative_returns = (portfolio['total_value'] / initial_value - 1) * 100
        ax2.plot(portfolio.index, cumulative_returns, 
                label=strategy_name, linewidth=2)
    
    ax2.set_title('Cumulative Returns (%)')
    ax2.set_ylabel('Return (%)')
    ax2.legend()
    ax2.grid(True)
    
    # Plot 3: Drawdowns
    ax3 = axes[1, 0]
    for strategy_name, result in results.items():
        portfolio = result['portfolio_history']
        values = portfolio['total_value']
        peak = values.expanding(min_periods=1).max()
        drawdown = (values - peak) / peak * 100
        ax3.fill_between(drawdown.index, drawdown, 0, alpha=0.3, label=strategy_name)
    
    ax3.set_title('Drawdown Comparison')
    ax3.set_ylabel('Drawdown (%)')
    ax3.set_xlabel('Date')
    ax3.legend()
    ax3.grid(True)
    
    # Plot 4: Risk-Return scatter
    ax4 = axes[1, 1]
    returns = []
    volatilities = []
    strategy_names = []
    
    for strategy_name, result in results.items():
        metrics = result['metrics']
        returns.append(result['total_return'])
        
        # Calculate volatility from portfolio values
        portfolio = result['portfolio_history']
        daily_returns = portfolio['total_value'].pct_change().dropna()
        volatility = daily_returns.std() * (252 ** 0.5) * 100  # Annualized
        volatilities.append(volatility)
        strategy_names.append(strategy_name)
    
    scatter = ax4.scatter(volatilities, returns, s=100, alpha=0.7)
    
    # Add strategy labels
    for i, name in enumerate(strategy_names):
        ax4.annotate(name, (volatilities[i], returns[i]), 
                    xytext=(5, 5), textcoords='offset points')
    
    ax4.set_title('Risk-Return Profile')
    ax4.set_xlabel('Volatility (% annualized)')
    ax4.set_ylabel('Total Return (%)')
    ax4.grid(True)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()