"""
Backtesting engine for trading strategies.
"""

from typing import Dict, List, Optional, Union
from datetime import datetime
import pandas as pd
import numpy as np
from .strategy import Strategy, Signal
from .portfolio import Portfolio, Position
from .data import DataProvider
from .metrics import PerformanceMetrics


class BacktestEngine:
    """Main backtesting engine."""
    
    def __init__(self, 
                 initial_cash: float = 100000.0,
                 commission: float = 0.001,
                 slippage: float = 0.0005):
        """
        Initialize backtesting engine.
        
        Args:
            initial_cash: Starting cash amount
            commission: Commission as percentage of trade value (0.001 = 0.1%)
            slippage: Price slippage as percentage (0.0005 = 0.05%)
        """
        self.initial_cash = initial_cash
        self.commission = commission
        self.slippage = slippage
        self.portfolio = Portfolio(initial_cash)
        self.results = {}
        
    def run_backtest(self,
                     strategy: Strategy,
                     data: pd.DataFrame,
                     symbol: str,
                     position_size: float = 0.1,
                     rebalance_freq: str = 'D') -> Dict:
        """
        Run backtest for a strategy.
        
        Args:
            strategy: Trading strategy to test
            data: Historical price data
            symbol: Symbol being traded
            position_size: Position size as fraction of portfolio (0.1 = 10%)
            rebalance_freq: Rebalancing frequency ('D', 'W', 'M')
            
        Returns:
            Backtest results dictionary
        """
        # Reset portfolio
        self.portfolio.reset(self.initial_cash)
        
        # Generate signals
        signals = strategy.generate_signals(data)
        
        # Track position
        current_position = 0
        
        # Iterate through each trading day
        for date, row in data.iterrows():
            current_price = row['Close']
            
            # Update position prices
            if symbol in self.portfolio.positions:
                self.portfolio.update_position_price(symbol, current_price)
            
            # Check for signal on this date
            if date in signals.index:
                signal_value = signals.loc[date, 'signal']
                signal = Signal(signal_value)
                
                # Calculate target position
                target_position = 0
                if signal == Signal.BUY:
                    target_position = 1
                elif signal == Signal.SELL:
                    target_position = -1
                
                # Calculate position change needed
                position_change = target_position - current_position
                
                if position_change != 0:
                    # Calculate trade size
                    portfolio_value = self.portfolio.total_value
                    position_value = portfolio_value * position_size
                    shares_to_trade = int(position_value / current_price * position_change)
                    
                    if shares_to_trade != 0:
                        # Apply slippage
                        if shares_to_trade > 0:  # Buying
                            execution_price = current_price * (1 + self.slippage)
                        else:  # Selling
                            execution_price = current_price * (1 - self.slippage)
                        
                        # Execute trade
                        if self._can_execute_trade(shares_to_trade, execution_price, symbol):
                            self.portfolio.execute_market_order(
                                symbol, shares_to_trade, execution_price, date
                            )
                            
                            # Apply commission
                            commission_cost = abs(shares_to_trade * execution_price * self.commission)
                            self.portfolio.cash -= commission_cost
                            
                            current_position = target_position
            
            # Record portfolio state
            self.portfolio.record_portfolio_state(date)
        
        # Calculate performance metrics
        portfolio_history = self.portfolio.get_portfolio_history_df()
        metrics = PerformanceMetrics(portfolio_history, data[['Close']], symbol)
        
        # Compile results
        results = {
            'strategy_name': strategy.name,
            'symbol': symbol,
            'start_date': data.index[0],
            'end_date': data.index[-1],
            'initial_cash': self.initial_cash,
            'final_value': self.portfolio.total_value,
            'total_return': self.portfolio.total_return,
            'metrics': metrics.calculate_all_metrics(),
            'portfolio_history': portfolio_history,
            'trades': self.portfolio.get_trades_df(),
            'signals': signals,
            'portfolio_summary': self.portfolio.get_portfolio_summary()
        }
        
        self.results[f"{strategy.name}_{symbol}"] = results
        return results
    
    def _can_execute_trade(self, shares: int, price: float, symbol: str) -> bool:
        """Check if trade can be executed."""
        if shares > 0:  # Buying
            cost = shares * price
            commission = cost * self.commission
            return (cost + commission) <= self.portfolio.cash
        else:  # Selling
            position = self.portfolio.get_position(symbol)
            return position and position.quantity >= abs(shares)
    
    def compare_strategies(self, 
                          strategies: List[Strategy],
                          data: pd.DataFrame,
                          symbol: str) -> pd.DataFrame:
        """
        Compare multiple strategies.
        
        Args:
            strategies: List of strategies to compare
            data: Historical price data
            symbol: Symbol being traded
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_results = []
        
        for strategy in strategies:
            results = self.run_backtest(strategy, data, symbol)
            metrics = results['metrics']
            
            comparison_results.append({
                'Strategy': strategy.name,
                'Total Return (%)': results['total_return'],
                'Sharpe Ratio': metrics['sharpe_ratio'],
                'Max Drawdown (%)': metrics['max_drawdown'],
                'Win Rate (%)': metrics['win_rate'],
                'Profit Factor': metrics['profit_factor'],
                'Total Trades': len(results['trades']),
                'Final Value': results['final_value']
            })
        
        return pd.DataFrame(comparison_results)
    
    def run_walk_forward_analysis(self,
                                 strategy: Strategy,
                                 data: pd.DataFrame,
                                 symbol: str,
                                 train_size: int = 252,
                                 test_size: int = 63) -> Dict:
        """
        Run walk-forward analysis.
        
        Args:
            strategy: Strategy to test
            data: Historical data
            symbol: Symbol being traded
            train_size: Training period in days
            test_size: Testing period in days
            
        Returns:
            Walk-forward analysis results
        """
        results = []
        start_idx = train_size
        
        while start_idx + test_size < len(data):
            # Split data
            train_data = data.iloc[start_idx - train_size:start_idx]
            test_data = data.iloc[start_idx:start_idx + test_size]
            
            # Run backtest on test period
            test_results = self.run_backtest(strategy, test_data, symbol)
            
            results.append({
                'period_start': test_data.index[0],
                'period_end': test_data.index[-1],
                'return': test_results['total_return'],
                'sharpe': test_results['metrics']['sharpe_ratio'],
                'max_drawdown': test_results['metrics']['max_drawdown']
            })
            
            start_idx += test_size
        
        return {
            'periods': results,
            'summary': pd.DataFrame(results)
        }
    
    def get_results(self, strategy_name: str = None) -> Dict:
        """Get backtest results."""
        if strategy_name:
            return {k: v for k, v in self.results.items() if strategy_name in k}
        return self.results
    
    def export_strategy_returns_csv(self, results: Dict, filename: str, include_trades: bool = True):
        """
        Export strategy returns to CSV file.
        
        Args:
            results: Backtest results from run_backtest
            filename: Output filename
            include_trades: Whether to include trade details
        """
        import os
        from pathlib import Path
        
        # Create output directory if it doesn't exist
        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        filepath = output_dir / filename
        
        # Extract portfolio history
        portfolio_history = results['portfolio_history'].copy()
        
        # Calculate additional metrics
        portfolio_history['daily_return'] = portfolio_history['total_value'].pct_change()
        portfolio_history['cumulative_return'] = (portfolio_history['total_value'] / results['initial_cash'] - 1) * 100
        
        # Calculate rolling metrics
        portfolio_history['rolling_sharpe_30d'] = (
            portfolio_history['daily_return'].rolling(window=30).mean() / 
            portfolio_history['daily_return'].rolling(window=30).std() * (252 ** 0.5)
        )
        
        # Calculate drawdown
        peak = portfolio_history['total_value'].expanding().max()
        portfolio_history['drawdown'] = (portfolio_history['total_value'] - peak) / peak * 100
        
        # Export portfolio history
        portfolio_history.to_csv(filepath)
        print(f"Strategy returns exported to {filepath}")
        
        # Export trades if requested
        if include_trades and len(results['trades']) > 0:
            trades_df = pd.DataFrame(results['trades'])
            trades_filepath = output_dir / filename.replace('.csv', '_trades.csv')
            trades_df.to_csv(trades_filepath, index=False)
            print(f"Trade details exported to {trades_filepath}")
        
        return filepath
    
    def export_strategy_comparison_csv(self, strategies: List[Strategy], data: pd.DataFrame, 
                                     symbol: str, filename: str = "strategy_comparison.csv"):
        """
        Export comparison of multiple strategies to CSV.
        
        Args:
            strategies: List of strategies to compare
            data: Historical price data
            symbol: Symbol being traded
            filename: Output filename
        """
        from pathlib import Path
        
        # Create output directory
        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        
        # Run backtests for all strategies
        strategy_results = {}
        portfolio_comparison = pd.DataFrame(index=data.index)
        
        for strategy in strategies:
            results = self.run_backtest(strategy, data, symbol)
            strategy_results[strategy.name] = results
            
            # Add portfolio values to comparison
            portfolio_history = results['portfolio_history']
            portfolio_comparison[f"{strategy.name}_value"] = portfolio_history['total_value']
            portfolio_comparison[f"{strategy.name}_return"] = (
                portfolio_history['total_value'] / results['initial_cash'] - 1
            ) * 100
        
        # Export combined portfolio comparison
        comparison_filepath = output_dir / filename
        portfolio_comparison.to_csv(comparison_filepath)
        print(f"Strategy comparison exported to {comparison_filepath}")
        
        # Create summary metrics
        summary_data = []
        for strategy_name, results in strategy_results.items():
            metrics = results['metrics']
            summary_data.append({
                'Strategy': strategy_name,
                'Total Return (%)': results['total_return'],
                'Final Value ($)': results['final_value'],
                'Sharpe Ratio': metrics['sharpe_ratio'],
                'Max Drawdown (%)': metrics['max_drawdown'],
                'Win Rate (%)': metrics['win_rate'],
                'Profit Factor': metrics['profit_factor'],
                'Total Trades': len(results['trades']),
                'Avg Trade Return (%)': metrics.get('avg_trade_return', 0),
                'Volatility (%)': metrics.get('volatility', 0)
            })
        
        # Export summary
        summary_df = pd.DataFrame(summary_data)
        summary_filepath = output_dir / filename.replace('.csv', '_summary.csv')
        summary_df.to_csv(summary_filepath, index=False)
        print(f"Strategy summary exported to {summary_filepath}")
        
        return comparison_filepath, summary_filepath