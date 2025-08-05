"""
Performance metrics and analysis tools.
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class PerformanceMetrics:
    """Calculate and analyze trading performance metrics."""
    
    def __init__(self, 
                 portfolio_history: pd.DataFrame,
                 benchmark_data: pd.DataFrame,
                 benchmark_symbol: str = "SPY",
                 risk_free_rate: float = 0.02):
        """
        Initialize performance metrics calculator.
        
        Args:
            portfolio_history: DataFrame with portfolio value over time
            benchmark_data: DataFrame with benchmark price data
            benchmark_symbol: Symbol for benchmark comparison
            risk_free_rate: Annual risk-free rate (default 2%)
        """
        self.portfolio_history = portfolio_history
        self.benchmark_data = benchmark_data
        self.benchmark_symbol = benchmark_symbol
        self.risk_free_rate = risk_free_rate
        
        # Calculate returns
        self.portfolio_returns = self._calculate_portfolio_returns()
        self.benchmark_returns = self._calculate_benchmark_returns()
    
    def _calculate_portfolio_returns(self) -> pd.Series:
        """Calculate portfolio daily returns."""
        if 'total_value' not in self.portfolio_history.columns:
            raise ValueError("Portfolio history must contain 'total_value' column")
        
        values = self.portfolio_history['total_value']
        returns = values.pct_change().dropna()
        return returns
    
    def _calculate_benchmark_returns(self) -> pd.Series:
        """Calculate benchmark daily returns."""
        if 'Close' not in self.benchmark_data.columns:
            raise ValueError("Benchmark data must contain 'Close' column")
        
        prices = self.benchmark_data['Close']
        returns = prices.pct_change().dropna()
        return returns
    
    def total_return(self) -> float:
        """Calculate total return percentage."""
        if len(self.portfolio_history) == 0:
            return 0.0
        
        initial_value = self.portfolio_history['total_value'].iloc[0]
        final_value = self.portfolio_history['total_value'].iloc[-1]
        
        return ((final_value - initial_value) / initial_value) * 100
    
    def annualized_return(self) -> float:
        """Calculate annualized return."""
        if len(self.portfolio_history) <= 1:
            return 0.0
        
        total_days = (self.portfolio_history.index[-1] - self.portfolio_history.index[0]).days
        total_ret = self.total_return() / 100
        
        if total_days <= 0:
            return 0.0
        
        annualized = (1 + total_ret) ** (365.25 / total_days) - 1
        return annualized * 100
    
    def volatility(self, annualized: bool = True) -> float:
        """Calculate portfolio volatility."""
        if len(self.portfolio_returns) == 0:
            return 0.0
        
        vol = self.portfolio_returns.std()
        
        if annualized:
            vol *= np.sqrt(252)  # Annualize (252 trading days)
        
        return vol * 100
    
    def sharpe_ratio(self) -> float:
        """Calculate Sharpe ratio."""
        if len(self.portfolio_returns) == 0:
            return 0.0
        
        excess_returns = self.portfolio_returns - (self.risk_free_rate / 252)
        
        if excess_returns.std() == 0:
            return 0.0
        
        return (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)
    
    def sortino_ratio(self) -> float:
        """Calculate Sortino ratio (downside deviation)."""
        if len(self.portfolio_returns) == 0:
            return 0.0
        
        excess_returns = self.portfolio_returns - (self.risk_free_rate / 252)
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0
        
        return (excess_returns.mean() / downside_returns.std()) * np.sqrt(252)
    
    def max_drawdown(self) -> float:
        """Calculate maximum drawdown percentage."""
        if len(self.portfolio_history) == 0:
            return 0.0
        
        values = self.portfolio_history['total_value']
        peak = values.expanding(min_periods=1).max()
        drawdown = (values - peak) / peak
        
        return drawdown.min() * 100
    
    def calmar_ratio(self) -> float:
        """Calculate Calmar ratio (annualized return / max drawdown)."""
        max_dd = abs(self.max_drawdown())
        
        if max_dd == 0:
            return 0.0
        
        return self.annualized_return() / max_dd
    
    def beta(self) -> float:
        """Calculate portfolio beta vs benchmark."""
        if len(self.portfolio_returns) == 0 or len(self.benchmark_returns) == 0:
            return 0.0
        
        # Align returns by date
        aligned_returns = pd.DataFrame({
            'portfolio': self.portfolio_returns,
            'benchmark': self.benchmark_returns
        }).dropna()
        
        if len(aligned_returns) < 2:
            return 0.0
        
        covariance = aligned_returns['portfolio'].cov(aligned_returns['benchmark'])
        benchmark_variance = aligned_returns['benchmark'].var()
        
        if benchmark_variance == 0:
            return 0.0
        
        return covariance / benchmark_variance
    
    def alpha(self) -> float:
        """Calculate portfolio alpha vs benchmark."""
        portfolio_annual_ret = self.annualized_return() / 100
        benchmark_annual_ret = self.benchmark_returns.mean() * 252
        beta = self.beta()
        
        return (portfolio_annual_ret - self.risk_free_rate - 
                beta * (benchmark_annual_ret - self.risk_free_rate)) * 100
    
    def information_ratio(self) -> float:
        """Calculate information ratio vs benchmark."""
        if len(self.portfolio_returns) == 0 or len(self.benchmark_returns) == 0:
            return 0.0
        
        # Align returns
        aligned_returns = pd.DataFrame({
            'portfolio': self.portfolio_returns,
            'benchmark': self.benchmark_returns
        }).dropna()
        
        if len(aligned_returns) == 0:
            return 0.0
        
        active_returns = aligned_returns['portfolio'] - aligned_returns['benchmark']
        
        if active_returns.std() == 0:
            return 0.0
        
        return (active_returns.mean() / active_returns.std()) * np.sqrt(252)
    
    def win_rate(self, trades_df: Optional[pd.DataFrame] = None) -> float:
        """Calculate win rate from trades."""
        if trades_df is None or len(trades_df) == 0:
            # Calculate from daily returns
            winning_days = len(self.portfolio_returns[self.portfolio_returns > 0])
            total_days = len(self.portfolio_returns)
            return (winning_days / total_days * 100) if total_days > 0 else 0.0
        
        # Calculate from actual trades
        winning_trades = len(trades_df[trades_df['value'] > 0])
        total_trades = len(trades_df)
        
        return (winning_trades / total_trades * 100) if total_trades > 0 else 0.0
    
    def profit_factor(self, trades_df: Optional[pd.DataFrame] = None) -> float:
        """Calculate profit factor."""
        if trades_df is None or len(trades_df) == 0:
            # Calculate from daily returns
            winning_returns = self.portfolio_returns[self.portfolio_returns > 0]
            losing_returns = self.portfolio_returns[self.portfolio_returns < 0]
            
            gross_profit = winning_returns.sum()
            gross_loss = abs(losing_returns.sum())
            
            return gross_profit / gross_loss if gross_loss != 0 else float('inf')
        
        # Calculate from actual trades
        winning_trades = trades_df[trades_df['value'] > 0]['value']
        losing_trades = trades_df[trades_df['value'] < 0]['value']
        
        gross_profit = winning_trades.sum()
        gross_loss = abs(losing_trades.sum())
        
        return gross_profit / gross_loss if gross_loss != 0 else float('inf')
    
    def var_95(self) -> float:
        """Calculate 95% Value at Risk."""
        if len(self.portfolio_returns) == 0:
            return 0.0
        
        return np.percentile(self.portfolio_returns, 5) * 100
    
    def cvar_95(self) -> float:
        """Calculate 95% Conditional Value at Risk (Expected Shortfall)."""
        if len(self.portfolio_returns) == 0:
            return 0.0
        
        var_95 = self.var_95() / 100
        tail_losses = self.portfolio_returns[self.portfolio_returns <= var_95]
        
        return tail_losses.mean() * 100 if len(tail_losses) > 0 else 0.0
    
    def calculate_all_metrics(self, trades_df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """Calculate all performance metrics."""
        return {
            'total_return': self.total_return(),
            'annualized_return': self.annualized_return(),
            'volatility': self.volatility(),
            'sharpe_ratio': self.sharpe_ratio(),
            'sortino_ratio': self.sortino_ratio(),
            'max_drawdown': self.max_drawdown(),
            'calmar_ratio': self.calmar_ratio(),
            'beta': self.beta(),
            'alpha': self.alpha(),
            'information_ratio': self.information_ratio(),
            'win_rate': self.win_rate(trades_df),
            'profit_factor': self.profit_factor(trades_df),
            'var_95': self.var_95(),
            'cvar_95': self.cvar_95()
        }
    
    def plot_performance(self, figsize: Tuple[int, int] = (15, 10)) -> None:
        """Plot comprehensive performance analysis."""
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Portfolio value over time
        axes[0, 0].plot(self.portfolio_history.index, self.portfolio_history['total_value'])
        axes[0, 0].set_title('Portfolio Value Over Time')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].grid(True)
        
        # Daily returns distribution
        axes[0, 1].hist(self.portfolio_returns * 100, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Daily Returns Distribution')
        axes[0, 1].set_xlabel('Daily Return (%)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True)
        
        # Drawdown
        values = self.portfolio_history['total_value']
        peak = values.expanding(min_periods=1).max()
        drawdown = (values - peak) / peak * 100
        
        axes[1, 0].fill_between(drawdown.index, drawdown, 0, alpha=0.7, color='red')
        axes[1, 0].set_title('Drawdown Over Time')
        axes[1, 0].set_ylabel('Drawdown (%)')
        axes[1, 0].grid(True)
        
        # Rolling Sharpe ratio
        rolling_sharpe = self.portfolio_returns.rolling(window=60).apply(
            lambda x: (x.mean() / x.std()) * np.sqrt(252) if x.std() != 0 else 0
        )
        
        axes[1, 1].plot(rolling_sharpe.index, rolling_sharpe)
        axes[1, 1].set_title('60-Day Rolling Sharpe Ratio')
        axes[1, 1].set_ylabel('Sharpe Ratio')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def generate_report(self, trades_df: Optional[pd.DataFrame] = None) -> str:
        """Generate a comprehensive performance report."""
        metrics = self.calculate_all_metrics(trades_df)
        
        report = f"""
PERFORMANCE REPORT
==================

RETURNS
-------
Total Return:              {metrics['total_return']:.2f}%
Annualized Return:         {metrics['annualized_return']:.2f}%
Volatility (Annualized):   {metrics['volatility']:.2f}%

RISK METRICS
------------
Maximum Drawdown:          {metrics['max_drawdown']:.2f}%
Sharpe Ratio:              {metrics['sharpe_ratio']:.2f}
Sortino Ratio:             {metrics['sortino_ratio']:.2f}
Calmar Ratio:              {metrics['calmar_ratio']:.2f}

BENCHMARK COMPARISON
-------------------
Beta:                      {metrics['beta']:.2f}
Alpha:                     {metrics['alpha']:.2f}%
Information Ratio:         {metrics['information_ratio']:.2f}

TRADING METRICS
---------------
Win Rate:                  {metrics['win_rate']:.2f}%
Profit Factor:             {metrics['profit_factor']:.2f}

RISK MEASURES
-------------
VaR (95%):                 {metrics['var_95']:.2f}%
CVaR (95%):                {metrics['cvar_95']:.2f}%
        """
        
        return report