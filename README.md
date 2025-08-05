# Algorithmic Trading Framework

A modular and extensible Python framework for developing, backtesting, and analyzing algorithmic trading strategies.

## Features

- **Modular Architecture**: Clean separation of data, strategies, backtesting, and analysis
- **Multiple Data Sources**: Support for Yahoo Finance with extensible data provider interface
- **Built-in Strategies**: Moving average, mean reversion, and momentum strategies
- **Comprehensive Backtesting**: Full backtesting engine with commission and slippage
- **Performance Analysis**: Extensive performance metrics and risk analysis
- **Portfolio Management**: Complete portfolio and position tracking
- **Technical Indicators**: Common technical indicators included

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd algotrading
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

```python
from datetime import datetime, timedelta
from algotrading import (
    YahooDataProvider, 
    DataManager,
    MovingAverageStrategy, 
    BacktestEngine
)

# Setup data provider
data_provider = YahooDataProvider()
data_manager = DataManager(data_provider)

# Fetch data
end_date = datetime.now()
start_date = end_date - timedelta(days=365)
data = data_manager.get_data("AAPL", start_date, end_date)

# Add technical indicators
data = data_manager.add_technical_indicators(data)

# Create strategy
strategy = MovingAverageStrategy(fast_period=20, slow_period=50)

# Run backtest
backtest_engine = BacktestEngine(initial_cash=100000)
results = backtest_engine.run_backtest(strategy, data, "AAPL")

# View results
print(f"Total Return: {results['total_return']:.2f}%")
print(f"Sharpe Ratio: {results['metrics']['sharpe_ratio']:.2f}")
```

## Project Structure

```
algotrading/
├── __init__.py          # Main package exports
├── data.py              # Data providers and management
├── strategy.py          # Strategy base class and implementations
├── backtest.py          # Backtesting engine
├── portfolio.py         # Portfolio and position management
└── metrics.py           # Performance metrics and analysis

examples/
└── basic_example.py     # Complete usage example
```

## Core Components

### Data Management
- `DataProvider`: Abstract base for data sources
- `YahooDataProvider`: Yahoo Finance implementation
- `DataManager`: Handles caching and technical indicators

### Strategies
- `Strategy`: Abstract base class for all strategies
- `MovingAverageStrategy`: Simple moving average crossover
- `MeanReversionStrategy`: Bollinger Bands mean reversion
- `MomentumStrategy`: MACD and RSI momentum

### Backtesting
- `BacktestEngine`: Main backtesting engine
- Supports commission, slippage, and position sizing
- Walk-forward analysis capabilities

### Portfolio Management
- `Portfolio`: Tracks cash, positions, and trades
- `Position`: Individual position tracking
- Complete trade history and portfolio snapshots

### Performance Analysis
- Comprehensive performance metrics
- Risk analysis (VaR, CVaR, drawdowns)
- Benchmark comparison (alpha, beta, information ratio)
- Visualization tools

## Example Usage

See `examples/basic_example.py` for a complete example that:
1. Fetches historical data for Apple (AAPL)
2. Tests multiple strategies
3. Compares performance metrics
4. Generates visualization plots

Run the example:
```bash
python examples/basic_example.py
```

## Creating Custom Strategies

```python
from algotrading.strategy import Strategy
import pandas as pd
import numpy as np

class MyCustomStrategy(Strategy):
    def __init__(self, parameter1=10, parameter2=0.02):
        super().__init__(
            name="My Custom Strategy",
            parameters={"param1": parameter1, "param2": parameter2}
        )
        self.param1 = parameter1
        self.param2 = parameter2
    
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        signals = pd.DataFrame(index=data.index)
        signals['price'] = data['Close']
        
        # Your strategy logic here
        signals['signal'] = 0  # 1=buy, -1=sell, 0=hold
        
        # Example: Simple logic
        signals['indicator'] = data['Close'].rolling(self.param1).mean()
        signals.loc[data['Close'] > signals['indicator'], 'signal'] = 1
        signals.loc[data['Close'] < signals['indicator'], 'signal'] = -1
        
        signals['positions'] = signals['signal'].diff()
        
        self.signals = signals
        return signals
```

## Performance Metrics

The framework calculates comprehensive performance metrics:

- **Returns**: Total return, annualized return
- **Risk**: Volatility, Sharpe ratio, Sortino ratio, Calmar ratio
- **Drawdowns**: Maximum drawdown, drawdown duration
- **Benchmark**: Alpha, beta, information ratio
- **Trading**: Win rate, profit factor, number of trades
- **Risk Measures**: VaR, CVaR

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License.