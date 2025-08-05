"""
Portfolio and position management.
"""

from typing import Dict, List, Optional, Tuple
from datetime import datetime
import pandas as pd
from dataclasses import dataclass
from enum import Enum


class OrderType(Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    """Represents a trading order."""
    symbol: str
    quantity: int
    order_type: OrderType
    side: str  # 'buy' or 'sell'
    price: Optional[float] = None
    timestamp: Optional[datetime] = None
    status: OrderStatus = OrderStatus.PENDING
    order_id: Optional[str] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


@dataclass
class Position:
    """Represents a position in a security."""
    symbol: str
    quantity: int
    avg_price: float
    current_price: float = 0.0
    timestamp: Optional[datetime] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    @property
    def market_value(self) -> float:
        """Current market value of the position."""
        return self.quantity * self.current_price
    
    @property
    def cost_basis(self) -> float:
        """Total cost basis of the position."""
        return self.quantity * self.avg_price
    
    @property
    def unrealized_pnl(self) -> float:
        """Unrealized profit/loss."""
        return self.market_value - self.cost_basis
    
    @property
    def unrealized_pnl_percent(self) -> float:
        """Unrealized profit/loss as percentage."""
        if self.cost_basis == 0:
            return 0.0
        return (self.unrealized_pnl / self.cost_basis) * 100


class Portfolio:
    """Manages portfolio positions and cash."""
    
    def __init__(self, initial_cash: float = 100000.0):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: Dict[str, Position] = {}
        self.orders: List[Order] = []
        self.trade_history: List[Dict] = []
        self.portfolio_history: List[Dict] = []
        
    @property
    def total_value(self) -> float:
        """Total portfolio value (cash + positions)."""
        positions_value = sum(pos.market_value for pos in self.positions.values())
        return self.cash + positions_value
    
    @property
    def total_return(self) -> float:
        """Total return as percentage."""
        if self.initial_cash == 0:
            return 0.0
        return ((self.total_value - self.initial_cash) / self.initial_cash) * 100
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a symbol."""
        return self.positions.get(symbol)
    
    def add_position(self, symbol: str, quantity: int, price: float) -> None:
        """Add or update a position."""
        if symbol in self.positions:
            # Update existing position
            existing_pos = self.positions[symbol]
            total_quantity = existing_pos.quantity + quantity
            
            if total_quantity == 0:
                # Close position
                del self.positions[symbol]
            else:
                # Update average price
                total_cost = (existing_pos.quantity * existing_pos.avg_price) + (quantity * price)
                avg_price = total_cost / total_quantity
                self.positions[symbol] = Position(symbol, total_quantity, avg_price, price)
        else:
            # New position
            if quantity != 0:
                self.positions[symbol] = Position(symbol, quantity, price, price)
    
    def update_position_price(self, symbol: str, current_price: float) -> None:
        """Update current price for a position."""
        if symbol in self.positions:
            self.positions[symbol].current_price = current_price
    
    def place_order(self, order: Order) -> bool:
        """Place a trading order."""
        self.orders.append(order)
        return True
    
    def execute_market_order(self, symbol: str, quantity: int, price: float, timestamp: datetime) -> bool:
        """Execute a market order."""
        side = "buy" if quantity > 0 else "sell"
        cost = abs(quantity) * price
        
        # Check if we have enough cash for buy orders
        if quantity > 0 and cost > self.cash:
            return False
        
        # Check if we have enough shares for sell orders
        if quantity < 0:
            position = self.get_position(symbol)
            if not position or position.quantity < abs(quantity):
                return False
        
        # Execute the trade
        self.cash -= quantity * price  # Negative quantity (sell) increases cash
        self.add_position(symbol, quantity, price)
        
        # Record the trade
        trade = {
            'timestamp': timestamp,
            'symbol': symbol,
            'quantity': quantity,
            'price': price,
            'value': quantity * price,
            'side': side
        }
        self.trade_history.append(trade)
        
        return True
    
    def record_portfolio_state(self, timestamp: datetime) -> None:
        """Record current portfolio state for historical tracking."""
        state = {
            'timestamp': timestamp,
            'cash': self.cash,
            'total_value': self.total_value,
            'total_return': self.total_return,
            'positions': {symbol: {
                'quantity': pos.quantity,
                'market_value': pos.market_value,
                'unrealized_pnl': pos.unrealized_pnl
            } for symbol, pos in self.positions.items()}
        }
        self.portfolio_history.append(state)
    
    def get_portfolio_summary(self) -> Dict:
        """Get a summary of the current portfolio."""
        positions_summary = []
        for symbol, position in self.positions.items():
            positions_summary.append({
                'symbol': symbol,
                'quantity': position.quantity,
                'avg_price': position.avg_price,
                'current_price': position.current_price,
                'market_value': position.market_value,
                'unrealized_pnl': position.unrealized_pnl,
                'unrealized_pnl_percent': position.unrealized_pnl_percent
            })
        
        return {
            'cash': self.cash,
            'total_value': self.total_value,
            'total_return': self.total_return,
            'positions': positions_summary,
            'num_trades': len(self.trade_history)
        }
    
    def get_trades_df(self) -> pd.DataFrame:
        """Get trade history as DataFrame."""
        if not self.trade_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.trade_history)
        df.set_index('timestamp', inplace=True)
        return df
    
    def get_portfolio_history_df(self) -> pd.DataFrame:
        """Get portfolio history as DataFrame."""
        if not self.portfolio_history:
            return pd.DataFrame()
        
        df = pd.DataFrame(self.portfolio_history)
        df.set_index('timestamp', inplace=True)
        return df
    
    def reset(self, initial_cash: Optional[float] = None) -> None:
        """Reset portfolio to initial state."""
        if initial_cash is not None:
            self.initial_cash = initial_cash
        
        self.cash = self.initial_cash
        self.positions.clear()
        self.orders.clear()
        self.trade_history.clear()
        self.portfolio_history.clear()