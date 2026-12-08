
from decimal import Decimal

import pandas as pd

from src.trade_calculator import calculate_trade_metrics


def test_long_trade_calculations():
    trade = {
        "Trade ID": 1,
        "symbol": "ABC",
        "entry time": "2026-01-01 09:15:00",
        "exit time": "2026-01-01 10:15:00",
        "entry price": 100,
        "exit price": 110,
        "direction": "LONG",
        "quantity": 2,
        "total transaction cost": 2,
    }

    market_data = pd.DataFrame([
        {
            "Timestamp": "2026-01-01 09:15:00",
            "symbol": "ABC",
            "open": 100,
            "high": 112,
            "low": 98,
            "close": 105,
            "volume": 1000,
        },
        {
            "Timestamp": "2026-01-01 10:15:00",
            "symbol": "ABC",
            "open": 105,
            "high": 111,
            "low": 99,
            "close": 110,
            "volume": 1200,
        },
    ])

    result = calculate_trade_metrics(trade, market_data)

    assert result["gross_pnl"] == Decimal("20.00")
    assert result["transaction_cost"] == Decimal("2.00")
    assert result["net_pnl"] == Decimal("18.00")

    assert result["gross_return_pct"] == Decimal("10.0000")
    assert result["net_return_pct"] == Decimal("9.0000")

    assert result["holding_duration_minutes"] == 60
    assert result["mfe"] == Decimal("24.00")
    assert result["mae"] == Decimal("4.00")
    assert result["candle_count"] == 2


def test_short_trade_calculations():
    trade = {
        "Trade ID": 2,
        "symbol": "ABC",
        "entry time": "2026-01-01 09:15:00",
        "exit time": "2026-01-01 10:15:00",
        "entry price": 100,
        "exit price": 90,
        "direction": "SHORT",
        "quantity": 2,
        "total transaction cost": 2,
    }

    market_data = pd.DataFrame([
        {
            "Timestamp": "2026-01-01 09:15:00",
            "symbol": "ABC",
            "open": 100,
            "high": 102,
            "low": 88,
            "close": 95,
            "volume": 1000,
        },
        {
            "Timestamp": "2026-01-01 10:15:00",
            "symbol": "ABC",
            "open": 95,
            "high": 101,
            "low": 89,
            "close": 90,
            "volume": 1200,
        },
    ])

    result = calculate_trade_metrics(trade, market_data)

    assert result["gross_pnl"] == Decimal("20.00")
    assert result["net_pnl"] == Decimal("18.00")
    assert result["mfe"] == Decimal("24.00")
    assert result["mae"] == Decimal("4.00")
