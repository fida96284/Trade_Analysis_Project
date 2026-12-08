
import pandas as pd

from src.data_validator import (
    validate_market_data,
    validate_trade_data,
)


def test_market_data_rejects_invalid_prices():
    data = pd.DataFrame([
        {
            "Timestamp": "2026-01-01 09:15:00",
            "symbol": "ABC",
            "open": 100,
            "high": 105,
            "low": 95,
            "close": 102,
            "volume": 1000,
        },
        {
            "Timestamp": "2026-01-01 09:20:00",
            "symbol": "ABC",
            "open": 100,
            "high": 90,
            "low": 95,
            "close": 102,
            "volume": 1000,
        },
    ])

    valid, rejected, duplicates, report = validate_market_data(data)

    assert len(valid) == 1
    assert len(rejected) == 1
    assert len(duplicates) == 0
    assert report["invalid_rows"] == 1


def test_market_data_removes_duplicates():
    row = {
        "Timestamp": "2026-01-01 09:15:00",
        "symbol": "ABC",
        "open": 100,
        "high": 105,
        "low": 95,
        "close": 102,
        "volume": 1000,
    }

    data = pd.DataFrame([row, row])

    valid, rejected, duplicates, report = validate_market_data(data)

    assert len(valid) == 1
    assert len(duplicates) == 1
    assert len(rejected) == 0
    assert report["duplicate_rows"] == 1


def test_trade_data_rejects_invalid_direction():
    data = pd.DataFrame([
        {
            "Trade ID": 1,
            "symbol": "ABC",
            "entry time": "2026-01-01 09:15:00",
            "exit time": "2026-01-01 10:15:00",
            "entry price": 100,
            "exit price": 110,
            "direction": "INVALID",
            "quantity": 2,
            "total transaction cost": 2,
        }
    ])

    valid, rejected, duplicates, report = validate_trade_data(data)

    assert len(valid) == 0
    assert len(rejected) == 1
    assert len(duplicates) == 0
    assert report["invalid_rows"] == 1


def test_trade_data_accepts_valid_trade():
    data = pd.DataFrame([
        {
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
    ])

    valid, rejected, duplicates, report = validate_trade_data(data)

    assert len(valid) == 1
    assert len(rejected) == 0
    assert valid.iloc[0]["direction"] == "LONG"
