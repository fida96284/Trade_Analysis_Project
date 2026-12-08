
import pandas as pd

from config import MARKET_DATA_FILE, TRADES_DATA_FILE


MARKET_REQUIRED_COLUMNS = [
    "Timestamp", "symbol", "open",
    "high", "low", "close", "volume"
]

TRADE_REQUIRED_COLUMNS = [
    "Trade ID", "symbol", "entry time",
    "exit time", "entry price", "exit price",
    "direction", "quantity", "total transaction cost"
]


def load_csv(file_path):
    """Load a CSV file without silently removing invalid records."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(file_path, encoding="utf-8-sig")


def check_columns(data, required_columns, dataset_name):
    """Check whether all required columns are available."""

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


def load_datasets():
    """Load and check both trading datasets."""

    market_data = load_csv(MARKET_DATA_FILE)
    trades_data = load_csv(TRADES_DATA_FILE)

    check_columns(
        market_data,
        MARKET_REQUIRED_COLUMNS,
        "Market data"
    )

    check_columns(
        trades_data,
        TRADE_REQUIRED_COLUMNS,
        "Trade data"
    )

    return market_data, trades_data
