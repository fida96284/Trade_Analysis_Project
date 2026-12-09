
import numpy as np
import pandas as pd


def normalize_columns(data, dataset_type):
    """Support HR column names and original project column names."""

    df = data.copy()

    if dataset_type == "market":
        aliases = {
            "timestamp": "Timestamp",
        }
    elif dataset_type == "trade":
        aliases = {
            "trade_id": "Trade ID",
            "entry_time": "entry time",
            "exit_time": "exit time",
            "entry_price": "entry price",
            "exit_price": "exit price",
            "total_transaction_cost": "total transaction cost",
        }
    else:
        raise ValueError("Unknown dataset type")

    rename_map = {}

    for column in df.columns:
        normalized = str(column).strip().lower()

        for alias, standard_name in aliases.items():
            if normalized == alias.lower():
                rename_map[column] = standard_name

    return df.rename(columns=rename_map)


def validate_market_data(data):
    """Validate market candles and report rejected records."""

    df = normalize_columns(data, "market")

    required_columns = [
        "Timestamp", "symbol", "open",
        "high", "low", "close", "volume"
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Market data missing columns: {missing}")

    report = {
        "total_rows": len(df),
        "invalid_rows": 0,
        "duplicate_rows": 0,
        "valid_rows": 0
    }

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="coerce"
    )

    numeric_columns = ["open", "high", "low", "close", "volume"]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    reasons = pd.DataFrame(index=df.index)

    reasons["invalid_timestamp"] = df["Timestamp"].isna()

    for column in numeric_columns:
        reasons[f"invalid_{column}"] = (
            df[column].isna() | ~np.isfinite(df[column])
        )

    for column in ["open", "high", "low", "close"]:
        reasons[f"nonpositive_{column}"] = df[column] <= 0

    reasons["negative_volume"] = df["volume"] < 0

    reasons["high_below_ohlc_max"] = (
        df["high"] < df[["open", "close", "low"]].max(axis=1)
    )

    reasons["low_above_ohlc_min"] = (
        df["low"] > df[["open", "close", "high"]].min(axis=1)
    )

    reasons["missing_symbol"] = (
        df["symbol"].isna() |
        df["symbol"].astype(str).str.strip().eq("")
    )

    invalid_mask = reasons.any(axis=1)

    rejected = df.loc[invalid_mask].copy()
    rejected["rejection_reason"] = [
        ", ".join(reasons.columns[mask])
        for mask in reasons.loc[invalid_mask].to_numpy()
    ]

    valid = df.loc[~invalid_mask].copy()

    report["invalid_rows"] = len(rejected)

    duplicate_mask = valid.duplicated(
        subset=["symbol", "Timestamp"],
        keep="first"
    )

    duplicates = valid.loc[duplicate_mask].copy()
    valid = valid.loc[~duplicate_mask].copy()

    report["duplicate_rows"] = len(duplicates)
    report["valid_rows"] = len(valid)

    return valid, rejected, duplicates, report


def validate_trade_data(data):
    """Validate executed trades and report rejected records."""

    df = normalize_columns(data, "trade")

    required_columns = [
        "Trade ID", "symbol", "entry time",
        "exit time", "entry price", "exit price",
        "direction", "quantity", "total transaction cost"
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Trade data missing columns: {missing}")

    report = {
        "total_rows": len(df),
        "invalid_rows": 0,
        "duplicate_rows": 0,
        "valid_rows": 0
    }

    # Normalize timestamps
    df["entry time"] = pd.to_datetime(
        df["entry time"], errors="coerce"
    )
    df["exit time"] = pd.to_datetime(
        df["exit time"], errors="coerce"
    )

    # Normalize numeric fields
    numeric_columns = [
        "entry price",
        "exit price",
        "quantity",
        "total transaction cost"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Normalize text fields
    df["direction"] = df["direction"].astype("string").str.strip().str.upper()
    df["symbol"] = df["symbol"].astype("string").str.strip()
    df["Trade ID"] = df["Trade ID"].astype("string").str.strip()

    reasons = pd.DataFrame(index=df.index)

    reasons["invalid_entry_time"] = df["entry time"].isna()
    reasons["invalid_exit_time"] = df["exit time"].isna()

    for column in numeric_columns:
        reasons[f"invalid_{column}"] = (
            df[column].isna() |
            ~np.isfinite(df[column])
        )

    reasons["nonpositive_entry_price"] = df["entry price"] <= 0
    reasons["nonpositive_exit_price"] = df["exit price"] <= 0

    # Explicit quantity validation
    reasons["missing_or_invalid_quantity"] = (
        df["quantity"].isna() |
        ~np.isfinite(df["quantity"]) |
        (df["quantity"] <= 0)
    )

    reasons["negative_transaction_cost"] = (
        df["total transaction cost"] < 0
    )

    reasons["exit_before_entry"] = (
        df["exit time"] < df["entry time"]
    )

    reasons["invalid_direction"] = (
        ~df["direction"].isin(["LONG", "SHORT"])
    )

    reasons["missing_trade_id"] = (
        df["Trade ID"].isna() | df["Trade ID"].eq("")
    )

    reasons["missing_symbol"] = (
        df["symbol"].isna() | df["symbol"].eq("")
    )

    invalid_mask = reasons.any(axis=1)

    rejected = df.loc[invalid_mask].copy()

    rejected["rejection_reason"] = [
        ", ".join(reasons.columns[mask])
        for mask in reasons.loc[invalid_mask].to_numpy()
    ]

    valid = df.loc[~invalid_mask].copy()

    report["invalid_rows"] = len(rejected)

    # Remove duplicate trade IDs, keeping the first occurrence
    duplicate_mask = valid.duplicated(
        subset=["Trade ID"],
        keep="first"
    )

    duplicates = valid.loc[duplicate_mask].copy()
    valid = valid.loc[~duplicate_mask].copy()

    report["duplicate_rows"] = len(duplicates)
    report["valid_rows"] = len(valid)

    return valid, rejected, duplicates, report
