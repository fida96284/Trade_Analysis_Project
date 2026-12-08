
import pandas as pd
from decimal import Decimal, ROUND_HALF_UP


def to_decimal(value):
    """Convert a value safely to Decimal."""
    return Decimal(str(value))


def money(value):
    """Round monetary values to two decimal places."""
    return value.quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP
    )


def percentage(value):
    """Round percentages to four decimal places."""
    return value.quantize(
        Decimal("0.0001"),
        rounding=ROUND_HALF_UP
    )


def calculate_trade_metrics(trade, market_data):
    """Calculate financial metrics and price excursions for one trade."""

    entry = to_decimal(trade["entry price"])
    exit_price = to_decimal(trade["exit price"])
    quantity = to_decimal(trade["quantity"])
    transaction_cost = to_decimal(
        trade["total transaction cost"]
    )

    direction = str(trade["direction"]).upper()

    # Calculate gross P&L
    if direction == "LONG":
        gross_pnl = (exit_price - entry) * quantity
    elif direction == "SHORT":
        gross_pnl = (entry - exit_price) * quantity
    else:
        raise ValueError(f"Invalid direction: {direction}")

    # Calculate net P&L
    net_pnl = gross_pnl - transaction_cost

    # Calculate returns
    investment = entry * quantity

    gross_return = (gross_pnl / investment) * 100
    net_return = (net_pnl / investment) * 100

    # Calculate holding duration
    entry_time = pd.to_datetime(
        trade["entry time"], utc=True
    )
    exit_time = pd.to_datetime(
        trade["exit time"], utc=True
    )

    duration = (
        exit_time - entry_time
    ).total_seconds() / 60

    # Find relevant market candles
    symbol = trade["symbol"]

    candles = market_data[
        market_data["symbol"] == symbol
    ].copy()

    candles["Timestamp"] = pd.to_datetime(
        candles["Timestamp"], utc=True
    )

    candles = candles[
        (candles["Timestamp"] >= entry_time) &
        (candles["Timestamp"] <= exit_time)
    ]

    mfe = None
    mae = None
    mfe_pct = None
    mae_pct = None

    if not candles.empty:

        highest_price = to_decimal(
            candles["high"].max()
        )

        lowest_price = to_decimal(
            candles["low"].min()
        )

        if direction == "LONG":
            favorable = max(
                Decimal("0"),
                highest_price - entry
            )

            adverse = max(
                Decimal("0"),
                entry - lowest_price
            )

        else:
            favorable = max(
                Decimal("0"),
                entry - lowest_price
            )

            adverse = max(
                Decimal("0"),
                highest_price - entry
            )

        # Excursions are total amounts for the trade quantity
        mfe = money(favorable * quantity)
        mae = money(adverse * quantity)

        mfe_pct = percentage(
            favorable / entry * 100
        )

        mae_pct = percentage(
            adverse / entry * 100
        )

    return {
        "gross_pnl": money(gross_pnl),
        "transaction_cost": money(transaction_cost),
        "net_pnl": money(net_pnl),
        "gross_return_pct": percentage(gross_return),
        "net_return_pct": percentage(net_return),
        "holding_duration_minutes": round(duration, 2),
        "mfe": mfe,
        "mae": mae,
        "mfe_pct": mfe_pct,
        "mae_pct": mae_pct,
        "candle_count": len(candles)
    }


def calculate_all_trades(trades, market_data):
    """Calculate metrics for every executed trade."""

    results = []

    for _, trade in trades.iterrows():

        metrics = calculate_trade_metrics(
            trade,
            market_data
        )

        trade_result = trade.to_dict()
        trade_result.update(metrics)

        results.append(trade_result)

    return pd.DataFrame(results)
