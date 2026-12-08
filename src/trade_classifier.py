
import pandas as pd

from config import (
    WINNER_LABEL,
    LOSER_LABEL,
    BREAKEVEN_LABEL
)


def classify_trade(net_pnl):
    """Classify a trade based on its net profit or loss."""

    if pd.isna(net_pnl):
        raise ValueError("Net P&L cannot be missing.")

    if net_pnl > 0:
        return WINNER_LABEL

    elif net_pnl < 0:
        return LOSER_LABEL

    else:
        return BREAKEVEN_LABEL


def classify_all_trades(trades):
    """Add outcome classifications to all trades."""

    df = trades.copy()

    df["outcome"] = df["net_pnl"].apply(
        classify_trade
    )

    return df


def get_classification_summary(trades):
    """Generate a summary of trade outcomes."""

    counts = (
        trades["outcome"]
        .value_counts()
        .reindex(
            [WINNER_LABEL, LOSER_LABEL, BREAKEVEN_LABEL],
            fill_value=0
        )
    )

    total = len(trades)

    summary = pd.DataFrame({
        "outcome": counts.index,
        "trade_count": counts.values,
        "percentage": (
            counts.values / total * 100
            if total > 0
            else [0, 0, 0]
        )
    })

    return summary
