
import pandas as pd

from config import WINNER_LABEL, LOSER_LABEL, BREAKEVEN_LABEL


def classify_trade(net_pnl):
    """Classify a trade based on its net profit or loss."""

    if pd.isna(net_pnl):
        raise ValueError("Net P&L cannot be missing.")

    if net_pnl > 0:
        return WINNER_LABEL
    elif net_pnl < 0:
        return LOSER_LABEL

    return BREAKEVEN_LABEL


def classify_all_trades(trades):
    """Classify trades with valid net P&L."""

    df = trades.copy()

    # Trades with missing P&L cannot be classified.
    df = df.dropna(subset=["net_pnl"]).copy()

    df["outcome"] = df["net_pnl"].apply(classify_trade)

    return df


def get_classification_summary(trades):
    """Summarise winner, loser and breakeven trades."""

    outcomes = [
        WINNER_LABEL,
        LOSER_LABEL,
        BREAKEVEN_LABEL
    ]

    counts = trades["outcome"].value_counts().reindex(
        outcomes,
        fill_value=0
    )

    total = len(trades)

    summary = pd.DataFrame({
        "outcome": outcomes,
        "trade_count": [int(counts[item]) for item in outcomes],
        "percentage": [
            round(counts[item] / total * 100, 2) if total else 0
            for item in outcomes
        ]
    })

    return summary
