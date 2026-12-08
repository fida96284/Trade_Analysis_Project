from decimal import Decimal
import pandas as pd

from src.trade_classifier import (
    classify_trade,
    classify_all_trades,
    get_classification_summary,
)


def test_classify_winner():
    assert classify_trade(Decimal("10")) == "WINNER"


def test_classify_loser():
    assert classify_trade(Decimal("-5")) == "LOSER"


def test_classify_breakeven():
    assert classify_trade(Decimal("0")) == "BREAKEVEN"


def test_classify_all_trades():
    trades = pd.DataFrame({
        "net_pnl": [100, -50, 0]
    })

    result = classify_all_trades(trades)

    assert result["outcome"].tolist() == [
        "WINNER", "LOSER", "BREAKEVEN"
    ]


def test_classification_summary():
    trades = pd.DataFrame({
        "outcome": ["WINNER", "LOSER", "BREAKEVEN", "WINNER"]
    })

    summary = get_classification_summary(trades)

    counts = dict(zip(summary["outcome"], summary["trade_count"]))

    assert counts["WINNER"] == 2
    assert counts["LOSER"] == 1
    assert counts["BREAKEVEN"] == 1
