
import pandas as pd

from src.pattern_discovery import (
    build_pattern_candidates,
    evaluate_pattern,
    discover_patterns,
)


def sample_trades():
    return pd.DataFrame([
        {
            "pre_entry_tags": ["UPTREND", "HIGH_VOLUME"],
            "outcome": "WINNER",
            "net_pnl": 100,
            "net_return_pct": 5.0,
        },
        {
            "pre_entry_tags": ["UPTREND", "HIGH_VOLUME"],
            "outcome": "WINNER",
            "net_pnl": 80,
            "net_return_pct": 4.0,
        },
        {
            "pre_entry_tags": ["UPTREND", "LOW_VOLUME"],
            "outcome": "LOSER",
            "net_pnl": -50,
            "net_return_pct": -2.5,
        },
        {
            "pre_entry_tags": ["DOWNTREND", "LOW_VOLUME"],
            "outcome": "LOSER",
            "net_pnl": -40,
            "net_return_pct": -2.0,
        },
        {
            "pre_entry_tags": ["UPTREND", "HIGH_VOLUME"],
            "outcome": "WINNER",
            "net_pnl": 60,
            "net_return_pct": 3.0,
        },
        {
            "pre_entry_tags": ["DOWNTREND", "LOW_VOLUME"],
            "outcome": "LOSER",
            "net_pnl": -30,
            "net_return_pct": -1.5,
        },
    ])


def test_pattern_candidates():
    trades = sample_trades()
    candidates = build_pattern_candidates(trades)

    assert ("UPTREND",) in candidates
    assert ("HIGH_VOLUME",) in candidates
    assert ("HIGH_VOLUME", "UPTREND") in candidates


def test_evaluate_pattern():
    trades = sample_trades()

    result = evaluate_pattern(
        trades,
        ("HIGH_VOLUME", "UPTREND")
    )

    assert result["trade_count"] == 3
    assert result["winner_count"] == 3
    assert result["loser_count"] == 0
    assert result["win_rate"] == 100.0


def test_discover_patterns():
    trades = sample_trades()
    patterns = discover_patterns(trades)

    assert not patterns.empty
    assert "rank" in patterns.columns
    assert patterns.iloc[0]["rank"] == 1
