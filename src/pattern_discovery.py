
from itertools import combinations
import math

import pandas as pd

from config import MIN_PATTERN_TRADES


def get_trade_tags(trade):
    """Return valid pre-entry tags for a trade."""

    tags = trade.get("pre_entry_tags", [])

    if not isinstance(tags, (list, tuple, set)):
        return []

    return sorted(set(tags))


def build_pattern_candidates(trades):
    """Generate individual and two-factor tag combinations."""

    candidates = set()

    if trades.empty or "pre_entry_tags" not in trades.columns:
        return []

    for tags in trades["pre_entry_tags"]:
        if not isinstance(tags, (list, tuple, set)):
            continue

        clean_tags = sorted(set(tags))

        for tag in clean_tags:
            candidates.add((tag,))

        for pair in combinations(clean_tags, 2):
            candidates.add(pair)

    return sorted(candidates)


def evaluate_pattern(trades, pattern):
    """Calculate performance metrics for a matching pattern."""

    if trades.empty:
        return None

    mask = trades["pre_entry_tags"].apply(
        lambda tags: (
            isinstance(tags, (list, tuple, set))
            and all(tag in tags for tag in pattern)
        )
    )

    matched = trades.loc[mask]

    if matched.empty:
        return None

    winners = int((matched["outcome"] == "WINNER").sum())
    losers = int((matched["outcome"] == "LOSER").sum())
    breakeven = int((matched["outcome"] == "BREAKEVEN").sum())

    count = len(matched)
    total_pnl = float(matched["net_pnl"].sum())
    average_return = float(matched["net_return_pct"].mean())
    win_rate = winners / count * 100

    return {
        "pattern": " + ".join(pattern),
        "pattern_tags": list(pattern),
        "trade_count": count,
        "winner_count": winners,
        "loser_count": losers,
        "breakeven_count": breakeven,
        "win_rate": round(win_rate, 2),
        "average_net_return_pct": round(average_return, 4),
        "total_net_pnl": round(total_pnl, 2),
    }


def discover_patterns(discovery_data, min_trades=None):
    """Discover and rank patterns using discovery data only."""

    if discovery_data.empty:
        return pd.DataFrame()

    required = [
        "pre_entry_tags",
        "outcome",
        "net_pnl",
        "net_return_pct",
    ]

    missing = [
        column for column in required
        if column not in discovery_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns for pattern discovery: {missing}"
        )

    # Keep the configured minimum for real datasets.
    # Reduce it for small datasets so testing remains possible.
    if min_trades is None:
        min_trades = min(
            MIN_PATTERN_TRADES,
            max(2, math.ceil(len(discovery_data) * 0.30)),
        )

    candidates = build_pattern_candidates(discovery_data)

    overall_win_rate = (
        discovery_data["outcome"] == "WINNER"
    ).mean() * 100

    results = []

    for pattern in candidates:
        metrics = evaluate_pattern(discovery_data, pattern)

        if metrics is None:
            continue

        if metrics["trade_count"] < min_trades:
            continue

        metrics["overall_win_rate"] = round(
            float(overall_win_rate), 2
        )

        metrics["win_rate_difference"] = round(
            metrics["win_rate"] - overall_win_rate, 2
        )

        metrics["reliability_note"] = (
            "Exploratory pattern; requires validation"
        )

        results.append(metrics)

    if not results:
        return pd.DataFrame()

    patterns = pd.DataFrame(results)

    # Rank by win-rate improvement, then sample size.
    patterns = patterns.sort_values(
        ["win_rate_difference", "trade_count"],
        ascending=[False, False],
    ).reset_index(drop=True)

    patterns.insert(0, "rank", range(1, len(patterns) + 1))

    return patterns


def evaluate_discovered_patterns(validation_data, patterns):
    """Evaluate discovery patterns on unseen validation data."""

    if validation_data.empty or patterns.empty:
        return pd.DataFrame()

    results = []

    overall_win_rate = (
        validation_data["outcome"] == "WINNER"
    ).mean() * 100

    for _, row in patterns.iterrows():
        metrics = evaluate_pattern(
            validation_data,
            row["pattern_tags"],
        )

        if metrics is None:
            continue

        metrics["discovery_rank"] = row["rank"]

        metrics["validation_overall_win_rate"] = round(
            float(overall_win_rate), 2
        )

        metrics["validation_win_rate_difference"] = round(
            metrics["win_rate"] - overall_win_rate, 2
        )

        if metrics["trade_count"] < 3:
            status = "INSUFFICIENT_SAMPLE"

        elif (
            metrics["validation_win_rate_difference"] > 0
            and metrics["total_net_pnl"] > 0
        ):
            status = "POSITIVE_VALIDATION"

        else:
            status = "DID_NOT_GENERALISE"

        metrics["validation_status"] = status
        results.append(metrics)

    return pd.DataFrame(results)
