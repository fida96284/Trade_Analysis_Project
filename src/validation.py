
import pandas as pd

from config import DISCOVERY_RATIO


def chronological_split(trades):
    """Split trades chronologically without overlapping exit times."""

    if trades.empty:
        raise ValueError("Cannot split an empty dataset.")

    if not 0 < DISCOVERY_RATIO < 1:
        raise ValueError(
            "DISCOVERY_RATIO must be between 0 and 1."
        )

    df = trades.copy()

    df["exit time"] = pd.to_datetime(
        df["exit time"], utc=True, errors="coerce"
    )

    if df["exit time"].isna().any():
        raise ValueError(
            "Trade exit timestamps contain invalid values."
        )

    unique_times = sorted(
        df["exit time"].unique()
    )

    if len(unique_times) < 2:
        raise ValueError(
            "At least two distinct exit timestamps are required."
        )

    split_index = int(
        len(unique_times) * DISCOVERY_RATIO
    )

    split_index = max(
        1, min(split_index, len(unique_times) - 1)
    )

    validation_start = unique_times[split_index]

    discovery = df[
        df["exit time"] < validation_start
    ].copy()

    validation = df[
        df["exit time"] >= validation_start
    ].copy()

    if discovery.empty or validation.empty:
        raise ValueError(
            "Chronological split produced an empty dataset."
        )

    # Confirm that discovery ends before validation starts.
    assert (
        discovery["exit time"].max()
        < validation["exit time"].min()
    )

    return discovery, validation


def compare_performance(discovery, validation):
    """Compare overall performance between both periods."""

    def calculate_metrics(data):
        total = len(data)

        return {
            "trade_count": total,
            "winner_count": int(
                (data["outcome"] == "WINNER").sum()
            ),
            "loser_count": int(
                (data["outcome"] == "LOSER").sum()
            ),
            "breakeven_count": int(
                (data["outcome"] == "BREAKEVEN").sum()
            ),
            "win_rate": round(
                (data["outcome"] == "WINNER").mean() * 100,
                2
            ),
            "average_net_return_pct": round(
                data["net_return_pct"].mean(), 4
            ),
            "total_net_pnl": round(
                data["net_pnl"].sum(), 2
            )
        }

    return pd.DataFrame([
        {
            "dataset": "DISCOVERY",
            **calculate_metrics(discovery)
        },
        {
            "dataset": "VALIDATION",
            **calculate_metrics(validation)
        }
    ])


def check_temporal_separation(discovery, validation):
    """Verify that no discovery trade overlaps validation."""

    if discovery.empty or validation.empty:
        return False

    discovery_end = pd.to_datetime(
        discovery["exit time"], utc=True
    ).max()

    validation_start = pd.to_datetime(
        validation["exit time"], utc=True
    ).min()

    return discovery_end < validation_start
