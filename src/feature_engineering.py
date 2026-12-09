
import numpy as np
import pandas as pd


# Feature calculation settings
SHORT_WINDOW = 5
LONG_WINDOW = 20
VOLATILITY_WINDOW = 20

# Classification thresholds
STRONG_MOMENTUM_THRESHOLD = 0.003
HIGH_VOLATILITY_THRESHOLD = 0.0009
HIGH_VOLUME_THRESHOLD = 1.5
TREND_THRESHOLD = 0.005


def prepare_market_data(market_data):
    """Prepare market data for feature calculations."""

    df = market_data.copy()

    # Keep timestamps in their original IST format
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="coerce"
    )

    df = df.dropna(subset=["Timestamp"])

    df = df.sort_values(
        ["symbol", "Timestamp"]
    ).reset_index(drop=True)

    return df


def safe_return(current, previous):
    """Calculate percentage price movement safely."""

    if pd.isna(previous) or previous == 0:
        return np.nan

    return (current / previous) - 1


def calculate_pre_entry_features(trade, market_data):
    """Calculate features using only information before entry."""

    symbol = trade["symbol"]

    entry_time = pd.to_datetime(
        trade["entry time"], errors="coerce"
    )

    direction = str(trade["direction"]).upper()

    # Use only market candles before the trade entry
    history = market_data[
        (market_data["symbol"] == symbol) &
        (market_data["Timestamp"] < entry_time)
    ].copy()

    history = history.sort_values("Timestamp")

    features = {
        "trend_5": np.nan,
        "trend_20": np.nan,
        "momentum_5": np.nan,
        "volatility_20": np.nan,
        "volume_ratio": np.nan,
        "entry_hour": entry_time.hour,
        "pre_entry_data_points": len(history)
    }

    # Five-candle price movement
    if len(history) >= SHORT_WINDOW + 1:

        closes = history["close"].astype(float)

        features["trend_5"] = safe_return(
            closes.iloc[-1],
            closes.iloc[-SHORT_WINDOW - 1]
        )

        features["momentum_5"] = features["trend_5"]

    # Twenty-candle price movement
    if len(history) >= LONG_WINDOW + 1:

        closes = history["close"].astype(float)

        features["trend_20"] = safe_return(
            closes.iloc[-1],
            closes.iloc[-LONG_WINDOW - 1]
        )

    # Recent price volatility
    if len(history) >= VOLATILITY_WINDOW + 1:

        returns = (
            history["close"]
            .astype(float)
            .pct_change()
            .dropna()
            .tail(VOLATILITY_WINDOW)
        )

        features["volatility_20"] = returns.std()

    # Compare recent volume with the previous twenty candles
    if len(history) >= LONG_WINDOW + 1:

        recent_volume = float(
            history["volume"].iloc[-1]
        )

        average_volume = float(
            history["volume"]
            .iloc[-LONG_WINDOW - 1:-1]
            .mean()
        )

        if average_volume > 0:

            features["volume_ratio"] = (
                recent_volume / average_volume
            )

    # Adjust momentum according to trade direction
    momentum = features["momentum_5"]

    if pd.notna(momentum):

        if direction == "LONG":
            features["directional_momentum"] = momentum
        else:
            features["directional_momentum"] = -momentum

    else:
        features["directional_momentum"] = np.nan

    return features


def calculate_post_entry_features(trade, market_data):
    """Calculate retrospective features after entry."""

    symbol = trade["symbol"]

    entry_time = pd.to_datetime(
        trade["entry time"], errors="coerce"
    )

    exit_time = pd.to_datetime(
        trade["exit time"], errors="coerce"
    )

    direction = str(trade["direction"]).upper()

    entry_price = float(trade["entry price"])

    period = market_data[
        (market_data["symbol"] == symbol) &
        (market_data["Timestamp"] >= entry_time) &
        (market_data["Timestamp"] <= exit_time)
    ].copy()

    features = {
        "post_entry_candle_count": len(period),
        "post_entry_max_favorable_pct": np.nan,
        "post_entry_max_adverse_pct": np.nan
    }

    if period.empty:
        return features

    highest = float(period["high"].max())
    lowest = float(period["low"].min())

    if direction == "LONG":

        favorable = max(0, highest - entry_price)
        adverse = max(0, entry_price - lowest)

    else:

        favorable = max(0, entry_price - lowest)
        adverse = max(0, highest - entry_price)

    features["post_entry_max_favorable_pct"] = (
        favorable / entry_price * 100
    )

    features["post_entry_max_adverse_pct"] = (
        adverse / entry_price * 100
    )

    return features


def generate_trade_tags(features):
    """Generate multiple tags from calculated features."""

    tags = []

    trend = features.get("trend_20", np.nan)
    momentum = features.get("directional_momentum", np.nan)
    volatility = features.get("volatility_20", np.nan)
    volume = features.get("volume_ratio", np.nan)

    # Trend classification
    if pd.notna(trend):

        if trend > TREND_THRESHOLD:
            tags.append("UPTREND")

        elif trend < -TREND_THRESHOLD:
            tags.append("DOWNTREND")

        else:
            tags.append("SIDEWAYS_TREND")

    # Direction-adjusted momentum classification
    if pd.notna(momentum):

        if momentum > STRONG_MOMENTUM_THRESHOLD:
            tags.append("POSITIVE_TRADE_MOMENTUM")

        elif momentum < 0:
            tags.append("NEGATIVE_TRADE_MOMENTUM")

        else:
            tags.append("WEAK_TRADE_MOMENTUM")

    # Volatility classification
    if pd.notna(volatility):

        if volatility > HIGH_VOLATILITY_THRESHOLD:
            tags.append("HIGH_VOLATILITY")

        else:
            tags.append("LOW_VOLATILITY")

    # Volume classification
    if pd.notna(volume):

        if volume >= HIGH_VOLUME_THRESHOLD:
            tags.append("HIGH_VOLUME")

        else:
            tags.append("NORMAL_VOLUME")

    return tags


def enrich_trade(trade, market_data):
    """Combine pre-entry and retrospective features."""

    pre_entry = calculate_pre_entry_features(
        trade, market_data
    )

    post_entry = calculate_post_entry_features(
        trade, market_data
    )

    features = {
        **pre_entry,
        **post_entry
    }

    result = trade.to_dict()

    result.update(features)

    # Only pre-entry features are used to generate tags
    result["pre_entry_tags"] = generate_trade_tags(
        pre_entry
    )

    return result


def enrich_all_trades(trades, market_data):
    """Enrich all trades with market characteristics."""

    prepared_data = prepare_market_data(
        market_data
    )

    results = []

    for _, trade in trades.iterrows():

        enriched = enrich_trade(
            trade, prepared_data
        )

        results.append(enriched)

    return pd.DataFrame(results)
