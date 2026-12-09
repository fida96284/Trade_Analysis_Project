# Stage 2 sample data

Synthetic data for the Trade Analysis, Classification & Pattern Discovery assignment. Symbols are fictional.

## Files

### market_data.csv: 1-minute OHLCV candles

| Column | Type | Notes |
|---|---|---|
| timestamp | `YYYY-MM-DD HH:MM:SS` | Start of the 1-minute bar, IST (no timezone suffix). Session bars run 09:15 to 15:29. |
| symbol | text | Instrument identifier. |
| open, high, low, close | decimal, INR | Tick size 0.05. |
| volume | integer | Shares traded in the bar. |

Rows for all symbols are interleaved in one file. The data covers 44 trading sessions from 2026-08-03 to 2026-10-02.

### trades.csv: executed trades from an existing intraday strategy

| Column | Type | Notes |
|---|---|---|
| trade_id | text | Trade identifier. |
| symbol | text | Joins to `market_data.symbol`. |
| entry_time, exit_time | `YYYY-MM-DD HH:MM:SS` | The fill happened during the 1-minute bar that starts at this timestamp. |
| entry_price, exit_price | decimal, INR | Fill prices. |
| direction | text | `LONG` (buy then sell) or `SHORT` (sell then buy). |
| quantity | integer | Shares. |
| total_transaction_cost | decimal, INR | All costs for the round trip (entry and exit combined). |

All trades open and close within the same session.

## Notes

- Join trades to candles on `symbol` and the bar timestamp.
- The data has not been cleaned. Detect any quality problems yourself, decide how to handle them, and document your policy.
