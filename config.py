
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"
DATA_QUALITY_DIR = OUTPUT_DIR / "data_quality"

# Input files
MARKET_DATA_FILE = RAW_DATA_DIR / "market_data.csv"
TRADES_DATA_FILE = RAW_DATA_DIR / "trades.csv"

# Output files
ENRICHED_TRADES_FILE = PROCESSED_DATA_DIR / "enriched_trades.csv"

# Analysis settings
DISCOVERY_RATIO = 0.70
MIN_PATTERN_TRADES = 5
MIN_VALIDATION_TRADES = 3

# Classification labels
WINNER_LABEL = "WINNER"
LOSER_LABEL = "LOSER"
BREAKEVEN_LABEL = "BREAKEVEN"

# Calculation settings
MONEY_DECIMAL_PLACES = 2
