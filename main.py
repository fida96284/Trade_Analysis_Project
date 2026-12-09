
import json

from config import (
    DATA_QUALITY_DIR,
    ENRICHED_TRADES_FILE,
    OUTPUT_DIR,
    VISUALIZATION_DIR,
)

from src.data_loader import load_datasets
from src.data_validator import validate_market_data, validate_trade_data
from src.trade_calculator import calculate_all_trades
from src.trade_classifier import classify_all_trades
from src.feature_engineering import enrich_all_trades
from src.pattern_discovery import (
    discover_patterns,
    evaluate_discovered_patterns,
)
from src.validation import chronological_split, compare_performance
from src.report_generator import (
    save_dataframe,
    create_trade_explanations,
    create_visualizations,
    generate_summary_report,
)


def main():
    print("\nTRADE ANALYSIS PROJECT")
    print("=" * 40)

    # 1. Load datasets
    print("\n1. Loading datasets...")
    market_data, trades_data = load_datasets()

    # 2. Validate datasets
    print("\n2. Validating datasets...")

    (
        valid_market,
        rejected_market,
        duplicate_market,
        market_report,
    ) = validate_market_data(market_data)

    (
        valid_trades,
        rejected_trades,
        duplicate_trades,
        trade_report,
    ) = validate_trade_data(trades_data)

    DATA_QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    save_dataframe(
        rejected_market,
        DATA_QUALITY_DIR / "rejected_market_rows.csv",
    )
    save_dataframe(
        duplicate_market,
        DATA_QUALITY_DIR / "duplicate_market_rows.csv",
    )
    save_dataframe(
        rejected_trades,
        DATA_QUALITY_DIR / "rejected_trade_rows.csv",
    )
    save_dataframe(
        duplicate_trades,
        DATA_QUALITY_DIR / "duplicate_trade_rows.csv",
    )

    quality_report = {
        "market_data": market_report,
        "trade_data": trade_report,
    }

    (DATA_QUALITY_DIR / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=4, default=str),
        encoding="utf-8",
    )

    if valid_market.empty or valid_trades.empty:
        raise ValueError(
            "No valid market data or trade data remains after validation."
        )

    print(f"Valid market rows: {len(valid_market)}")
    print(f"Valid trades: {len(valid_trades)}")

    # 3. Calculate trade metrics
    print("\n3. Calculating trade metrics...")
    calculated_trades = calculate_all_trades(
        valid_trades,
        valid_market,
    )

    # 4. Classify trade outcomes
    print("\n4. Classifying trade outcomes...")
    classified_trades = classify_all_trades(calculated_trades)

    # 5. Generate features and pre-entry tags
    print("\n5. Generating trade features and tags...")
    enriched_trades = enrich_all_trades(
        classified_trades,
        valid_market,
    )

    if enriched_trades.empty:
        raise ValueError("No trades remain after calculation and classification.")

    print(f"Enriched trades: {len(enriched_trades)}")

    # 6. Split data chronologically
    print("\n6. Splitting discovery and validation data...")
    discovery_data, validation_data = chronological_split(
        enriched_trades
    )

    print(f"Discovery trades: {len(discovery_data)}")
    print(f"Validation trades: {len(validation_data)}")

    # 7. Discover patterns using discovery data only
    print("\n7. Discovering patterns...")
    patterns = discover_patterns(discovery_data)

    # 8. Evaluate patterns on unseen validation data
    print("\n8. Validating discovered patterns...")
    validation_patterns = evaluate_discovered_patterns(
        validation_data,
        patterns,
    )

    # 9. Compare overall performance
    print("\n9. Comparing discovery and validation performance...")
    performance_comparison = compare_performance(
        discovery_data,
        validation_data,
    )

    # Use the actual comparison results in the final report
    discovery_summary = performance_comparison.iloc[[0]].copy()
    validation_summary = performance_comparison.iloc[[1]].copy()

    # 10. Generate individual trade explanations
    print("\n10. Generating trade explanations...")
    explanations = create_trade_explanations(
        enriched_trades
    )

    # 11. Save machine-readable outputs
    print("\n11. Saving output files...")

    save_dataframe(
        enriched_trades,
        ENRICHED_TRADES_FILE,
    )
    save_dataframe(
        patterns,
        OUTPUT_DIR / "discovered_patterns.csv",
    )
    save_dataframe(
        validation_patterns,
        OUTPUT_DIR / "validation_patterns.csv",
    )
    save_dataframe(
        performance_comparison,
        OUTPUT_DIR / "performance_comparison.csv",
    )
    save_dataframe(
        explanations,
        OUTPUT_DIR / "trade_explanations.csv",
    )

    # 12. Generate visualizations
    print("\n12. Generating charts...")

    create_visualizations(
        enriched_trades,
        patterns,
        validation_patterns,
        VISUALIZATION_DIR,
    )

    # 13. Generate final report
    print("\n13. Generating final report...")

    generate_summary_report(
        enriched_trades,
        discovery_summary,
        validation_summary,
        patterns,
        validation_patterns,
        {
            "Market data": market_report,
            "Trade data": trade_report,
        },
        OUTPUT_DIR / "final_report.txt",
    )

    print("\n" + "=" * 40)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 40)
    print(f"Enriched trades: {ENRICHED_TRADES_FILE}")
    print(f"Reports and patterns: {OUTPUT_DIR}")
    print(f"Charts: {VISUALIZATION_DIR}")


if __name__ == "__main__":
    main()
