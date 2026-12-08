
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def save_dataframe(data, file_path):
    """Save a DataFrame as a UTF-8 CSV file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    output = data.copy()

    # Convert list/dictionary columns into readable JSON strings.
    for column in output.columns:
        if not output.empty and output[column].apply(
            lambda value: isinstance(value, (list, dict))
        ).any():
            import json

            output[column] = output[column].apply(
                lambda value: json.dumps(value, default=str)
                if isinstance(value, (list, dict))
                else value
            )

    output.to_csv(file_path, index=False, encoding="utf-8")


def create_trade_explanations(trades):
    """Create a factual explanation for each analysed trade."""
    explanations = []

    for _, trade in trades.iterrows():
        tags = trade.get("pre_entry_tags", [])
        if not isinstance(tags, list):
            tags = []

        outcome = trade.get("outcome", "UNKNOWN")
        pnl = trade.get("net_pnl", 0)
        return_pct = trade.get("net_return_pct", 0)
        duration = trade.get("holding_duration_minutes", 0)

        facts = (
            f"Outcome: {outcome}. "
            f"Net P&L: {pnl}. "
            f"Net return: {return_pct}%. "
            f"Holding duration: {duration} minutes."
        )

        if tags:
            tag_text = ", ".join(tags)
        else:
            tag_text = "Insufficient pre-entry information for tags."

        explanations.append({
            "Trade ID": trade.get("Trade ID"),
            "outcome": outcome,
            "net_pnl": pnl,
            "net_return_pct": return_pct,
            "pre_entry_tags": tag_text,
            "observed_facts": facts,
            "interpretation": (
                "These features describe conditions observed before entry. "
                "They indicate associations, not proof of causation."
            )
        })

    return pd.DataFrame(explanations)


def create_visualizations(
    trades,
    patterns,
    validation_patterns,
    output_dir
):
    """Generate charts for trade outcomes and discovered patterns."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Trade outcome distribution
    if "outcome" in trades.columns and not trades.empty:
        outcome_counts = trades["outcome"].value_counts()

        plt.figure(figsize=(8, 5))
        outcome_counts.plot(kind="bar")
        plt.title("Trade Outcome Distribution")
        plt.xlabel("Trade Outcome")
        plt.ylabel("Number of Trades")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_dir / "outcome_distribution.png")
        plt.close()

    # Chart 2: Net P&L by outcome
    if {"outcome", "net_pnl"}.issubset(trades.columns) and not trades.empty:
        pnl_data = trades.copy()
        pnl_data["net_pnl"] = pd.to_numeric(
            pnl_data["net_pnl"], errors="coerce"
        )
        pnl_data = pnl_data.dropna(subset=["net_pnl"])

        if not pnl_data.empty:
            pnl_by_outcome = pnl_data.groupby("outcome")["net_pnl"].sum()

            plt.figure(figsize=(8, 5))
            pnl_by_outcome.plot(kind="bar")
            plt.title("Total Net P&L by Trade Outcome")
            plt.xlabel("Trade Outcome")
            plt.ylabel("Total Net P&L")
            plt.xticks(rotation=0)
            plt.tight_layout()
            plt.savefig(output_dir / "pnl_by_outcome.png")
            plt.close()

    # Chart 3: Discovery and validation pattern comparison
    if (
        not patterns.empty
        and not validation_patterns.empty
        and "pattern" in patterns.columns
        and "pattern" in validation_patterns.columns
    ):
        comparison = patterns.merge(
            validation_patterns,
            on="pattern",
            how="inner",
            suffixes=("_discovery", "_validation")
        )

        discovery_column = (
            "win_rate_discovery"
            if "win_rate_discovery" in comparison.columns
            else "win_rate"
        )

        validation_column = (
            "win_rate_validation"
            if "win_rate_validation" in comparison.columns
            else "validation_win_rate"
        )

        if (
            discovery_column in comparison.columns
            and validation_column in comparison.columns
        ):
            comparison[discovery_column] = pd.to_numeric(
                comparison[discovery_column], errors="coerce"
            )
            comparison[validation_column] = pd.to_numeric(
                comparison[validation_column], errors="coerce"
            )
            comparison = comparison.dropna(
                subset=[discovery_column, validation_column]
            ).head(10)

            if not comparison.empty:
                chart_data = comparison.set_index("pattern")[
                    [discovery_column, validation_column]
                ]
                chart_data.plot(kind="bar", figsize=(11, 6))
                plt.title("Pattern Win Rate: Discovery vs Validation")
                plt.xlabel("Pattern")
                plt.ylabel("Win Rate (%)")
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
                plt.savefig(output_dir / "pattern_comparison.png")
                plt.close()


def generate_summary_report(
    trades,
    discovery_summary,
    validation_summary,
    patterns,
    validation_patterns,
    data_quality,
    output_file
):
    """Write the main findings and methodology to a text report."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "TRADE ANALYSIS REPORT",
        "=" * 50,
        "",
        "1. DATASET SUMMARY",
        f"Total analysed trades: {len(trades)}",
        ""
    ]

    if "outcome" in trades.columns:
        counts = trades["outcome"].value_counts()
        for outcome, count in counts.items():
            lines.append(f"{outcome}: {count}")

    lines.extend(["", "2. DISCOVERY PERFORMANCE"])

    if not discovery_summary.empty:
        lines.append(str(discovery_summary.to_string(index=False)))

    lines.extend(["", "3. VALIDATION PERFORMANCE"])

    if not validation_summary.empty:
        lines.append(str(validation_summary.to_string(index=False)))

    lines.extend(["", "4. DISCOVERED PATTERNS"])

    if patterns.empty:
        lines.append("No patterns met the minimum trade requirement.")
    else:
        lines.append(patterns.to_string(index=False))

    lines.extend(["", "5. VALIDATION OF PATTERNS"])

    if validation_patterns.empty:
        lines.append("No discovered patterns were available for validation.")
    else:
        lines.append(validation_patterns.to_string(index=False))

    lines.extend([
        "",
        "6. DATA QUALITY"
    ])

    for dataset_name, report in data_quality.items():
        lines.append(f"\n{dataset_name}:")
        for key, value in report.items():
            lines.append(f"{key}: {value}")

    lines.extend([
        "",
        "7. METHODOLOGY AND LIMITATIONS",
        "- Trades were split chronologically into discovery and validation sets.",
        "- Patterns were discovered using discovery data only.",
        "- Validation data was used to evaluate previously discovered patterns.",
        "- Pre-entry features were calculated using market data before entry.",
        "- MFE and MAE are estimates based on available candle high/low values.",
        "- Candle-level estimates may not capture the exact price path inside a candle.",
        "- Observed associations do not establish causation.",
        "- Small samples may produce unreliable patterns.",
        "",
        "END OF REPORT"
    ])

    output_file.write_text("\n".join(lines), encoding="utf-8")
