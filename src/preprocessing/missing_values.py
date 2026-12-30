
import logging
import pandas as pd

from config.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    LOG_DIR,
)

from src.data_ingestion.load_data import DATASET_FILES


# =========================================================
# LOGGING
# =========================================================

LOG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "missing_value_analysis.log"
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# LOAD CLEANED DATASETS
# =========================================================

def load_cleaned_datasets():

    datasets = {}

    for name in DATASET_FILES:

        path = (
            PROCESSED_DATA_DIR
            / f"{name}_cleaned.csv"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Cleaned dataset not found: {path}. "
                "Run the data cleaning module first."
            )

        datasets[name] = pd.read_csv(
            path,
            low_memory=False,
        )

        logger.info(
            "Loaded %s | Shape: %s",
            name,
            datasets[name].shape,
        )

    return datasets


# =========================================================
# ANALYZE MISSING VALUES
# =========================================================

def analyze_missing_values(name, dataframe):

    total_rows = len(dataframe)
    results = []

    for column in dataframe.columns:

        missing_count = int(
            dataframe[column].isna().sum()
        )

        missing_percentage = (
            missing_count / total_rows * 100
            if total_rows > 0
            else 0
        )

        if missing_percentage == 0:
            severity = "No Missing Values"

        elif missing_percentage < 5:
            severity = "Low"

        elif missing_percentage < 30:
            severity = "Moderate"

        elif missing_percentage < 60:
            severity = "High"

        else:
            severity = "Critical"

        results.append({
            "dataset": name,
            "column": column,
            "total_rows": total_rows,
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_percentage, 2
            ),
            "severity": severity,
        })

    return results


# =========================================================
# GENERATE COMPLETE REPORT
# =========================================================

def generate_missing_value_report(datasets):

    all_results = []

    for name, dataframe in datasets.items():

        results = analyze_missing_values(
            name,
            dataframe,
        )

        all_results.extend(results)

    report = pd.DataFrame(all_results)

    report = report.sort_values(
        by=[
            "missing_percentage",
            "dataset",
        ],
        ascending=[False, True],
    )

    return report


# =========================================================
# DISPLAY SUMMARY
# =========================================================

def display_summary(report):

    print("\nMISSING VALUE ANALYSIS")
    print("=" * 85)

    print(
        report[
            report["missing_count"] > 0
        ].to_string(index=False)
    )

    print("\nSEVERITY SUMMARY")
    print("=" * 85)

    print(
        report.groupby("severity")[
            "column"
        ].count().to_string()
    )

    print("\nTOTAL MISSING CELLS:")

    print(
        f"{report['missing_count'].sum():,}"
    )

    print("=" * 85)


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 85)
    print("E-COMMERCE MISSING VALUE ANALYSIS")
    print("=" * 85)

    datasets = load_cleaned_datasets()

    report = generate_missing_value_report(
        datasets
    )

    display_summary(report)

    output_path = (
        REPORT_DIR / "missing_value_report.csv"
    )

    report.to_csv(
        output_path,
        index=False,
    )

    print(
        f"\nReport saved: {output_path}"
    )

    print(
        "\nMISSING VALUE ANALYSIS COMPLETED"
    )


if __name__ == "__main__":
    main()
