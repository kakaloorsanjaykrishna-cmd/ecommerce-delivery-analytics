
import logging
import pandas as pd

from config.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    LOG_DIR,
)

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
            LOG_DIR / "outlier_detection.log"
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# DATASET AND COLUMN CONFIGURATION
# =========================================================

ANALYSIS_COLUMNS = {
    "olist_order_items_dataset.csv": [
        "price",
        "freight_value",
    ],
    "olist_order_payments_dataset.csv": [
        "payment_value",
        "payment_installments",
    ],
    "olist_order_reviews_dataset.csv": [
        "review_score",
    ],
}


# =========================================================
# IQR OUTLIER DETECTION
# =========================================================

def detect_outliers(dataframe, column):

    values = pd.to_numeric(
        dataframe[column],
        errors="coerce",
    ).dropna()

    if values.empty:
        return {
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outlier_percentage": 0,
        }

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = values[
        (values < lower_bound)
        | (values > upper_bound)
    ]

    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower_bound, 4),
        "upper_bound": round(upper_bound, 4),
        "outlier_count": len(outliers),
        "outlier_percentage": round(
            len(outliers) / len(values) * 100,
            2,
        ),
    }


# =========================================================
# LOAD DATASETS
# =========================================================

def load_analysis_datasets():

    datasets = {}

    for filename in ANALYSIS_COLUMNS:

        path = RAW_DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        datasets[filename] = pd.read_csv(
            path,
            low_memory=False,
        )

    # Delivery duration from delivered orders
    orders_path = (
        PROCESSED_DATA_DIR
        / "delivery_features.csv"
    )

    if orders_path.exists():

        delivery_df = pd.read_csv(
            orders_path,
            usecols=["actual_delivery_days"],
        )

        datasets["delivery_features.csv"] = (
            delivery_df
        )

    return datasets


# =========================================================
# GENERATE OUTLIER REPORT
# =========================================================

def generate_outlier_report(datasets):

    results = []

    for dataset_name, dataframe in datasets.items():

        if dataset_name == "delivery_features.csv":

            columns = ["actual_delivery_days"]

        else:

            columns = ANALYSIS_COLUMNS[dataset_name]

        for column in columns:

            if column not in dataframe.columns:
                continue

            result = detect_outliers(
                dataframe,
                column,
            )

            results.append({
                "dataset": dataset_name,
                "column": column,
                "total_records": len(dataframe),
                **result,
            })

            logger.info(
                "%s | %s | Outliers: %s",
                dataset_name,
                column,
                result["outlier_count"],
            )

    return pd.DataFrame(results)


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 75)
    print("E-COMMERCE OUTLIER DETECTION")
    print("=" * 75)

    datasets = load_analysis_datasets()

    report = generate_outlier_report(
        datasets
    )

    print("\nOUTLIER ANALYSIS REPORT")
    print("=" * 75)

    print(
        report.to_string(index=False)
    )

    output_path = (
        REPORT_DIR / "outlier_detection_report.csv"
    )

    report.to_csv(
        output_path,
        index=False,
    )

    print("\nReport saved:", output_path)

    print("\nOUTLIER DETECTION COMPLETED")


if __name__ == "__main__":
    main()
