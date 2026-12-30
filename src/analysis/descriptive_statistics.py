
import logging
import pandas as pd

from config.config import (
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
            LOG_DIR / "descriptive_statistics.log"
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# LOAD FEATURE DATASET
# =========================================================

def load_feature_dataset():

    path = (
        PROCESSED_DATA_DIR
        / "delivery_features.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            "Feature dataset not found. "
            "Run feature_engineering.py first."
        )

    dataframe = pd.read_csv(
        path,
        low_memory=False,
    )

    logger.info(
        "Dataset loaded | Shape: %s",
        dataframe.shape,
    )

    return dataframe


# =========================================================
# DESCRIPTIVE STATISTICS
# =========================================================

def calculate_descriptive_statistics(dataframe):

    numeric_data = dataframe.select_dtypes(
        include=["number"]
    )

    statistics = numeric_data.describe().T

    statistics["median"] = numeric_data.median()

    statistics["variance"] = numeric_data.var()

    statistics["mode"] = numeric_data.mode().iloc[0]

    statistics["skewness"] = numeric_data.skew()

    statistics["kurtosis"] = numeric_data.kurtosis()

    return statistics.reset_index(
        names="feature"
    )


# =========================================================
# CATEGORICAL SUMMARY
# =========================================================

def calculate_categorical_summary(dataframe):

    categorical_columns = dataframe.select_dtypes(
        include=["object", "string"]
    ).columns

    results = []

    for column in categorical_columns:

        results.append({
            "feature": column,
            "unique_values": dataframe[column].nunique(),
            "most_frequent": (
                dataframe[column].mode().iloc[0]
                if not dataframe[column].mode().empty
                else None
            ),
            "missing_values": dataframe[column].isna().sum(),
        })

    return pd.DataFrame(results)


# =========================================================
# DELIVERY SUMMARY
# =========================================================

def calculate_delivery_summary(dataframe):

    summary = {
        "total_orders": len(dataframe),

        "average_actual_delivery_days": round(
            dataframe["actual_delivery_days"].mean(),
            2,
        ),

        "median_actual_delivery_days": round(
            dataframe["actual_delivery_days"].median(),
            2,
        ),

        "average_estimated_delivery_days": round(
            dataframe["estimated_delivery_days"].mean(),
            2,
        ),

        "delayed_orders": int(
            dataframe["is_delayed"].sum()
        ),

        "on_time_orders": int(
            (dataframe["is_delayed"] == 0).sum()
        ),

        "delay_rate_percentage": round(
            dataframe["is_delayed"].mean() * 100,
            2,
        ),

        "average_delivery_variance": round(
            dataframe["delivery_variance_days"].mean(),
            2,
        ),
    }

    return pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"],
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 75)
    print("E-COMMERCE DESCRIPTIVE STATISTICS")
    print("=" * 75)

    dataframe = load_feature_dataset()

    numerical_report = calculate_descriptive_statistics(
        dataframe
    )

    categorical_report = calculate_categorical_summary(
        dataframe
    )

    delivery_report = calculate_delivery_summary(
        dataframe
    )

    # Save reports
    numerical_report.to_csv(
        REPORT_DIR / "numerical_statistics.csv",
        index=False,
    )

    categorical_report.to_csv(
        REPORT_DIR / "categorical_statistics.csv",
        index=False,
    )

    delivery_report.to_csv(
        REPORT_DIR / "delivery_summary.csv",
        index=False,
    )

    print("\nDATASET INFORMATION")
    print("=" * 75)

    print("Rows:", len(dataframe))
    print("Columns:", len(dataframe.columns))

    print("\nDELIVERY SUMMARY")
    print("=" * 75)

    print(
        delivery_report.to_string(index=False)
    )

    print("\nNUMERICAL STATISTICS")
    print("=" * 75)

    print(
        numerical_report.head(15).to_string(
            index=False
        )
    )

    print("\nReports saved in:", REPORT_DIR)

    print("\nDESCRIPTIVE STATISTICS COMPLETED")


if __name__ == "__main__":
    main()
