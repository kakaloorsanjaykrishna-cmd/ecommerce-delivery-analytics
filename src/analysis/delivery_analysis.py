
import logging
import pandas as pd
import numpy as np

from config.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    LOG_DIR,
)


# =========================================================
# LOGGING
# =========================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "delivery_analysis.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger(__name__)


# =========================================================
# CONFIGURATION
# =========================================================

DATA_FILE = (
    PROCESSED_DATA_DIR / "delivery_features.csv"
)


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    logger.info("Loading delivery feature dataset")

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run feature engineering first."
        )

    dataframe = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    required_columns = [
        "order_purchase_timestamp",
        "actual_delivery_days",
        "estimated_delivery_days",
        "delivery_variance_days",
        "is_delayed",
        "customer_state",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    dataframe["order_purchase_timestamp"] = (
        pd.to_datetime(
            dataframe["order_purchase_timestamp"],
            errors="coerce",
        )
    )

    dataframe = dataframe.dropna(
        subset=[
            "order_purchase_timestamp",
            "actual_delivery_days",
            "estimated_delivery_days",
            "customer_state",
        ]
    ).copy()

    logger.info(
        "Dataset loaded | Shape: %s",
        dataframe.shape,
    )

    return dataframe


# =========================================================
# OVERALL DELIVERY PERFORMANCE
# =========================================================

def calculate_overall_performance(dataframe):

    total_orders = len(dataframe)

    delayed_orders = int(
        dataframe["is_delayed"].sum()
    )

    on_time_orders = total_orders - delayed_orders

    summary = {
        "total_orders": total_orders,

        "on_time_orders": on_time_orders,

        "delayed_orders": delayed_orders,

        "on_time_rate_pct": round(
            on_time_orders / total_orders * 100,
            2,
        ) if total_orders else 0,

        "delay_rate_pct": round(
            delayed_orders / total_orders * 100,
            2,
        ) if total_orders else 0,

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

        "average_delivery_variance_days": round(
            dataframe["delivery_variance_days"].mean(),
            2,
        ),
    }

    return pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"],
    )


# =========================================================
# MONTHLY DELIVERY PERFORMANCE
# =========================================================

def calculate_monthly_performance(dataframe):

    df = dataframe.copy()

    df["purchase_month"] = (
        df["order_purchase_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = df.groupby(
        "purchase_month"
    ).agg(
        total_orders=("is_delayed", "size"),

        delayed_orders=("is_delayed", "sum"),

        average_actual_days=(
            "actual_delivery_days",
            "mean",
        ),

        average_estimated_days=(
            "estimated_delivery_days",
            "mean",
        ),

        average_variance_days=(
            "delivery_variance_days",
            "mean",
        ),
    ).reset_index()

    monthly["on_time_orders"] = (
        monthly["total_orders"]
        - monthly["delayed_orders"]
    )

    monthly["delay_rate_pct"] = (
        monthly["delayed_orders"]
        / monthly["total_orders"]
        * 100
    )

    monthly["on_time_rate_pct"] = (
        monthly["on_time_orders"]
        / monthly["total_orders"]
        * 100
    )

    return monthly.round(2)


# =========================================================
# STATE-WISE PERFORMANCE
# =========================================================

def calculate_state_performance(dataframe):

    state_summary = dataframe.groupby(
        "customer_state"
    ).agg(
        total_orders=("is_delayed", "size"),

        delayed_orders=("is_delayed", "sum"),

        average_actual_days=(
            "actual_delivery_days",
            "mean",
        ),

        average_estimated_days=(
            "estimated_delivery_days",
            "mean",
        ),

        average_variance_days=(
            "delivery_variance_days",
            "mean",
        ),
    ).reset_index()

    state_summary["delay_rate_pct"] = (
        state_summary["delayed_orders"]
        / state_summary["total_orders"]
        * 100
    )

    state_summary["on_time_rate_pct"] = (
        100 - state_summary["delay_rate_pct"]
    )

    state_summary = state_summary.sort_values(
        "total_orders",
        ascending=False,
    )

    return state_summary.round(2)


# =========================================================
# DELIVERY DURATION DISTRIBUTION
# =========================================================

def calculate_duration_distribution(dataframe):

    values = dataframe[
        "actual_delivery_days"
    ]

    distribution = pd.DataFrame({
        "statistic": [
            "count",
            "mean",
            "median",
            "standard_deviation",
            "minimum",
            "25_percentile",
            "50_percentile",
            "75_percentile",
            "maximum",
            "skewness",
        ],

        "value": [
            values.count(),
            values.mean(),
            values.median(),
            values.std(),
            values.min(),
            values.quantile(0.25),
            values.quantile(0.50),
            values.quantile(0.75),
            values.max(),
            values.skew(),
        ],
    })

    distribution["value"] = (
        distribution["value"].round(2)
    )

    return distribution


# =========================================================
# DELAY CATEGORY ANALYSIS
# =========================================================

def calculate_delay_categories(dataframe):

    df = dataframe.copy()

    conditions = [
        df["delivery_variance_days"] <= 0,

        df["delivery_variance_days"].between(
            0.000001, 3
        ),

        df["delivery_variance_days"].between(
            3, 7
        ),

        df["delivery_variance_days"] > 7,
    ]

    labels = [
        "On Time or Early",
        "Delayed 1-3 Days",
        "Delayed 3-7 Days",
        "Delayed More Than 7 Days",
    ]

    df["delay_category"] = np.select(
        conditions,
        labels,
        default="Unknown",
    )

    result = df["delay_category"].value_counts(
        dropna=False
    ).reset_index()

    result.columns = [
        "delay_category",
        "order_count",
    ]

    result["percentage"] = (
        result["order_count"]
        / len(df)
        * 100
    ).round(2)

    return result


# =========================================================
# SAVE REPORTS
# =========================================================

def save_reports(reports):

    for name, dataframe in reports.items():

        output_path = (
            REPORT_DIR / f"{name}.csv"
        )

        dataframe.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Report saved: %s",
            output_path,
        )


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 85)
    print("E-COMMERCE DELIVERY PERFORMANCE ANALYSIS")
    print("=" * 85)

    dataframe = load_data()

    reports = {
        "overall_delivery_performance": (
            calculate_overall_performance(dataframe)
        ),

        "monthly_delivery_performance": (
            calculate_monthly_performance(dataframe)
        ),

        "state_delivery_performance": (
            calculate_state_performance(dataframe)
        ),

        "delivery_duration_distribution": (
            calculate_duration_distribution(dataframe)
        ),

        "delay_category_analysis": (
            calculate_delay_categories(dataframe)
        ),
    }

    save_reports(reports)

    print("\nOVERALL PERFORMANCE")
    print("=" * 85)

    print(
        reports[
            "overall_delivery_performance"
        ].to_string(index=False)
    )

    print("\nMONTHLY PERFORMANCE PREVIEW")
    print("=" * 85)

    print(
        reports[
            "monthly_delivery_performance"
        ].head(12).to_string(index=False)
    )

    print("\nTOP 10 STATES BY ORDER VOLUME")
    print("=" * 85)

    print(
        reports[
            "state_delivery_performance"
        ].head(10).to_string(index=False)
    )

    print("\nDELAY CATEGORY ANALYSIS")
    print("=" * 85)

    print(
        reports[
            "delay_category_analysis"
        ].to_string(index=False)
    )

    print("\nReports saved in:", REPORT_DIR)

    print("\nDELIVERY PERFORMANCE ANALYSIS COMPLETED")


if __name__ == "__main__":

    main()
