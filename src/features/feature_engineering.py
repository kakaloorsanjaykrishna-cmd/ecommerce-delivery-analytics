
import logging
import pandas as pd
import numpy as np

from config.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    LOG_DIR,
)

# =========================================================
# LOGGING
# =========================================================

LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "feature_engineering.log"
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# LOAD RAW DATASETS
# =========================================================

def load_datasets():

    logger.info("Loading Olist datasets")

    files = {
        "orders": "olist_orders_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "items": "olist_order_items_dataset.csv",
        "products": "olist_products_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "translation": "product_category_name_translation.csv",
    }

    datasets = {}

    for name, filename in files.items():

        path = RAW_DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing dataset: {path}"
            )

        datasets[name] = pd.read_csv(
            path,
            low_memory=False,
        )

    return datasets


# =========================================================
# AGGREGATE ORDER ITEMS
# =========================================================

def aggregate_items(items):

    result = items.groupby("order_id").agg(
        total_items=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight_value=("freight_value", "sum"),
        unique_sellers=("seller_id", "nunique"),
        first_purchase_date=("shipping_limit_date", "min"),
    ).reset_index()

    return result


# =========================================================
# AGGREGATE PAYMENTS
# =========================================================

def aggregate_payments(payments):

    result = payments.groupby("order_id").agg(
        total_payment_value=("payment_value", "sum"),
        payment_installments=("payment_installments", "max"),
        payment_methods=("payment_type", "nunique"),
    ).reset_index()

    return result


# =========================================================
# AGGREGATE PRODUCT CATEGORIES
# =========================================================

def aggregate_categories(
    items,
    products,
    translation,
):

    product_data = items.merge(
        products[
            ["product_id", "product_category_name"]
        ],
        on="product_id",
        how="left",
    )

    product_data = product_data.merge(
        translation,
        on="product_category_name",
        how="left",
    )

    category_column = (
        "product_category_name_english"
        if "product_category_name_english"
        in product_data.columns
        else "product_category_name"
    )

    result = product_data.groupby(
        "order_id"
    ).agg(
        dominant_category=(
            category_column,
            lambda x: (
                x.mode().iloc[0]
                if not x.mode().empty
                else "unknown"
            ),
        )
    ).reset_index()

    return result


# =========================================================
# BUILD BASE DATASET
# =========================================================

def build_delivery_dataset(datasets):

    logger.info("Building delivery dataset")

    orders = datasets["orders"].copy()

    customers = datasets["customers"].copy()

    items = datasets["items"].copy()

    products = datasets["products"].copy()

    payments = datasets["payments"].copy()

    translation = datasets["translation"].copy()

    # Convert timestamps
    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in date_columns:

        orders[column] = pd.to_datetime(
            orders[column],
            errors="coerce",
        )

    # Keep delivered orders
    orders = orders[
        orders["order_status"] == "delivered"
    ].copy()

    # Aggregate items and payments
    item_summary = aggregate_items(items)

    payment_summary = aggregate_payments(
        payments
    )

    category_summary = aggregate_categories(
        items,
        products,
        translation,
    )

    # Merge customer information
    dataset = orders.merge(
        customers,
        on="customer_id",
        how="left",
    )

    # Merge item information
    dataset = dataset.merge(
        item_summary,
        on="order_id",
        how="left",
    )

    # Merge payment information
    dataset = dataset.merge(
        payment_summary,
        on="order_id",
        how="left",
    )

    # Merge category information
    dataset = dataset.merge(
        category_summary,
        on="order_id",
        how="left",
    )

    # Remove rows without delivery timestamps
    dataset = dataset.dropna(
        subset=[
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
            "order_purchase_timestamp",
        ]
    )

    # Delivery features
    dataset["actual_delivery_days"] = (
        dataset["order_delivered_customer_date"]
        - dataset["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400

    dataset["estimated_delivery_days"] = (
        dataset["order_estimated_delivery_date"]
        - dataset["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400

    # Remove invalid durations
    dataset = dataset[
        (dataset["actual_delivery_days"] >= 0)
        & (dataset["estimated_delivery_days"] >= 0)
    ].copy()

    dataset["delivery_variance_days"] = (
        dataset["actual_delivery_days"]
        - dataset["estimated_delivery_days"]
    )

    dataset["is_delayed"] = (
        dataset["actual_delivery_days"]
        > dataset["estimated_delivery_days"]
    ).astype(int)

    # Calendar features
    dataset["purchase_year"] = (
        dataset["order_purchase_timestamp"].dt.year
    )

    dataset["purchase_month"] = (
        dataset["order_purchase_timestamp"].dt.month
    )

    dataset["purchase_day"] = (
        dataset["order_purchase_timestamp"].dt.day
    )

    dataset["purchase_day_of_week"] = (
        dataset["order_purchase_timestamp"].dt.dayofweek
    )

    dataset["purchase_hour"] = (
        dataset["order_purchase_timestamp"].dt.hour
    )

    dataset["purchase_quarter"] = (
        dataset["order_purchase_timestamp"].dt.quarter
    )

    dataset["is_weekend"] = (
        dataset["purchase_day_of_week"] >= 5
    ).astype(int)

    dataset["purchase_month_name"] = (
        dataset["order_purchase_timestamp"]
        .dt.month_name()
    )

    # Log useful information
    logger.info(
        "Final feature dataset shape: %s",
        dataset.shape,
    )

    return dataset


# =========================================================
# SAVE DATASET
# =========================================================

def save_dataset(dataset):

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        PROCESSED_DATA_DIR
        / "delivery_features.csv"
    )

    dataset.to_csv(
        output_path,
        index=False,
    )

    logger.info(
        "Feature dataset saved: %s",
        output_path,
    )

    return output_path


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 75)
    print("E-COMMERCE FEATURE ENGINEERING")
    print("=" * 75)

    datasets = load_datasets()

    feature_dataset = build_delivery_dataset(
        datasets
    )

    output_path = save_dataset(
        feature_dataset
    )

    print("\nFEATURE ENGINEERING SUMMARY")
    print("=" * 75)

    print("Dataset shape:", feature_dataset.shape)

    print(
        "Average actual delivery days:",
        round(
            feature_dataset[
                "actual_delivery_days"
            ].mean(),
            2,
        ),
    )

    print(
        "Average estimated delivery days:",
        round(
            feature_dataset[
                "estimated_delivery_days"
            ].mean(),
            2,
        ),
    )

    print(
        "Delayed orders:",
        int(
            feature_dataset["is_delayed"].sum()
        ),
    )

    print(
        "On-time orders:",
        int(
            (feature_dataset["is_delayed"] == 0).sum()
        ),
    )

    print("\nSaved:", output_path)

    print("\nFEATURE ENGINEERING COMPLETED")


if __name__ == "__main__":
    main()
