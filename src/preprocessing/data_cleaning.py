
import logging
import pandas as pd

from config.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    LOG_DIR,
)

from src.data_ingestion.load_data import load_all_datasets


# =========================================================
# LOGGING
# =========================================================

LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "data_cleaning.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# DATE COLUMNS
# =========================================================

DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": [
        "shipping_limit_date",
    ],
    "reviews": [
        "review_creation_date",
        "review_answer_timestamp",
    ],
}


# =========================================================
# CLEAN SINGLE DATASET
# =========================================================

def clean_dataset(name, dataframe):

    logger.info("Cleaning dataset: %s", name)

    df = dataframe.copy()

    # Remove exact duplicate rows
    initial_rows = len(df)

    df = df.drop_duplicates()

    duplicates_removed = initial_rows - len(df)

    # Convert date columns
    for column in DATE_COLUMNS.get(name, []):

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce",
            )

    # Standardize text columns
    text_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for column in text_columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        df[column] = df[column].replace(
            {"": pd.NA}
        )

    # Remove records with missing essential identifiers
    essential_ids = {
        "orders": ["order_id"],
        "customers": ["customer_id"],
        "products": ["product_id"],
        "sellers": ["seller_id"],
        "order_items": [
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
        ],
        "payments": [
            "order_id",
            "payment_sequential",
        ],
        "reviews": [
            "review_id",
            "order_id",
        ],
        "geolocation": [
            "geolocation_zip_code_prefix",
        ],
        "category_translation": [
            "product_category_name",
        ],
    }

    for column in essential_ids.get(name, []):

        if column in df.columns:

            before = len(df)

            df = df.dropna(
                subset=[column]
            )

            removed = before - len(df)

            if removed:
                logger.warning(
                    "%s: Removed %s rows with missing %s",
                    name,
                    removed,
                    column,
                )

    logger.info(
        "%s cleaned | Initial: %s | Final: %s | Duplicates removed: %s",
        name,
        initial_rows,
        len(df),
        duplicates_removed,
    )

    return df


# =========================================================
# CLEAN ALL DATASETS
# =========================================================

def clean_all_datasets(datasets):

    cleaned_datasets = {}

    for name, dataframe in datasets.items():

        cleaned_datasets[name] = clean_dataset(
            name,
            dataframe,
        )

    return cleaned_datasets


# =========================================================
# SAVE CLEANED DATASETS
# =========================================================

def save_cleaned_datasets(datasets):

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, dataframe in datasets.items():

        output_path = (
            PROCESSED_DATA_DIR / f"{name}_cleaned.csv"
        )

        dataframe.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Saved cleaned dataset: %s",
            output_path,
        )


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 70)
    print("E-COMMERCE DATA CLEANING")
    print("=" * 70)

    datasets = load_all_datasets()

    cleaned_datasets = clean_all_datasets(
        datasets
    )

    save_cleaned_datasets(
        cleaned_datasets
    )

    print("\nCLEANING SUMMARY")
    print("=" * 70)

    for name, dataframe in cleaned_datasets.items():

        print(
            f"{name:25} | "
            f"Rows: {len(dataframe):10,} | "
            f"Columns: {len(dataframe.columns):3}"
        )

    print("=" * 70)
    print("DATA CLEANING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
