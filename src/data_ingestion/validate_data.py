
import logging
import pandas as pd

from config.config import LOG_DIR
from src.data_ingestion.load_data import (
    load_all_datasets,
)

# =========================================================
# LOGGING
# =========================================================

LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "data_validation.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# EXPECTED PRIMARY KEYS
# =========================================================

PRIMARY_KEYS = {
    "orders": "order_id",
    "customers": "customer_id",
    "products": "product_id",
    "sellers": "seller_id",
    "order_items": None,
    "payments": None,
    "reviews": None,
    "geolocation": None,
    "category_translation": "product_category_name",
}


# =========================================================
# VALIDATE SINGLE DATASET
# =========================================================

def validate_dataset(name, dataframe):

    logger.info("Validating dataset: %s", name)

    results = {
        "dataset": name,
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "missing_cells": int(dataframe.isnull().sum().sum()),
        "missing_percentage": round(
            dataframe.isnull().sum().sum()
            / (dataframe.shape[0] * dataframe.shape[1])
            * 100,
            2,
        ),
    }

    primary_key = PRIMARY_KEYS.get(name)

    if primary_key and primary_key in dataframe.columns:

        results["primary_key"] = primary_key

        results["primary_key_missing"] = int(
            dataframe[primary_key].isnull().sum()
        )

        results["primary_key_duplicates"] = int(
            dataframe[primary_key].duplicated().sum()
        )

    else:

        results["primary_key"] = "Composite/Not configured"
        results["primary_key_missing"] = None
        results["primary_key_duplicates"] = None

    return results


# =========================================================
# VALIDATE ALL DATASETS
# =========================================================

def validate_all_datasets(datasets):

    validation_results = []

    for name, dataframe in datasets.items():

        result = validate_dataset(name, dataframe)

        validation_results.append(result)

    return pd.DataFrame(validation_results)


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 70)
    print("E-COMMERCE DATA QUALITY VALIDATION")
    print("=" * 70)

    datasets = load_all_datasets()

    validation_report = validate_all_datasets(datasets)

    print("\nDATA QUALITY REPORT")
    print("=" * 70)

    print(
        validation_report.to_string(index=False)
    )

    output_path = (
        LOG_DIR / "data_validation_report.csv"
    )

    validation_report.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("DATA VALIDATION COMPLETED")
    print(f"Report saved: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
