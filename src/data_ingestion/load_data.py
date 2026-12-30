
from pathlib import Path
import logging

import pandas as pd

from config.config import (
    RAW_DATA_DIR,
    ORDERS_FILE,
    CUSTOMERS_FILE,
    ORDER_ITEMS_FILE,
    PRODUCTS_FILE,
    SELLERS_FILE,
    PAYMENTS_FILE,
    REVIEWS_FILE,
    GEOLOCATION_FILE,
    CATEGORY_TRANSLATION_FILE,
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
        logging.FileHandler(LOG_DIR / "data_ingestion.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# =========================================================
# DATASET REGISTRY
# =========================================================

DATASET_FILES = {
    "orders": ORDERS_FILE,
    "customers": CUSTOMERS_FILE,
    "order_items": ORDER_ITEMS_FILE,
    "products": PRODUCTS_FILE,
    "sellers": SELLERS_FILE,
    "payments": PAYMENTS_FILE,
    "reviews": REVIEWS_FILE,
    "geolocation": GEOLOCATION_FILE,
    "category_translation": CATEGORY_TRANSLATION_FILE,
}


# =========================================================
# LOAD SINGLE DATASET
# =========================================================

def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load one CSV dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    logger.info("Loading dataset: %s", file_path.name)

    dataframe = pd.read_csv(
        file_path,
        low_memory=False,
    )

    logger.info(
        "Loaded %s | Shape: %s",
        file_path.name,
        dataframe.shape,
    )

    return dataframe


# =========================================================
# LOAD ALL DATASETS
# =========================================================

def load_all_datasets() -> dict:
    """Load all nine Olist datasets."""

    datasets = {}

    for dataset_name, file_path in DATASET_FILES.items():

        datasets[dataset_name] = load_dataset(file_path)

    logger.info("=" * 60)
    logger.info("ALL DATASETS LOADED SUCCESSFULLY")
    logger.info("=" * 60)

    return datasets


# =========================================================
# DATASET SUMMARY
# =========================================================

def display_dataset_summary(
    datasets: dict,
) -> pd.DataFrame:
    """Display rows, columns and memory usage."""

    summary = []

    for name, dataframe in datasets.items():

        summary.append({
            "dataset": name,
            "rows": dataframe.shape[0],
            "columns": dataframe.shape[1],
            "memory_mb": round(
                dataframe.memory_usage(deep=True).sum()
                / (1024 * 1024),
                2,
            ),
        })

    summary_df = pd.DataFrame(summary)

    print("\nDATASET SUMMARY")
    print("=" * 75)
    print(summary_df.to_string(index=False))
    print("=" * 75)

    return summary_df


# =========================================================
# MAIN
# =========================================================

def main():

    print("\nE-COMMERCE DATA INGESTION")
    print("=" * 60)

    print(f"Raw data directory: {RAW_DATA_DIR}")

    datasets = load_all_datasets()

    summary = display_dataset_summary(datasets)

    print("\nTOTAL DATASETS:", len(datasets))

    print(
        "TOTAL RECORDS:",
        summary["rows"].sum(),
    )

    print("\nDATA INGESTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
