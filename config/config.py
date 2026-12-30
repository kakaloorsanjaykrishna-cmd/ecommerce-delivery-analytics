
from pathlib import Path
import logging


# =========================================================
# PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =========================================================
# PROJECT INFORMATION
# =========================================================

PROJECT_NAME = "E-Commerce Delivery Analytics"
PROJECT_VERSION = "1.0.0"
PROJECT_DESCRIPTION = (
    "End-to-end Data Science project for analyzing "
    "e-commerce delivery performance and predicting delays."
)


# =========================================================
# DATA DIRECTORIES
# =========================================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"


# =========================================================
# MODEL DIRECTORIES
# =========================================================

MODEL_DIR = PROJECT_ROOT / "models"

CLASSIFICATION_MODEL_DIR = MODEL_DIR / "classification"
REGRESSION_MODEL_DIR = MODEL_DIR / "regression"


# =========================================================
# REPORT DIRECTORIES
# =========================================================

REPORT_DIR = PROJECT_ROOT / "reports"

POWERBI_DIR = PROJECT_ROOT / "powerbi"
POWERBI_DATA_DIR = POWERBI_DIR / "data"
SCREENSHOT_DIR = POWERBI_DIR / "dashboard_screenshots"

LOG_DIR = PROJECT_ROOT / "logs"


# =========================================================
# IMPORTANT DATASET PATHS
# =========================================================

ORDERS_FILE = RAW_DATA_DIR / "olist_orders_dataset.csv"

CUSTOMERS_FILE = RAW_DATA_DIR / "olist_customers_dataset.csv"

ORDER_ITEMS_FILE = RAW_DATA_DIR / "olist_order_items_dataset.csv"

PRODUCTS_FILE = RAW_DATA_DIR / "olist_products_dataset.csv"

SELLERS_FILE = RAW_DATA_DIR / "olist_sellers_dataset.csv"

PAYMENTS_FILE = RAW_DATA_DIR / "olist_order_payments_dataset.csv"

REVIEWS_FILE = RAW_DATA_DIR / "olist_order_reviews_dataset.csv"

GEOLOCATION_FILE = RAW_DATA_DIR / "olist_geolocation_dataset.csv"

CATEGORY_TRANSLATION_FILE = (
    RAW_DATA_DIR / "product_category_name_translation.csv"
)


# =========================================================
# PROCESSED DATASETS
# =========================================================

DELIVERY_FEATURES_FILE = (
    PROCESSED_DATA_DIR / "delivery_features.csv"
)

COMBINED_PREDICTIONS_FILE = (
    REPORT_DIR / "combined_delivery_predictions.csv"
)

DASHBOARD_WORKBOOK_FILE = (
    POWERBI_DIR / "Ecommerce_Delivery_Analytics.xlsx"
)


# =========================================================
# MODEL SETTINGS
# =========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

VALIDATION_SIZE = 0.20

CLASSIFICATION_THRESHOLD = 0.50

TARGET_REGRESSION = "actual_delivery_days"

TARGET_CLASSIFICATION = "is_delayed"


# =========================================================
# LOGGING CONFIGURATION
# =========================================================

LOG_LEVEL = logging.INFO

LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

LOG_FILE = LOG_DIR / "project.log"


# =========================================================
# DIRECTORY INITIALIZATION
# =========================================================

REQUIRED_DIRECTORIES = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    CLASSIFICATION_MODEL_DIR,
    REGRESSION_MODEL_DIR,
    REPORT_DIR,
    POWERBI_DATA_DIR,
    SCREENSHOT_DIR,
    LOG_DIR,
]


def create_project_directories():
    """Create all required project directories."""

    for directory in REQUIRED_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)


def get_project_info():
    """Return basic project configuration."""

    return {
        "name": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "root": str(PROJECT_ROOT),
        "python_data_directory": str(DATA_DIR),
        "model_directory": str(MODEL_DIR),
        "report_directory": str(REPORT_DIR),
    }


if __name__ == "__main__":

    create_project_directories()

    print("=" * 60)
    print("PROJECT CONFIGURATION INITIALIZED")
    print("=" * 60)

    for key, value in get_project_info().items():
        print(f"{key.upper():25}: {value}")

    print("=" * 60)
    print("CONFIGURATION READY")
