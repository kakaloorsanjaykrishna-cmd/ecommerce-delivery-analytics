
import logging
import warnings

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from config.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    LOG_DIR,
)


# =========================================================
# WARNINGS
# =========================================================

warnings.filterwarnings("ignore", category=FutureWarning)


# =========================================================
# DIRECTORY INITIALIZATION
# =========================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOGGING CONFIGURATION
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "correlation_analysis.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger(__name__)


# =========================================================
# CONSTANTS
# =========================================================

FEATURE_DATASET = (
    PROCESSED_DATA_DIR / "delivery_features.csv"
)

EXCLUDED_COLUMNS = [
    "order_id",
    "customer_id",
    "customer_unique_id",
    "customer_zip_code_prefix",
]

TARGET_COLUMNS = [
    "actual_delivery_days",
    "estimated_delivery_days",
    "delivery_variance_days",
    "is_delayed",
]

MIN_CORRELATION = 0.05


# =========================================================
# LOAD FEATURE DATASET
# =========================================================

def load_data():

    logger.info("Loading feature-engineered dataset")

    if not FEATURE_DATASET.exists():

        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_DATASET}\n"
            "Run this command first:\n"
            "python -m src.features.feature_engineering"
        )

    dataframe = pd.read_csv(
        FEATURE_DATASET,
        low_memory=False,
    )

    if dataframe.empty:

        raise ValueError(
            "Feature dataset is empty."
        )

    logger.info(
        "Dataset loaded successfully | Shape: %s",
        dataframe.shape,
    )

    return dataframe


# =========================================================
# PREPARE NUMERICAL DATA
# =========================================================

def prepare_numerical_data(dataframe):

    logger.info("Preparing numerical features")

    numeric_data = dataframe.select_dtypes(
        include=["number", "bool"]
    ).copy()

    numeric_data = numeric_data.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore",
    )

    # Remove constant and entirely missing columns
    numeric_data = numeric_data.loc[
        :,
        numeric_data.nunique(dropna=True) > 1,
    ]

    # Replace infinite values
    numeric_data = numeric_data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Remove columns with no usable values
    numeric_data = numeric_data.dropna(
        axis=1,
        how="all",
    )

    if numeric_data.shape[1] < 2:

        raise ValueError(
            "At least two usable numerical features "
            "are required for correlation analysis."
        )

    logger.info(
        "Numerical features prepared: %s",
        numeric_data.shape[1],
    )

    return numeric_data


# =========================================================
# CALCULATE CORRELATION MATRICES
# =========================================================

def calculate_correlations(numeric_data):

    logger.info("Calculating Pearson correlations")

    pearson = numeric_data.corr(
        method="pearson",
        min_periods=2,
    )

    logger.info("Calculating Spearman correlations")

    spearman = numeric_data.corr(
        method="spearman",
        min_periods=2,
    )

    return pearson, spearman


# =========================================================
# GENERATE FEATURE PAIRS
# =========================================================

def generate_correlation_pairs(
    pearson,
    spearman,
):

    logger.info("Generating correlation pairs")

    results = []

    columns = pearson.columns

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            pearson_value = pearson.iloc[i, j]

            spearman_value = spearman.iloc[i, j]

            results.append({

                "feature_1": columns[i],

                "feature_2": columns[j],

                "pearson_correlation": pearson_value,

                "spearman_correlation": spearman_value,

            })

    pairs = pd.DataFrame(results)

    if pairs.empty:

        return pairs

    pairs["absolute_pearson"] = (
        pairs["pearson_correlation"].abs()
    )

    pairs = pairs.sort_values(
        by="absolute_pearson",
        ascending=False,
    ).reset_index(drop=True)

    return pairs


# =========================================================
# SAVE CORRELATION REPORTS
# =========================================================

def save_correlation_reports(
    pearson,
    spearman,
    pairs,
):

    logger.info("Saving correlation reports")

    pearson_path = (
        REPORT_DIR / "pearson_correlation.csv"
    )

    spearman_path = (
        REPORT_DIR / "spearman_correlation.csv"
    )

    pairs_path = (
        REPORT_DIR / "correlation_pairs.csv"
    )

    pearson.to_csv(
        pearson_path,
        index=True,
    )

    spearman.to_csv(
        spearman_path,
        index=True,
    )

    pairs.to_csv(
        pairs_path,
        index=False,
    )

    logger.info("Saved: %s", pearson_path)
    logger.info("Saved: %s", spearman_path)
    logger.info("Saved: %s", pairs_path)


# =========================================================
# CREATE CORRELATION HEATMAP
# =========================================================

def create_correlation_heatmap(
    correlation_matrix,
    title,
    output_filename,
):

    logger.info(
        "Creating heatmap: %s",
        title,
    )

    feature_count = len(correlation_matrix.columns)

    figure_size = max(
        12,
        min(24, feature_count * 0.65),
    )

    plt.figure(
        figsize=(figure_size, figure_size),
    )

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=False,
        linewidths=0.2,
        square=True,
        cbar_kws={
            "label": "Correlation Coefficient",
        },
    )

    plt.title(
        title,
        fontsize=17,
        fontweight="bold",
        pad=20,
    )

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.yticks(
        rotation=0,
    )

    plt.tight_layout()

    output_path = REPORT_DIR / output_filename

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "Heatmap saved: %s",
        output_path,
    )


# =========================================================
# CREATE TOP CORRELATION CHART
# =========================================================

def create_top_correlation_chart(pairs):

    if pairs.empty:
        logger.warning("No correlation pairs available")
        return

    filtered = pairs[
        pairs["absolute_pearson"] >= MIN_CORRELATION
    ].head(15).copy()

    if filtered.empty:
        logger.warning("No meaningful correlation pairs found")
        return

    filtered["label"] = (
        filtered["feature_1"]
        + " vs "
        + filtered["feature_2"]
    )

    filtered = filtered.sort_values(
        "pearson_correlation"
    )

    plt.figure(figsize=(12, 8))

    sns.barplot(
        data=filtered,
        x="pearson_correlation",
        y="label",
        hue="pearson_correlation",
        palette="coolwarm",
        legend=False,
    )

    plt.axvline(
        0,
        color="black",
        linewidth=0.8,
    )

    plt.title(
        "Top Feature Correlations",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel("Pearson Correlation")

    plt.ylabel("Feature Pairs")

    plt.tight_layout()

    output_path = (
        REPORT_DIR / "top_feature_correlations.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "Top correlation chart saved: %s",
        output_path,
    )


# =========================================================
# DISPLAY CORRELATION SUMMARY
# =========================================================

def display_correlation_summary(
    pearson,
    pairs,
):

    print("\n" + "=" * 85)
    print("CORRELATION ANALYSIS SUMMARY")
    print("=" * 85)

    print(
        "\nNumber of numerical features:",
        len(pearson.columns),
    )

    if pairs.empty:

        print("\nNo feature pairs available.")

        return

    positive = pairs.sort_values(
        "pearson_correlation",
        ascending=False,
    )

    negative = pairs.sort_values(
        "pearson_correlation",
        ascending=True,
    )

    print("\nTOP 10 POSITIVE CORRELATIONS")
    print("-" * 85)

    print(
        positive.head(10)[
            [
                "feature_1",
                "feature_2",
                "pearson_correlation",
                "spearman_correlation",
            ]
        ].to_string(index=False)
    )

    print("\nTOP 10 NEGATIVE CORRELATIONS")
    print("-" * 85)

    print(
        negative.head(10)[
            [
                "feature_1",
                "feature_2",
                "pearson_correlation",
                "spearman_correlation",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 85)


# =========================================================
# MAIN EXECUTION
# =========================================================

def main():

    print("\n" + "=" * 85)
    print("E-COMMERCE DELIVERY ANALYTICS")
    print("CORRELATION ANALYSIS")
    print("=" * 85)

    try:

        # Step 1: Load data
        dataframe = load_data()

        # Step 2: Prepare numerical features
        numeric_data = prepare_numerical_data(
            dataframe
        )

        # Step 3: Calculate correlations
        pearson, spearman = calculate_correlations(
            numeric_data
        )

        # Step 4: Generate feature pairs
        pairs = generate_correlation_pairs(
            pearson,
            spearman,
        )

        # Step 5: Save reports
        save_correlation_reports(
            pearson,
            spearman,
            pairs,
        )

        # Step 6: Create visualizations
        create_correlation_heatmap(
            pearson,
            "Pearson Correlation Matrix",
            "pearson_correlation_heatmap.png",
        )

        create_correlation_heatmap(
            spearman,
            "Spearman Correlation Matrix",
            "spearman_correlation_heatmap.png",
        )

        create_top_correlation_chart(
            pairs
        )

        # Step 7: Display summary
        display_correlation_summary(
            pearson,
            pairs,
        )

        print("\nReports generated successfully.")

        print(
            "Output directory:",
            REPORT_DIR,
        )

        print("\nCORRELATION ANALYSIS COMPLETED")

    except Exception:

        logger.exception(
            "Correlation analysis failed"
        )

        raise


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()
