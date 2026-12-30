
import logging

import numpy as np
import pandas as pd
from scipy import stats

from config.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    LOG_DIR,
)


# =========================================================
# DIRECTORIES AND LOGGING
# =========================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "hypothesis_testing.log",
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

STATE_COLUMN = "customer_state"

DELIVERY_COLUMN = "actual_delivery_days"

MIN_STATE_ORDERS = 100

NUMBER_OF_STATES = 5

SIGNIFICANCE_LEVEL = 0.05

RANDOM_STATE = 42


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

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
        STATE_COLUMN,
        DELIVERY_COLUMN,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    dataframe[DELIVERY_COLUMN] = pd.to_numeric(
        dataframe[DELIVERY_COLUMN],
        errors="coerce",
    )

    dataframe = dataframe.dropna(
        subset=required_columns
    )

    dataframe = dataframe[
        dataframe[DELIVERY_COLUMN] >= 0
    ].copy()

    logger.info(
        "Loaded hypothesis testing dataset: %s",
        dataframe.shape,
    )

    return dataframe


# =========================================================
# SELECT TOP STATES
# =========================================================

def select_top_states(dataframe):

    state_counts = (
        dataframe[STATE_COLUMN]
        .value_counts()
    )

    eligible_states = state_counts[
        state_counts >= MIN_STATE_ORDERS
    ]

    selected_states = eligible_states.head(
        NUMBER_OF_STATES
    ).index.tolist()

    if len(selected_states) < 2:

        raise ValueError(
            "At least two eligible states are required."
        )

    logger.info(
        "Selected states: %s",
        selected_states,
    )

    return selected_states


# =========================================================
# NORMALITY TEST
# =========================================================

def perform_normality_test(dataframe):

    values = dataframe[DELIVERY_COLUMN].dropna()

    # Shapiro-Wilk is limited to 5,000 observations.
    sample_size = min(5000, len(values))

    sample = values.sample(
        n=sample_size,
        random_state=RANDOM_STATE,
    )

    statistic, p_value = stats.shapiro(sample)

    result = {
        "test": "Shapiro-Wilk",
        "sample_size": sample_size,
        "statistic": statistic,
        "p_value": p_value,
        "significant": p_value < SIGNIFICANCE_LEVEL,
        "interpretation": (
            "Evidence against normality"
            if p_value < SIGNIFICANCE_LEVEL
            else "Insufficient evidence against normality"
        ),
    }

    return result


# =========================================================
# KRUSKAL-WALLIS TEST
# =========================================================

def perform_kruskal_test(
    dataframe,
    selected_states,
):

    groups = []

    for state in selected_states:

        values = dataframe.loc[
            dataframe[STATE_COLUMN] == state,
            DELIVERY_COLUMN,
        ].dropna()

        groups.append(values)

    statistic, p_value = stats.kruskal(
        *groups
    )

    total_observations = sum(
        len(group)
        for group in groups
    )

    number_of_groups = len(groups)

    # Kruskal-Wallis epsilon-squared effect size
    epsilon_squared = (
        statistic - number_of_groups + 1
    ) / (
        total_observations - number_of_groups
    )

    epsilon_squared = max(
        0,
        epsilon_squared,
    )

    result = {
        "test": "Kruskal-Wallis",
        "groups": number_of_groups,
        "observations": total_observations,
        "statistic": statistic,
        "p_value": p_value,
        "epsilon_squared": epsilon_squared,
        "significant": p_value < SIGNIFICANCE_LEVEL,
        "interpretation": (
            "At least one state has a different delivery-time distribution"
            if p_value < SIGNIFICANCE_LEVEL
            else "No statistically significant difference detected"
        ),
    }

    return result


# =========================================================
# MANN-WHITNEY U TEST
# =========================================================

def perform_mann_whitney_test(
    dataframe,
    state_a,
    state_b,
):

    group_a = dataframe.loc[
        dataframe[STATE_COLUMN] == state_a,
        DELIVERY_COLUMN,
    ].dropna()

    group_b = dataframe.loc[
        dataframe[STATE_COLUMN] == state_b,
        DELIVERY_COLUMN,
    ].dropna()

    statistic, p_value = stats.mannwhitneyu(
        group_a,
        group_b,
        alternative="two-sided",
    )

    return {
        "test": "Mann-Whitney U",
        "state_a": state_a,
        "state_b": state_b,
        "sample_a": len(group_a),
        "sample_b": len(group_b),
        "statistic": statistic,
        "p_value": p_value,
        "significant": p_value < SIGNIFICANCE_LEVEL,
    }


# =========================================================
# SPEARMAN CORRELATION
# =========================================================

def perform_spearman_test(dataframe):

    statistic, p_value = stats.spearmanr(
        dataframe["actual_delivery_days"],
        dataframe["estimated_delivery_days"],
        nan_policy="omit",
    )

    return {
        "test": "Spearman Correlation",
        "feature_a": "actual_delivery_days",
        "feature_b": "estimated_delivery_days",
        "statistic": statistic,
        "p_value": p_value,
        "significant": p_value < SIGNIFICANCE_LEVEL,
    }


# =========================================================
# SAVE RESULTS
# =========================================================

def save_results(
    normality_result,
    kruskal_result,
    mann_whitney_result,
    spearman_result,
):

    results = []

    for result in [
        normality_result,
        kruskal_result,
        mann_whitney_result,
        spearman_result,
    ]:

        results.append({
            key: value
            for key, value in result.items()
            if not isinstance(value, (list, tuple))
        })

    report = pd.DataFrame(results)

    output_path = (
        REPORT_DIR / "hypothesis_testing_results.csv"
    )

    report.to_csv(
        output_path,
        index=False,
    )

    logger.info(
        "Hypothesis results saved: %s",
        output_path,
    )

    return report


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 80)
    print("E-COMMERCE STATISTICAL HYPOTHESIS TESTING")
    print("=" * 80)

    dataframe = load_data()

    selected_states = select_top_states(
        dataframe
    )

    # H1: Normality
    normality_result = perform_normality_test(
        dataframe
    )

    # H2: State delivery-time differences
    kruskal_result = perform_kruskal_test(
        dataframe,
        selected_states,
    )

    # Exploratory pairwise comparison
    mann_whitney_result = perform_mann_whitney_test(
        dataframe,
        selected_states[0],
        selected_states[1],
    )

    # H3: Actual vs estimated delivery association
    spearman_result = perform_spearman_test(
        dataframe
    )

    # Display results
    print("\nSELECTED STATES")
    print(selected_states)

    print("\nNORMALITY TEST")
    print(normality_result)

    print("\nKRUSKAL-WALLIS TEST")
    print(kruskal_result)

    print("\nMANN-WHITNEY U TEST")
    print(mann_whitney_result)

    print("\nSPEARMAN CORRELATION")
    print(spearman_result)

    report = save_results(
        normality_result,
        kruskal_result,
        mann_whitney_result,
        spearman_result,
    )

    print("\nFINAL RESULTS")
    print("=" * 80)

    print(
        report.to_string(index=False)
    )

    print("\nReport:", REPORT_DIR / "hypothesis_testing_results.csv")

    print("\nHYPOTHESIS TESTING COMPLETED")


if __name__ == "__main__":

    main()
