
import logging

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from config.config import (
    PROCESSED_DATA_DIR,
    REPORT_DIR,
)

# =========================================================
# CONFIGURATION
# =========================================================

DATA_FILE = PROCESSED_DATA_DIR / "delivery_features.csv"

OUTPUT_DIR = REPORT_DIR / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="viridis")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "delivery_features.csv not found. "
            "Run feature engineering first."
        )

    df = pd.read_csv(DATA_FILE, low_memory=False)

    required = [
        "order_purchase_timestamp",
        "actual_delivery_days",
        "estimated_delivery_days",
        "delivery_variance_days",
        "is_delayed",
        "customer_state",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["order_purchase_timestamp"] = pd.to_datetime(
        df["order_purchase_timestamp"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "order_purchase_timestamp",
            "actual_delivery_days",
            "estimated_delivery_days",
            "customer_state",
        ],
    ).copy()

    df["purchase_month"] = (
        df["order_purchase_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    return df


# =========================================================
# SAVE CHART
# =========================================================

def save_chart(filename):

    path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("Saved chart: %s", path)


# =========================================================
# 1. MONTHLY ORDER VOLUME
# =========================================================

def plot_monthly_orders(df):

    monthly = (
        df.groupby("purchase_month")
        .size()
        .reset_index(name="orders")
    )

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=monthly,
        x="purchase_month",
        y="orders",
        marker="o",
        linewidth=2,
    )

    plt.title(
        "Monthly E-Commerce Order Volume",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel("Purchase Month")
    plt.ylabel("Number of Orders")
    plt.xticks(rotation=45)

    save_chart("monthly_order_volume.png")


# =========================================================
# 2. MONTHLY DELAY RATE
# =========================================================

def plot_monthly_delay_rate(df):

    monthly = (
        df.groupby("purchase_month")
        .agg(
            total_orders=("is_delayed", "size"),
            delayed_orders=("is_delayed", "sum"),
        )
        .reset_index()
    )

    monthly["delay_rate_pct"] = (
        monthly["delayed_orders"]
        / monthly["total_orders"]
        * 100
    )

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=monthly,
        x="purchase_month",
        y="delay_rate_pct",
        marker="o",
        linewidth=2,
    )

    plt.title(
        "Monthly Delivery Delay Rate",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel("Purchase Month")
    plt.ylabel("Delayed Orders (%)")
    plt.xticks(rotation=45)

    save_chart("monthly_delay_rate.png")


# =========================================================
# 3. ACTUAL VS ESTIMATED DELIVERY TIME
# =========================================================

def plot_actual_vs_estimated(df):

    comparison = pd.DataFrame({
        "Delivery Type": [
            "Actual Delivery",
            "Estimated Delivery",
        ],

        "Days": [
            df["actual_delivery_days"].mean(),
            df["estimated_delivery_days"].mean(),
        ],
    })

    plt.figure(figsize=(9, 6))

    sns.barplot(
        data=comparison,
        x="Delivery Type",
        y="Days",
    )

    plt.title(
        "Actual vs Estimated Delivery Time",
        fontsize=16,
        fontweight="bold",
    )

    plt.ylabel("Average Delivery Days")

    save_chart("actual_vs_estimated_delivery.png")


# =========================================================
# 4. STATE-WISE DELIVERY PERFORMANCE
# =========================================================

def plot_state_performance(df):

    state = (
        df.groupby("customer_state")
        .agg(
            total_orders=("is_delayed", "size"),
            delayed_orders=("is_delayed", "sum"),
        )
        .reset_index()
    )

    state["delay_rate_pct"] = (
        state["delayed_orders"]
        / state["total_orders"]
        * 100
    )

    state = state.sort_values(
        "total_orders",
        ascending=False,
    ).head(15)

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=state,
        x="delay_rate_pct",
        y="customer_state",
    )

    plt.title(
        "Delivery Delay Rate - Top 15 States by Order Volume",
        fontsize=15,
        fontweight="bold",
    )

    plt.xlabel("Delay Rate (%)")
    plt.ylabel("Brazilian State")

    save_chart("state_delivery_performance.png")


# =========================================================
# 5. DELIVERY DURATION DISTRIBUTION
# =========================================================

def plot_delivery_distribution(df):

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=df,
        x="actual_delivery_days",
        bins=40,
        kde=True,
    )

    plt.title(
        "Distribution of Actual Delivery Duration",
        fontsize=16,
        fontweight="bold",
    )

    plt.xlabel("Actual Delivery Days")
    plt.ylabel("Number of Orders")

    save_chart("delivery_duration_distribution.png")


# =========================================================
# 6. DELAY CATEGORY DISTRIBUTION
# =========================================================

def plot_delay_categories(df):

    categories = pd.Series(
        "On Time or Early",
        index=df.index,
    )

    variance = df["delivery_variance_days"]

    categories.loc[variance > 0] = "Delayed 1-3 Days"
    categories.loc[variance > 3] = "Delayed 3-7 Days"
    categories.loc[variance > 7] = "Delayed More Than 7 Days"

    counts = (
        categories.value_counts()
        .rename_axis("delay_category")
        .reset_index(name="orders")
    )

    plt.figure(figsize=(10, 7))

    plt.pie(
        counts["orders"],
        labels=counts["delay_category"],
        autopct="%1.1f%%",
        startangle=90,
    )

    plt.title(
        "Delivery Delay Category Distribution",
        fontsize=15,
        fontweight="bold",
    )

    save_chart("delay_category_distribution.png")


# =========================================================
# 7. CORRELATION HEATMAP
# =========================================================

def plot_correlation_heatmap(df):

    columns = [
        "actual_delivery_days",
        "estimated_delivery_days",
        "delivery_variance_days",
        "is_delayed",
    ]

    correlation = df[columns].corr(method="pearson")

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title(
        "Delivery Metrics Correlation Heatmap",
        fontsize=15,
        fontweight="bold",
    )

    save_chart("delivery_correlation_heatmap.png")


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 70)
    print("DELIVERY DATA VISUALIZATION")
    print("=" * 70)

    df = load_data()

    print("Dataset shape:", df.shape)

    charts = [
        ("Monthly Order Volume", plot_monthly_orders),
        ("Monthly Delay Rate", plot_monthly_delay_rate),
        ("Actual vs Estimated", plot_actual_vs_estimated),
        ("State Performance", plot_state_performance),
        ("Delivery Distribution", plot_delivery_distribution),
        ("Delay Categories", plot_delay_categories),
        ("Correlation Heatmap", plot_correlation_heatmap),
    ]

    for name, function in charts:

        print(f"\nGenerating: {name}")

        function(df)

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETED")
    print("Output directory:", OUTPUT_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
