
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import date
import sys

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    REPORT_DIR,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="E-Commerce Delivery Analytics",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 1.5rem;
    }

    h1, h2, h3 {
        color: #14213d;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# PATHS
# =========================================================

DATA_FILE = (
    PROCESSED_DATA_DIR
    / "delivery_features.csv"
)

CLASSIFICATION_DIR = (
    MODEL_DIR / "classification"
)

REGRESSION_DIR = (
    MODEL_DIR / "regression"
)

CLASSIFICATION_MODEL = (
    CLASSIFICATION_DIR
    / "best_delivery_delay_model.joblib"
)

CLASSIFICATION_METADATA = (
    CLASSIFICATION_DIR
    / "model_metadata.joblib"
)

REGRESSION_MODEL = (
    REGRESSION_DIR
    / "best_delivery_time_model.joblib"
)

CLASSIFICATION_REPORT = (
    REPORT_DIR
    / "classification"
    / "delivery_delay_model_comparison.csv"
)

REGRESSION_REPORT = (
    REPORT_DIR
    / "delivery_time_model_comparison.csv"
)

CLASSIFICATION_TEST_METRICS = (
    REPORT_DIR
    / "classification"
    / "best_delivery_delay_test_metrics.csv"
)

CLASSIFICATION_IMPORTANCE = (
    REPORT_DIR
    / "classification"
    / "delivery_delay_feature_importance.csv"
)

CLASSIFICATION_MATRIX = (
    REPORT_DIR
    / "classification"
    / "best_model_confusion_matrix.csv"
)


# =========================================================
# MODEL FEATURES
# Must match delivery_delay_prediction.py
# =========================================================

CLASSIFICATION_FEATURES = [
    "customer_state",
    "total_items",
    "total_price",
    "total_freight_value",
    "total_payment_value",
    "payment_installments",
    "payment_methods",
    "dominant_category",
    "estimated_delivery_days",
    "purchase_year",
    "purchase_month",
    "purchase_day",
    "purchase_day_of_week",
    "purchase_hour",
    "purchase_quarter",
    "is_weekend",
]


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    if not DATA_FILE.exists():
        return None

    data = pd.read_csv(
        DATA_FILE,
        low_memory=False
    )

    if "order_purchase_timestamp" in data.columns:

        data["order_purchase_timestamp"] = pd.to_datetime(
            data["order_purchase_timestamp"],
            errors="coerce"
        )

    return data


# =========================================================
# LOAD CLASSIFICATION MODEL AND METADATA
# =========================================================

@st.cache_resource
def load_classification_model():

    model = None
    metadata = {}

    if CLASSIFICATION_MODEL.exists():

        model = joblib.load(
            CLASSIFICATION_MODEL
        )

    if CLASSIFICATION_METADATA.exists():

        metadata = joblib.load(
            CLASSIFICATION_METADATA
        )

    return model, metadata


# =========================================================
# LOAD REGRESSION MODEL
# =========================================================

@st.cache_resource
def load_regression_model():

    if REGRESSION_MODEL.exists():

        return joblib.load(
            REGRESSION_MODEL
        )

    return None


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_decision_threshold(metadata):

    default_threshold = 0.630353

    if not isinstance(metadata, dict):
        return default_threshold

    threshold = metadata.get(
        "threshold",
        metadata.get(
            "decision_threshold",
            default_threshold
        )
    )

    try:

        threshold = float(threshold)

        if 0 <= threshold <= 1:
            return threshold

    except (TypeError, ValueError):
        pass

    return default_threshold


def format_number(value, decimals=2):

    if pd.isna(value):
        return "N/A"

    return f"{value:,.{decimals}f}"


def show_chart(fig):

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# HEADER
# =========================================================

st.title("📦 E-Commerce Delivery Analytics")

st.caption(
    "Data-driven delivery performance monitoring "
    "and machine learning prediction platform"
)

st.divider()


# =========================================================
# DATA AVAILABILITY
# =========================================================

df = load_data()

if df is None:

    st.error(
        "Delivery feature dataset not found. "
        "Run feature engineering first."
    )

    st.stop()


required_columns = [
    "actual_delivery_days",
    "estimated_delivery_days",
    "delivery_variance_days",
    "is_delayed",
    "customer_state",
    "order_purchase_timestamp",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    st.error(
        f"Missing dataset columns: {missing_columns}"
    )

    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Delivery Analysis",
        "Data Visualization",
        "Model Performance",
        "Delivery Prediction",
    ],
)

st.sidebar.divider()

st.sidebar.info(
    "Dataset: Olist Brazilian E-Commerce"
)

st.sidebar.metric(
    "Total Dataset Records",
    f"{len(df):,}"
)

st.sidebar.caption(
    "Machine Learning: XGBoost, Random Forest, "
    "Logistic Regression"
)


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Business Overview")

    total_orders = len(df)

    delayed_orders = int(
        df["is_delayed"].sum()
    )

    on_time_orders = (
        total_orders - delayed_orders
    )

    delay_rate = (
        delayed_orders / total_orders * 100
        if total_orders else 0
    )

    on_time_rate = (
        on_time_orders / total_orders * 100
        if total_orders else 0
    )

    average_delivery = (
        df["actual_delivery_days"].mean()
    )

    average_estimated = (
        df["estimated_delivery_days"].mean()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Orders",
        f"{total_orders:,}"
    )

    col2.metric(
        "Delayed Orders",
        f"{delayed_orders:,}"
    )

    col3.metric(
        "Delay Rate",
        f"{delay_rate:.2f}%"
    )

    col4.metric(
        "Average Delivery",
        f"{average_delivery:.2f} days"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Delivery Status")

        status = pd.DataFrame({
            "Status": [
                "On Time / Early",
                "Delayed",
            ],
            "Orders": [
                on_time_orders,
                delayed_orders,
            ],
        })

        fig = px.pie(
            status,
            names="Status",
            values="Orders",
            title="Delivery Status Distribution",
            hole=0.45,
        )

        show_chart(fig)

    with col2:

        st.subheader("Delivery Duration")

        comparison = pd.DataFrame({
            "Delivery Type": [
                "Actual",
                "Estimated",
            ],
            "Days": [
                average_delivery,
                average_estimated,
            ],
        })

        fig = px.bar(
            comparison,
            x="Delivery Type",
            y="Days",
            title="Actual vs Estimated Delivery",
            text_auto=".2f",
        )

        show_chart(fig)

    st.divider()

    st.subheader("Key Business Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "On-Time Orders",
        f"{on_time_orders:,}"
    )

    col2.metric(
        "On-Time Delivery Rate",
        f"{on_time_rate:.2f}%"
    )

    col3.metric(
        "Average Estimated Delivery",
        f"{average_estimated:.2f} days"
    )


# =========================================================
# DELIVERY ANALYSIS
# =========================================================

elif page == "Delivery Analysis":

    st.header("Delivery Performance Analysis")

    working_df = df.copy()

    working_df["purchase_month"] = (
        working_df["order_purchase_timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = working_df.groupby(
        "purchase_month"
    ).agg(
        total_orders=("is_delayed", "size"),
        delayed_orders=("is_delayed", "sum"),
        average_delivery_days=(
            "actual_delivery_days",
            "mean"
        ),
    ).reset_index()

    monthly["delay_rate"] = (
        monthly["delayed_orders"]
        / monthly["total_orders"]
        * 100
    )

    st.subheader("Monthly Order Volume")

    fig = px.line(
        monthly,
        x="purchase_month",
        y="total_orders",
        markers=True,
        title="Monthly Order Volume",
    )

    show_chart(fig)

    st.subheader("Monthly Delay Rate")

    fig = px.line(
        monthly,
        x="purchase_month",
        y="delay_rate",
        markers=True,
        title="Monthly Delay Rate",
    )

    show_chart(fig)

    st.subheader("State-wise Delivery Performance")

    state = working_df.groupby(
        "customer_state"
    ).agg(
        orders=("is_delayed", "size"),
        delayed=("is_delayed", "sum"),
    ).reset_index()

    state["delay_rate"] = (
        state["delayed"]
        / state["orders"]
        * 100
    )

    state = state.sort_values(
        "orders",
        ascending=False
    ).head(15)

    fig = px.bar(
        state,
        x="customer_state",
        y="delay_rate",
        color="orders",
        title="Delay Rate by Top 15 States",
        labels={
            "customer_state": "State",
            "delay_rate": "Delay Rate (%)",
            "orders": "Total Orders",
        },
    )

    show_chart(fig)

    st.subheader("State Performance Table")

    st.dataframe(
        state.sort_values(
            "delay_rate",
            ascending=False
        ),
        use_container_width=True
    )


# =========================================================
# DATA VISUALIZATION
# =========================================================

elif page == "Data Visualization":

    st.header("Exploratory Data Visualization")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="actual_delivery_days",
            nbins=40,
            title="Delivery Duration Distribution",
        )

        show_chart(fig)

    with col2:

        fig = px.scatter(
            df,
            x="estimated_delivery_days",
            y="actual_delivery_days",
            opacity=0.4,
            title="Actual vs Estimated Delivery Days",
        )

        show_chart(fig)

    st.divider()

    correlation_columns = [
        "actual_delivery_days",
        "estimated_delivery_days",
        "delivery_variance_days",
        "is_delayed",
    ]

    correlation = df[
        correlation_columns
    ].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Delivery Metrics Correlation",
    )

    show_chart(fig)

    st.divider()

    if "total_price" in df.columns:

        fig = px.histogram(
            df,
            x="total_price",
            nbins=40,
            title="Order Price Distribution",
        )

        show_chart(fig)

    if "dominant_category" in df.columns:

        category_data = (
            df["dominant_category"]
            .value_counts()
            .head(15)
            .reset_index()
        )

        category_data.columns = [
            "Category",
            "Orders",
        ]

        fig = px.bar(
            category_data,
            x="Category",
            y="Orders",
            title="Top 15 Product Categories",
        )

        show_chart(fig)


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.header("Machine Learning Performance")

    st.subheader("Classification Model Comparison")

    if CLASSIFICATION_REPORT.exists():

        classification_results = pd.read_csv(
            CLASSIFICATION_REPORT
        )

        st.dataframe(
            classification_results,
            use_container_width=True
        )

        if "model" in classification_results.columns:

            metric_options = [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "pr_auc",
            ]

            available_metrics = [
                metric
                for metric in metric_options
                if metric in classification_results.columns
            ]

            if available_metrics:

                selected_metric = st.selectbox(
                    "Select Classification Metric",
                    available_metrics,
                )

                fig = px.bar(
                    classification_results,
                    x="model",
                    y=selected_metric,
                    color="model",
                    title=f"Model Comparison - {selected_metric}",
                    text_auto=".3f",
                )

                show_chart(fig)

    else:

        st.warning(
            "Classification model comparison report "
            "is not available."
        )

    st.divider()

    st.subheader("Final Classification Test Metrics")

    if CLASSIFICATION_TEST_METRICS.exists():

        test_metrics = pd.read_csv(
            CLASSIFICATION_TEST_METRICS
        )

        st.dataframe(
            test_metrics,
            use_container_width=True
        )

    else:

        st.info(
            "Final test metrics CSV is not available."
        )

    st.divider()

    st.subheader("Classification Feature Importance")

    if CLASSIFICATION_IMPORTANCE.exists():

        importance = pd.read_csv(
            CLASSIFICATION_IMPORTANCE
        )

        st.dataframe(
            importance,
            use_container_width=True
        )

        if {
            "feature",
            "importance_mean"
        }.issubset(importance.columns):

            top_features = importance.head(10)

            fig = px.bar(
                top_features,
                x="importance_mean",
                y="feature",
                orientation="h",
                title="Top 10 Important Features",
            )

            fig.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            show_chart(fig)

    else:

        st.info(
            "Feature importance report is not available."
        )

    st.divider()

    st.subheader("Confusion Matrix")

    if CLASSIFICATION_MATRIX.exists():

        matrix = pd.read_csv(
            CLASSIFICATION_MATRIX,
            index_col=0
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Blues",
            title="Delivery Delay Confusion Matrix",
        )

        show_chart(fig)

    else:

        st.info(
            "Confusion matrix report is not available."
        )

    st.divider()

    st.subheader("Regression Model Comparison")

    if REGRESSION_REPORT.exists():

        regression_results = pd.read_csv(
            REGRESSION_REPORT
        )

        st.dataframe(
            regression_results,
            use_container_width=True
        )

        if "MAE" in regression_results.columns:

            fig = px.bar(
                regression_results,
                x="model",
                y="MAE",
                title="Regression Model MAE Comparison",
                text_auto=".3f",
            )

            show_chart(fig)

    else:

        st.info(
            "Regression comparison report is not available."
        )


# =========================================================
# DELIVERY DELAY PREDICTION
# =========================================================

elif page == "Delivery Prediction":

    st.header("Delivery Delay Prediction")

    classification_model, metadata = (
        load_classification_model()
    )

    if classification_model is None:

        st.error(
            "Classification model not found. "
            "Train delivery_delay_prediction.py first."
        )

        st.stop()

    threshold = get_decision_threshold(
        metadata
    )

    st.success(
        "XGBoost delivery delay prediction model loaded."
    )

    st.info(
        "Enter order information to estimate the probability "
        "of a delivery delay."
    )

    st.caption(
        f"Optimized decision threshold: {threshold:.4f}"
    )

    # -----------------------------------------------------
    # CATEGORICAL OPTIONS
    # -----------------------------------------------------

    state_options = sorted(
        df["customer_state"]
        .dropna()
        .astype(str)
        .unique()
    )

    category_options = sorted(
        df["dominant_category"]
        .dropna()
        .astype(str)
        .unique()
    )

    payment_options = sorted(
        df["payment_methods"]
        .dropna()
        .astype(str)
        .unique()
    )

    # -----------------------------------------------------
    # PREDICTION FORM
    # -----------------------------------------------------

    with st.form("delivery_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Order Information")

            customer_state = st.selectbox(
                "Customer State",
                state_options,
            )

            purchase_date = st.date_input(
                "Purchase Date",
                value=date.today(),
            )

            purchase_time = st.time_input(
                "Purchase Time",
            )

            total_items = st.number_input(
                "Number of Items",
                min_value=1,
                max_value=100,
                value=2,
            )

            dominant_category = st.selectbox(
                "Product Category",
                category_options,
            )

            payment_methods = st.selectbox(
                "Payment Method",
                payment_options,
            )

        with col2:

            st.subheader("Payment and Delivery Information")

            total_price = st.number_input(
                "Total Price",
                min_value=0.0,
                value=250.0,
                step=10.0,
            )

            total_freight_value = st.number_input(
                "Freight Value",
                min_value=0.0,
                value=35.0,
                step=5.0,
            )

            total_payment_value = st.number_input(
                "Total Payment Value",
                min_value=0.0,
                value=285.0,
                step=10.0,
            )

            payment_installments = st.number_input(
                "Payment Installments",
                min_value=1,
                max_value=24,
                value=3,
            )

            estimated_delivery_days = st.number_input(
                "Estimated Delivery Days",
                min_value=1.0,
                max_value=365.0,
                value=20.0,
                step=1.0,
            )

        submitted = st.form_submit_button(
            "Predict Delivery Delay",
            use_container_width=True,
        )

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    if submitted:

        timestamp = pd.Timestamp.combine(
            purchase_date,
            purchase_time,
        )

        input_df = pd.DataFrame([{

            "customer_state": customer_state,

            "total_items": total_items,

            "total_price": total_price,

            "total_freight_value": total_freight_value,

            "total_payment_value": total_payment_value,

            "payment_installments": payment_installments,

            "payment_methods": payment_methods,

            "dominant_category": dominant_category,

            "estimated_delivery_days": estimated_delivery_days,

            "purchase_year": timestamp.year,

            "purchase_month": timestamp.month,

            "purchase_day": timestamp.day,

            "purchase_day_of_week": timestamp.dayofweek,

            "purchase_hour": timestamp.hour,

            "purchase_quarter": timestamp.quarter,

            "is_weekend": int(
                timestamp.dayofweek >= 5
            ),

        }])

        try:

            # Enforce exact training feature order
            input_df = input_df[
                CLASSIFICATION_FEATURES
            ]

            # Predict probability
            probabilities = (
                classification_model.predict_proba(
                    input_df
                )[0]
            )

            class_labels = list(
                classification_model.classes_
            )

            if 1 not in class_labels:

                raise ValueError(
                    "The trained model does not contain "
                    "the delayed class (1)."
                )

            class_index = class_labels.index(1)

            delay_probability = float(
                probabilities[class_index]
            )

            # Apply validation-selected threshold
            delay_prediction = int(
                delay_probability >= threshold
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Status",
                (
                    "Likely Delayed"
                    if delay_prediction == 1
                    else "Likely On Time"
                ),
            )

            col2.metric(
                "Delay Probability",
                f"{delay_probability * 100:.2f}%",
            )

            col3.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%",
            )

            st.progress(
                min(
                    max(delay_probability, 0.0),
                    1.0
                )
            )

            if delay_prediction == 1:

                st.error(
                    "The model predicts that this order "
                    "is likely to be delayed."
                )

            else:

                st.success(
                    "The model predicts that this order "
                    "is likely to arrive on time."
                )

            st.divider()

            st.subheader("Prediction Input Summary")

            st.dataframe(
                input_df,
                use_container_width=True,
            )

            st.warning(
                "This is an experimental machine learning estimate, "
                "not a guaranteed delivery commitment. "
                "The prediction is based on historical Olist data "
                "and should not be treated as an operational guarantee."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.exception(error)


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "E-Commerce Delivery Analytics | "
    "Data Science Portfolio Project | "
    "Dataset: Olist Brazilian E-Commerce"
)
