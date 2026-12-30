
import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from config.config import (
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    REPORT_DIR,
)


# =========================================================
# CONFIGURATION
# =========================================================

DATA_FILE = PROCESSED_DATA_DIR / "delivery_features.csv"

CLASSIFICATION_MODEL = (
    MODEL_DIR
    / "classification"
    / "best_delivery_delay_model.joblib"
)

REGRESSION_MODEL = (
    MODEL_DIR
    / "regression"
    / "best_delivery_time_model.joblib"
)

OUTPUT_DIR = REPORT_DIR / "model_evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

sns.set_theme(style="whitegrid")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =========================================================
# LOAD DATA AND MODELS
# =========================================================

def load_resources():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "delivery_features.csv not found."
        )

    if not CLASSIFICATION_MODEL.exists():
        raise FileNotFoundError(
            "Classification model not found. "
            "Run delivery_delay_prediction.py first."
        )

    if not REGRESSION_MODEL.exists():
        raise FileNotFoundError(
            "Regression model not found. "
            "Run delivery_time_prediction.py first."
        )

    df = pd.read_csv(
        DATA_FILE,
        low_memory=False,
    )

    classification_model = joblib.load(
        CLASSIFICATION_MODEL
    )

    regression_model = joblib.load(
        REGRESSION_MODEL
    )

    return df, classification_model, regression_model


# =========================================================
# REBUILD CLASSIFICATION FEATURES
# =========================================================

def prepare_classification_data(df):

    candidate_features = [
        "customer_state",
        "order_purchase_timestamp",
        "order_purchase_year",
        "order_purchase_month",
        "order_purchase_day",
        "order_purchase_dayofweek",
        "order_purchase_hour",
        "order_item_count",
        "total_price",
        "total_freight_value",
        "total_payment_value",
        "payment_installments",
        "product_category",
    ]

    features = [
        column
        for column in candidate_features
        if column in df.columns
    ]

    X = df[features].copy()

    timestamp = pd.to_datetime(
        X["order_purchase_timestamp"],
        errors="coerce",
    )

    X["purchase_year"] = timestamp.dt.year
    X["purchase_month"] = timestamp.dt.month
    X["purchase_dayofweek"] = timestamp.dt.dayofweek
    X["purchase_hour"] = timestamp.dt.hour

    X = X.drop(
        columns=["order_purchase_timestamp"]
    )

    for column in X.columns:

        if column not in [
            "customer_state",
            "product_category",
        ]:

            X[column] = pd.to_numeric(
                X[column],
                errors="coerce",
            )

    return X, df["is_delayed"].astype(int)


# =========================================================
# REBUILD REGRESSION FEATURES
# =========================================================

def prepare_regression_data(df):

    candidate_features = [
        "customer_state",
        "order_purchase_timestamp",
        "order_purchase_year",
        "order_purchase_month",
        "order_purchase_dayofweek",
        "order_purchase_hour",
        "order_item_count",
        "total_price",
        "total_freight_value",
        "total_payment_value",
        "payment_installments",
        "product_category",
    ]

    features = [
        column
        for column in candidate_features
        if column in df.columns
    ]

    X = df[features].copy()

    timestamp = pd.to_datetime(
        X["order_purchase_timestamp"],
        errors="coerce",
    )

    X["purchase_year"] = timestamp.dt.year
    X["purchase_month"] = timestamp.dt.month
    X["purchase_dayofweek"] = timestamp.dt.dayofweek
    X["purchase_hour"] = timestamp.dt.hour

    X = X.drop(
        columns=["order_purchase_timestamp"]
    )

    for column in X.columns:

        if column not in [
            "customer_state",
            "product_category",
        ]:

            X[column] = pd.to_numeric(
                X[column],
                errors="coerce",
            )

    y = pd.to_numeric(
        df["actual_delivery_days"],
        errors="coerce",
    )

    valid = y.notna() & (y >= 0)

    return X.loc[valid], y.loc[valid]


# =========================================================
# CLASSIFICATION EVALUATION
# =========================================================

def evaluate_classification(model, X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    # Confusion matrix.
    matrix = confusion_matrix(
        y_test,
        predictions,
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["On Time", "Delayed"],
        yticklabels=["On Time", "Delayed"],
    )

    plt.title("Delivery Delay - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    save_chart("classification_confusion_matrix.png")

    # ROC curve.
    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities,
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {roc_auc:.3f}",
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
    )

    plt.title("Delivery Delay - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    save_chart("classification_roc_curve.png")

    # Precision-recall curve.
    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities,
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
    )

    plt.title("Delivery Delay - Precision Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")

    save_chart("classification_precision_recall.png")

    return {
        "accuracy": float(
            (predictions == y_test).mean()
        ),
        "roc_auc": float(roc_auc),
    }


# =========================================================
# REGRESSION EVALUATION
# =========================================================

def evaluate_regression(model, X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    predictions = model.predict(X_test)

    residuals = y_test - predictions

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    # Actual vs predicted.
    plt.figure(figsize=(8, 7))

    sns.scatterplot(
        x=y_test,
        y=predictions,
        alpha=0.5,
    )

    minimum = min(
        y_test.min(),
        predictions.min(),
    )

    maximum = max(
        y_test.max(),
        predictions.max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )

    plt.title("Actual vs Predicted Delivery Days")
    plt.xlabel("Actual Delivery Days")
    plt.ylabel("Predicted Delivery Days")

    save_chart("regression_actual_vs_predicted.png")

    # Residual distribution.
    plt.figure(figsize=(9, 6))

    sns.histplot(
        residuals,
        kde=True,
        bins=40,
    )

    plt.title("Regression Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted)")

    save_chart("regression_residual_distribution.png")

    # Residuals vs predicted.
    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        x=predictions,
        y=residuals,
        alpha=0.5,
    )

    plt.axhline(
        0,
        linestyle="--",
    )

    plt.title("Residuals vs Predicted Delivery Days")
    plt.xlabel("Predicted Delivery Days")
    plt.ylabel("Residuals")

    save_chart("regression_residuals_vs_predicted.png")

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


# =========================================================
# SAVE CHART
# =========================================================

def save_chart(filename):

    path = OUTPUT_DIR / filename

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "Chart saved: %s",
        path,
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n" + "=" * 75)
    print("MACHINE LEARNING MODEL EVALUATION")
    print("=" * 75)

    df, classification_model, regression_model = (
        load_resources()
    )

    # Classification.
    classification_df = df.dropna(
        subset=["is_delayed"]
    ).copy()

    X_class, y_class = prepare_classification_data(
        classification_df
    )

    classification_results = evaluate_classification(
        classification_model,
        X_class,
        y_class,
    )

    # Regression.
    X_reg, y_reg = prepare_regression_data(df)

    regression_results = evaluate_regression(
        regression_model,
        X_reg,
        y_reg,
    )

    # Save evaluation metrics.
    metrics = {
        "classification": classification_results,
        "regression": regression_results,
    }

    pd.DataFrame(metrics).to_json(
        OUTPUT_DIR / "model_evaluation_metrics.json",
        indent=4,
    )

    print("\nCLASSIFICATION RESULTS")
    print(classification_results)

    print("\nREGRESSION RESULTS")
    print(regression_results)

    print("\nEvaluation reports saved in:")
    print(OUTPUT_DIR)

    print("\nMODEL EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
