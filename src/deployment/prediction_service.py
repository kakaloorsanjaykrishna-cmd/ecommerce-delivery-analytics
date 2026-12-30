
import logging
import joblib
import pandas as pd

from config.config import MODEL_DIR


# =========================================================
# CONFIGURATION
# =========================================================

CLASSIFICATION_MODEL_PATH = (
    MODEL_DIR
    / "classification"
    / "best_delivery_delay_model.joblib"
)

REGRESSION_MODEL_PATH = (
    MODEL_DIR
    / "regression"
    / "best_delivery_time_model.joblib"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# =========================================================
# PREDICTION SERVICE
# =========================================================

class DeliveryPredictionService:

    def __init__(self):

        self.classification_model = None
        self.regression_model = None

        self.load_models()

    # -----------------------------------------------------
    # LOAD MODELS
    # -----------------------------------------------------

    def load_models(self):

        if not CLASSIFICATION_MODEL_PATH.exists():

            raise FileNotFoundError(
                "Classification model not found. "
                "Train the classification model first."
            )

        if not REGRESSION_MODEL_PATH.exists():

            raise FileNotFoundError(
                "Regression model not found. "
                "Train the regression model first."
            )

        self.classification_model = joblib.load(
            CLASSIFICATION_MODEL_PATH
        )

        self.regression_model = joblib.load(
            REGRESSION_MODEL_PATH
        )

        logger.info("Both prediction models loaded successfully.")

    # -----------------------------------------------------
    # PREPARE INPUT
    # -----------------------------------------------------

    @staticmethod
    def prepare_input(order_data):

        required_fields = [
            "customer_state",
            "order_purchase_timestamp",
            "order_item_count",
            "total_price",
            "total_freight_value",
            "total_payment_value",
            "payment_installments",
            "product_category",
        ]

        missing = [
            field
            for field in required_fields
            if field not in order_data
        ]

        if missing:

            raise ValueError(
                f"Missing input fields: {missing}"
            )

        timestamp = pd.to_datetime(
            order_data["order_purchase_timestamp"],
            errors="coerce",
        )

        if pd.isna(timestamp):

            raise ValueError(
                "Invalid order purchase timestamp."
            )

        row = {
            "customer_state": order_data["customer_state"],

            "order_purchase_year": timestamp.year,

            "order_purchase_month": timestamp.month,

            "order_purchase_day": timestamp.day,

            "order_purchase_dayofweek": timestamp.dayofweek,

            "order_purchase_hour": timestamp.hour,

            "order_item_count": order_data["order_item_count"],

            "total_price": order_data["total_price"],

            "total_freight_value": order_data["total_freight_value"],

            "total_payment_value": order_data["total_payment_value"],

            "payment_installments": order_data["payment_installments"],

            "product_category": order_data["product_category"],
        }

        return pd.DataFrame([row])

    # -----------------------------------------------------
    # VALIDATE INPUT
    # -----------------------------------------------------

    @staticmethod
    def validate_input(order_data):

        numeric_fields = [
            "order_item_count",
            "total_price",
            "total_freight_value",
            "total_payment_value",
            "payment_installments",
        ]

        for field in numeric_fields:

            value = order_data[field]

            try:
                value = float(value)
            except (TypeError, ValueError):

                raise ValueError(
                    f"{field} must be numeric."
                )

            if value < 0:

                raise ValueError(
                    f"{field} cannot be negative."
                )

            if field in [
                "order_item_count",
                "payment_installments",
            ] and not value.is_integer():

                raise ValueError(
                    f"{field} must be a whole number."
                )

        if not str(
            order_data["customer_state"]
        ).strip():

            raise ValueError(
                "Customer state cannot be empty."
            )

        if not str(
            order_data["product_category"]
        ).strip():

            raise ValueError(
                "Product category cannot be empty."
            )

    # -----------------------------------------------------
    # PREDICT DELAY
    # -----------------------------------------------------

    def predict_delay(self, input_df):

        prediction = int(
            self.classification_model.predict(
                input_df
            )[0]
        )

        probability = self.classification_model.predict_proba(
            input_df
        )[0]

        classes = list(
            self.classification_model.classes_
        )

        delayed_probability = float(
            probability[classes.index(1)]
        )

        return {
            "is_delayed": prediction,
            "delay_probability": round(
                delayed_probability,
                4,
            ),
            "delay_status": (
                "Likely Delayed"
                if prediction == 1
                else "Likely On Time"
            ),
        }

    # -----------------------------------------------------
    # PREDICT DELIVERY TIME
    # -----------------------------------------------------

    def predict_delivery_time(self, input_df):

        prediction = float(
            self.regression_model.predict(
                input_df
            )[0]
        )

        return {
            "predicted_delivery_days": round(
                max(0, prediction),
                2,
            ),
        }

    # -----------------------------------------------------
    # COMPLETE PREDICTION
    # -----------------------------------------------------

    def predict(self, order_data):

        self.validate_input(order_data)

        input_df = self.prepare_input(
            order_data
        )

        delay_result = self.predict_delay(
            input_df
        )

        time_result = self.predict_delivery_time(
            input_df
        )

        result = {
            "prediction": {
                **delay_result,
                **time_result,
            },

            "input": order_data,

            "prediction_note": (
                "These are model estimates based on "
                "historical Olist order data. "
                "They are not guaranteed delivery dates."
            ),
        }

        return result


# =========================================================
# MANUAL TEST
# =========================================================

def main():

    print("\n" + "=" * 70)
    print("E-COMMERCE DELIVERY PREDICTION SERVICE")
    print("=" * 70)

    service = DeliveryPredictionService()

    sample_order = {
        "customer_state": "SP",

        "order_purchase_timestamp": "2018-06-15 14:30:00",

        "order_item_count": 2,

        "total_price": 250.00,

        "total_freight_value": 35.00,

        "total_payment_value": 285.00,

        "payment_installments": 3,

        "product_category": "electronics",
    }

    result = service.predict(
        sample_order
    )

    print("\nSAMPLE ORDER")
    print("-" * 70)

    for key, value in sample_order.items():

        print(f"{key}: {value}")

    print("\nPREDICTION RESULTS")
    print("-" * 70)

    for key, value in result["prediction"].items():

        print(f"{key}: {value}")

    print("\nNOTE:")
    print(result["prediction_note"])


if __name__ == "__main__":

    main()
