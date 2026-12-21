from functools import lru_cache

import joblib
import pandas as pd

from src.preprocessing import prepare_features
from src.train import MODEL_PATH

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

LOW_MAX = 0.30
MEDIUM_MAX = 0.60


class InvalidUploadError(ValueError):
    """The uploaded data cannot be scored; the message says why."""


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


def validate_columns(df):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise InvalidUploadError(f"Missing columns: {', '.join(missing)}")


def risk_label(prob):
    if prob < LOW_MAX:
        return "low"
    if prob < MEDIUM_MAX:
        return "medium"
    return "high"


def score_customers(df, model=None):
    """Return one row per customer: customer_id, churn_prob, risk_label."""
    validate_columns(df)
    if df.empty:
        raise InvalidUploadError("The file has no rows")

    features = prepare_features(df)[
        [c for c in REQUIRED_COLUMNS if c != "customerID"]
    ]

    bad = features.columns[features.isna().any()].tolist()
    if bad:
        raise InvalidUploadError(f"Missing or invalid values in: {', '.join(bad)}")

    model = model or load_model()
    probs = model.predict_proba(features)[:, 1]

    return pd.DataFrame(
        {
            "customer_id": df["customerID"].astype(str).to_numpy(),
            "churn_prob": probs.round(4),
            "risk_label": [risk_label(p) for p in probs],
        }
    )
