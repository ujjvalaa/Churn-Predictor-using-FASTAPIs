import pandas as pd
from pathlib import Path

# Locate the dataset relative to the project
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "customers.csv"

YES_NO_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]


def load_data():
    return pd.read_csv(DATA_PATH)


def check_missing_values(df):
    return df.isnull().sum()


def fix_total_charges(df):
    df = df.copy()

    # Convert text to numbers; blanks (" ") become NaN
    charges = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Missing TotalCharges with tenure 0 are brand-new customers: set to 0
    missing_at_zero_tenure = charges.isna() & df["tenure"].eq(0)
    df["TotalCharges"] = charges.mask(missing_at_zero_tenure, 0)

    return df


def encode_features(df):
    """Full numeric encoding of a whole dataset (used for exploration and tests).

    Do not use this on uploads: get_dummies depends on which categories happen
    to be present. The saved model Pipeline handles encoding for predictions.
    """
    df = df.copy()
    df = df.drop(columns=["customerID"])

    for col in YES_NO_COLS + ["Churn"]:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    text_cols = df.select_dtypes(exclude="number").columns
    df = pd.get_dummies(df, columns=text_cols, drop_first=True, dtype=int)
    return df


def prepare_features(df):
    """Clean a raw customer table into model inputs (no target, no ID).

    Text columns are left as text on purpose: the model Pipeline one-hot
    encodes them using the categories it saw during training.
    """
    df = fix_total_charges(df)
    df = df.drop(columns=["customerID", "Churn"], errors="ignore")
    for col in YES_NO_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    return df


def get_target(df):
    """Churn column as 1/0."""
    return df["Churn"].map({"Yes": 1, "No": 0})
