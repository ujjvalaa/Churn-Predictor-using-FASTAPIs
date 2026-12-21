import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import load_data, prepare_features, get_target

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"


def build_pipeline(X):
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    number_cols = X.select_dtypes(include="number").columns.tolist()

    encoder = ColumnTransformer(
        [
            ("text", OneHotEncoder(drop="first", handle_unknown="ignore"), text_cols),
            ("numbers", StandardScaler(), number_cols),
        ]
    )
    return Pipeline([("encode", encoder), ("model", LogisticRegression(max_iter=5000))])


def train():
    raw = load_data()
    X = prepare_features(raw)
    y = get_target(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)

    print(classification_report(y_test, pipeline.predict(X_test)))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
