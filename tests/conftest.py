import pytest

from src.preprocessing import load_data, prepare_features, get_target
from src.train import build_pipeline


@pytest.fixture(scope="session")
def small_model():
    """A quick model trained on 1000 rows, so tests don't need models/*.joblib."""
    raw = load_data().head(1000)
    X = prepare_features(raw)
    pipeline = build_pipeline(X)
    pipeline.fit(X, get_target(raw))
    return pipeline


@pytest.fixture
def upload_df():
    """Raw customers without the Churn column, like a real upload."""
    return load_data().drop(columns=["Churn"]).head(20)
