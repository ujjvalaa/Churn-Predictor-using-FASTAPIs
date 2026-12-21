import pandas as pd
import pytest

from src.db import get_results, get_upload, init_db, save_results


@pytest.fixture
def conn():
    connection = init_db(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def results_df():
    return pd.DataFrame(
        {
            "customer_id": ["A", "B", "C"],
            "churn_prob": [0.10, 0.85, 0.45],
            "risk_label": ["low", "high", "medium"],
        }
    )


def test_save_returns_upload_id(conn, results_df):
    assert save_results(conn, "file.csv", results_df) == 1


def test_upload_metadata_is_stored(conn, results_df):
    upload_id = save_results(conn, "file.csv", results_df)
    upload = get_upload(conn, upload_id)
    assert upload["filename"] == "file.csv"
    assert upload["n_customers"] == 3


def test_results_come_back_highest_risk_first(conn, results_df):
    upload_id = save_results(conn, "file.csv", results_df)
    rows = get_results(conn, upload_id)
    assert [r["customer_id"] for r in rows] == ["B", "C", "A"]


def test_uploads_are_kept_separate(conn, results_df):
    first = save_results(conn, "one.csv", results_df)
    second = save_results(conn, "two.csv", results_df.head(1))
    assert len(get_results(conn, first)) == 3
    assert len(get_results(conn, second)) == 1


def test_unknown_upload_returns_nothing(conn):
    assert get_upload(conn, 999) is None
    assert get_results(conn, 999) == []


def test_init_db_is_safe_to_run_twice(tmp_path):
    path = tmp_path / "test.db"
    init_db(path).close()
    init_db(path).close()
