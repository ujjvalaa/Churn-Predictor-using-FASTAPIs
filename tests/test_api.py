import pytest
from fastapi.testclient import TestClient

from app.main import app, get_db, get_model
from src.db import init_db


@pytest.fixture
def client(small_model):
    conn = init_db(":memory:")
    app.dependency_overrides[get_db] = lambda: conn
    app.dependency_overrides[get_model] = lambda: small_model
    yield TestClient(app)
    app.dependency_overrides.clear()
    conn.close()


def csv_file(df, name="customers.csv"):
    return {"file": (name, df.to_csv(index=False), "text/csv")}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Churn Predictor" in response.text


def test_sample_file_is_a_valid_upload(client):
    sample = client.get("/sample.csv")
    assert sample.status_code == 200
    files = {"file": ("sample_upload.csv", sample.content, "text/csv")}
    assert client.post("/upload", files=files).status_code == 200


def test_upload_returns_id_and_summary(client, upload_df):
    response = client.post("/upload", files=csv_file(upload_df))
    assert response.status_code == 200
    body = response.json()
    assert body["upload_id"] == 1
    assert body["filename"] == "customers.csv"
    assert body["n_customers"] == len(upload_df)
    assert sum(body["summary"].values()) == len(upload_df)


def test_results_match_upload(client, upload_df):
    upload_id = client.post("/upload", files=csv_file(upload_df)).json()["upload_id"]

    response = client.get(f"/results/{upload_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["n_customers"] == len(upload_df)
    assert len(body["results"]) == len(upload_df)
    probs = [r["churn_prob"] for r in body["results"]]
    assert probs == sorted(probs, reverse=True)


def test_each_upload_gets_its_own_id(client, upload_df):
    first = client.post("/upload", files=csv_file(upload_df)).json()["upload_id"]
    second = client.post("/upload", files=csv_file(upload_df.head(3))).json()["upload_id"]
    assert first != second
    assert client.get(f"/results/{second}").json()["n_customers"] == 3


def test_unknown_upload_is_404(client):
    assert client.get("/results/999").status_code == 404


def test_missing_columns_is_422_with_names(client, upload_df):
    broken = upload_df.drop(columns=["tenure"])
    response = client.post("/upload", files=csv_file(broken))
    assert response.status_code == 422
    assert "tenure" in response.json()["detail"]


def test_empty_file_is_422(client):
    files = {"file": ("empty.csv", "", "text/csv")}
    assert client.post("/upload", files=files).status_code == 422


def test_non_csv_garbage_is_422(client):
    files = {"file": ("bad.csv", b"\xff\xfe\x00\x01 not a csv", "text/csv")}
    assert client.post("/upload", files=files).status_code == 422


def test_no_file_is_422(client):
    assert client.post("/upload").status_code == 422


def test_too_large_file_is_413(client, monkeypatch):
    monkeypatch.setattr("app.main.MAX_UPLOAD_BYTES", 100)
    files = {"file": ("big.csv", "a,b\n" * 100, "text/csv")}
    assert client.post("/upload", files=files).status_code == 413
