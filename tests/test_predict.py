import pytest

from src.predict import InvalidUploadError, risk_label, score_customers


def test_scores_one_row_per_customer(upload_df, small_model):
    results = score_customers(upload_df, model=small_model)
    assert len(results) == len(upload_df)
    assert list(results.columns) == ["customer_id", "churn_prob", "risk_label"]


def test_probabilities_are_between_0_and_1(upload_df, small_model):
    results = score_customers(upload_df, model=small_model)
    assert results["churn_prob"].between(0, 1).all()


def test_risk_labels_are_valid(upload_df, small_model):
    results = score_customers(upload_df, model=small_model)
    assert set(results["risk_label"]) <= {"low", "medium", "high"}


def test_single_customer_upload_works(upload_df, small_model):
    results = score_customers(upload_df.head(1), model=small_model)
    assert len(results) == 1


def test_churn_column_is_ignored_if_present(small_model):
    from src.preprocessing import load_data

    results = score_customers(load_data().head(5), model=small_model)
    assert len(results) == 5


def test_missing_columns_raise_clear_error(upload_df, small_model):
    broken = upload_df.drop(columns=["tenure", "Contract"])
    with pytest.raises(InvalidUploadError, match="tenure, Contract"):
        score_customers(broken, model=small_model)


def test_empty_file_is_rejected(upload_df, small_model):
    with pytest.raises(InvalidUploadError, match="no rows"):
        score_customers(upload_df.head(0), model=small_model)


def test_missing_values_are_rejected(upload_df, small_model):
    broken = upload_df.copy()
    broken.loc[broken.index[0], "MonthlyCharges"] = None
    with pytest.raises(InvalidUploadError, match="MonthlyCharges"):
        score_customers(broken, model=small_model)


@pytest.mark.parametrize(
    "prob, expected",
    [(0.0, "low"), (0.29, "low"), (0.30, "medium"), (0.59, "medium"), (0.60, "high"), (1.0, "high")],
)
def test_risk_label_thresholds(prob, expected):
    assert risk_label(prob) == expected
