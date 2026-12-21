# Churn Predictor

[![CI](https://github.com/ujjvalaa/Fast-APIs/actions/workflows/ci.yml/badge.svg)](https://github.com/ujjvalaa/Fast-APIs/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![SQLite](https://img.shields.io/badge/SQLite-storage-003B57)

Upload a customer CSV and see **who is most likely to leave**. A trained model scores every customer, the scores are stored in SQLite, and a small web page shows the results as a risk summary and a sortable table.

I built this end to end to learn how the pieces of a real application talk to each other: **client → HTTP → API → Python code → database → JSON → client**.

## What it does

1. You choose a CSV of customers (or click **Try the sample file**).
2. The server checks the columns, cleans the data and scores each customer with a logistic regression model.
3. Results are saved in SQLite under an upload ID, so a results page can be reopened later (`/#1`).
4. The page shows how many customers are **high**, **medium** and **low** risk, with a searchable, filterable table and a CSV download.

| Risk level | Churn probability |
|---|---|
| High | 60% or more |
| Medium | 30% to 60% |
| Low | under 30% |

The thresholds are a choice, not a rule. Change them in [`src/predict.py`](src/predict.py).

## How it works

```mermaid
flowchart LR
    B["Browser<br/>(index.html)"] -- "POST /upload (CSV)" --> A["FastAPI<br/>app/main.py"]
    A --> V["Validate + clean<br/>src/predict.py"]
    V --> M["Churn model<br/>(scikit-learn pipeline)"]
    M --> D[("SQLite<br/>churn.db")]
    B -- "GET /results/id" --> A
    D --> A
    A -- "JSON" --> B
```

- **FastAPI** is only the API layer. It maps URLs to Python functions, validates input and returns JSON.
- **The Python code** does the real work and knows nothing about HTTP, so it can be tested without a server.
- **uvicorn** is the ASGI server that listens on the port and hands requests to FastAPI.

## Quick start

You need Python 3.12 or newer.

```powershell
git clone https://github.com/ujjvalaa/Fast-APIs.git
cd Fast-APIs

py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.train
uvicorn app.main:app --reload
```

Open <http://localhost:8000>, then click **Try the sample file**. The interactive API docs are at <http://localhost:8000/docs>.

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

`python -m src.train` trains the model and saves it to `models/churn_model.joblib`. That file is not committed, because pickled models depend on the exact scikit-learn version that made them.

## Your own data

The CSV needs one row per customer with these columns (the Telco customer churn layout):

```
customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService,
MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling,
PaymentMethod, MonthlyCharges, TotalCharges
```

A `Churn` column is not needed. If it is present it is ignored, so the upload page cannot be used to measure accuracy. A file with missing columns, blank values or no rows is rejected with a clear message.

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/` | The upload page |
| `POST` | `/upload` | Score a CSV (multipart field `file`), store it, return the `upload_id` and risk counts |
| `GET` | `/results/{id}` | Stored results for an upload, highest risk first |
| `GET` | `/sample.csv` | A 100-customer sample file |
| `GET` | `/health` | Returns `{"status": "ok"}` |

Try it from a terminal:

```powershell
curl.exe -F "file=@data/sample_upload.csv" http://localhost:8000/upload
curl.exe http://localhost:8000/results/1
```

Example response from `/upload`:

```json
{
  "upload_id": 1,
  "filename": "sample_upload.csv",
  "n_customers": 100,
  "summary": { "low": 61, "medium": 23, "high": 16 }
}
```

| Status | Meaning |
|---|---|
| `200` | Scored and stored |
| `404` | No upload with that ID |
| `413` | File is larger than 5 MB |
| `422` | Unreadable file, missing columns, empty file or blank values (the message says which) |
| `503` | Model not trained yet: run `python -m src.train` |

## Project structure

```
app/
  main.py              FastAPI endpoints and response models
src/
  preprocessing.py     cleaning and feature preparation (pandas)
  train.py             trains and saves the model pipeline (scikit-learn)
  predict.py           column checks, scoring, risk labels
  db.py                SQLite schema, save and read functions
static/
  index.html           the upload page (HTML, CSS and JavaScript)
data/
  customers.csv        training data (7,043 customers)
  sample_upload.csv    100 customers without the Churn column
tests/                 pytest suite (42 tests)
.github/workflows/     CI: tests on every push and pull request
```

## The model

A scikit-learn `Pipeline`: one-hot encoding for text columns, scaling for numbers, then logistic regression. The encoding lives **inside** the saved pipeline, so an upload of one customer is encoded exactly like the 7,000 the model trained on.

Results on a held-out 20% of the data:

| | Precision | Recall |
|---|---|---|
| Stayed | 0.85 | 0.89 |
| Churned | 0.66 | 0.56 |

Overall accuracy is 81%. This is a baseline: it catches a little over half of the customers who leave, so treat the scores as a ranking, not a verdict.

## Testing and CI

```powershell
python -m pytest
```

The suite covers cleaning, scoring, the database and every endpoint, including the error cases. Database tests run in memory and API tests train a small model on the fly, so nothing depends on files on disk. GitHub Actions runs the tests on Python 3.12 and 3.14 for every push and pull request, then checks that the training script still runs.

## Design notes

- **No `get_dummies` on uploads.** Encoding a small upload on its own would produce different columns than training. The saved pipeline fixes that.
- **All-or-nothing saves.** An upload and its rows are written in one transaction.
- **Safe SQL.** Queries use `?` placeholders, so uploaded values are never run as SQL.
- **Safe page.** Customer IDs are inserted as text, not HTML, and the CSV download neutralises cells that start with `=`, `+`, `-` or `@`.
- **Limits.** Uploads are capped at 5 MB.

## Limitations and next steps

- SQLite allows one writer at a time, which is fine here but not for heavy traffic. A hosted database would be the next step.
- The model is a simple baseline and there is no login, so any visitor can see any upload ID.
- Next: containerise with Docker and deploy to a public URL.

## Data

The training data is the public Telco customer churn dataset.
