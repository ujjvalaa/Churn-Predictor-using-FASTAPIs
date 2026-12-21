import io
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.db import get_results, get_upload, init_db, save_results
from src.predict import InvalidUploadError, load_model, score_customers

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "static" / "index.html"
SAMPLE_PATH = BASE_DIR / "data" / "sample_upload.csv"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

app = FastAPI(title="Churn Predictor App")


# ---- Response shapes (these also generate the /docs page) ----

class RiskSummary(BaseModel):
    low: int
    medium: int
    high: int


class UploadResponse(BaseModel):
    upload_id: int
    filename: str
    n_customers: int
    summary: RiskSummary


class CustomerResult(BaseModel):
    customer_id: str
    churn_prob: float
    risk_label: str


class ResultsResponse(BaseModel):
    upload_id: int
    filename: str
    uploaded_at: str
    n_customers: int
    summary: RiskSummary
    results: list[CustomerResult]


# ---- Dependencies (tests swap these for in-memory versions) ----

@lru_cache(maxsize=1)
def get_db():
    return init_db()


def get_model():
    try:
        return load_model()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run: python -m src.train",
        )


def summarise(rows):
    counts = {"low": 0, "medium": 0, "high": 0}
    for row in rows:
        counts[row["risk_label"]] += 1
    return RiskSummary(**counts)


# ---- Endpoints ----

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX_PATH, media_type="text/html")


@app.get("/sample.csv", include_in_schema=False)
def sample():
    if not SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="No sample file on this server")
    return FileResponse(SAMPLE_PATH, media_type="text/csv", filename="sample_upload.csv")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
def upload(
    file: UploadFile = File(...),
    conn=Depends(get_db),
    model=Depends(get_model),
):
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than 5 MB")

    try:
        df = pd.read_csv(io.BytesIO(contents))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        raise HTTPException(status_code=422, detail="Could not read the file as a CSV")

    try:
        results = score_customers(df, model=model)
    except InvalidUploadError as error:
        raise HTTPException(status_code=422, detail=str(error))

    filename = file.filename or "upload.csv"
    upload_id = save_results(conn, filename, results)

    return UploadResponse(
        upload_id=upload_id,
        filename=filename,
        n_customers=len(results),
        summary=summarise(results.to_dict("records")),
    )


@app.get("/results/{upload_id}", response_model=ResultsResponse)
def results(upload_id: int, conn=Depends(get_db)):
    upload_row = get_upload(conn, upload_id)
    if upload_row is None:
        raise HTTPException(status_code=404, detail=f"No upload with id {upload_id}")

    rows = get_results(conn, upload_id)
    return ResultsResponse(
        upload_id=upload_id,
        filename=upload_row["filename"],
        uploaded_at=upload_row["uploaded_at"],
        n_customers=upload_row["n_customers"],
        summary=summarise(rows),
        results=rows,
    )
