"""FastAPI real-time inference microservice for Credit Default Risk scoring."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "champion_model.joblib"
MODEL_VERSION = "1.0.0-rf-tuned"

_model = None


def get_model():
    """Load the serialized sklearn Pipeline once and cache it in memory."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    yield


app = FastAPI(
    title="Credit Default Risk Inference API",
    description="Production REST API serving a leak-free Scikit-Learn Random Forest pipeline for credit risk scoring.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


class CreditApplicationRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "checking_status": "<0",
                "duration": 24,
                "credit_history": "existing paid",
                "purpose": "radio/tv",
                "credit_amount": 4500,
                "savings_status": "<100",
                "employment": "1<=X<4",
                "installment_commitment": 4,
                "personal_status": "male single",
                "other_parties": "none",
                "residence_since": 2,
                "property_magnitude": "car",
                "age": 31,
                "other_payment_plans": "none",
                "housing": "own",
                "existing_credits": 1,
                "job": "skilled",
                "num_dependents": 1,
                "own_telephone": "yes",
                "foreign_worker": "yes",
            }
        }
    )

    checking_status: str = Field(..., min_length=1)
    duration: int = Field(..., ge=1, le=120, description="Loan duration in months")
    credit_history: str = Field(..., min_length=1)
    purpose: str = Field(..., min_length=1)
    credit_amount: float = Field(..., gt=0, description="Requested credit amount")
    savings_status: str = Field(..., min_length=1)
    employment: str = Field(..., min_length=1)
    installment_commitment: int = Field(..., ge=1, le=10)
    personal_status: str = Field(..., min_length=1)
    other_parties: str = Field(..., min_length=1)
    residence_since: int = Field(..., ge=1, le=10)
    property_magnitude: str = Field(..., min_length=1)
    age: int = Field(..., ge=18, le=100)
    other_payment_plans: str = Field(..., min_length=1)
    housing: str = Field(..., min_length=1)
    existing_credits: int = Field(..., ge=0, le=20)
    job: str = Field(..., min_length=1)
    num_dependents: int = Field(..., ge=0, le=20)
    own_telephone: str = Field(..., min_length=1)
    foreign_worker: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    predicted_label: Literal[0, 1]
    predicted_class: Literal["good", "bad"]
    probability_good: float
    probability_default: float
    risk_tier: Literal["Low", "Medium", "High"]
    model_version: str


class BatchPredictionRequest(BaseModel):
    applications: list[CreditApplicationRequest] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["healthy"]
    model_loaded: bool
    model_version: str


def _score_dataframe(df: pd.DataFrame) -> list[PredictionResponse]:
    model = get_model()
    probs = model.predict_proba(df)
    responses = []
    for p_good, p_bad in probs:
        label = 1 if p_bad >= 0.5 else 0
        risk_tier = "High" if p_bad >= 0.65 else ("Medium" if p_bad >= 0.35 else "Low")
        responses.append(
            PredictionResponse(
                predicted_label=label,
                predicted_class="bad" if label == 1 else "good",
                probability_good=round(float(p_good), 4),
                probability_default=round(float(p_bad), 4),
                risk_tier=risk_tier,
                model_version=MODEL_VERSION,
            )
        )
    return responses


@app.get("/", summary="Service metadata")
def root():
    return {
        "service": "Credit Default Risk Inference API",
        "version": MODEL_VERSION,
        "endpoints": {"health": "/health", "predict": "/predict", "batch": "/predict/batch", "docs": "/docs"},
    }


@app.get("/health", response_model=HealthResponse, summary="Health & model readiness check")
def health():
    try:
        model = get_model()
        return HealthResponse(status="healthy", model_loaded=model is not None, model_version=MODEL_VERSION)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictionResponse, summary="Score a single credit application")
def predict(payload: CreditApplicationRequest):
    df = pd.DataFrame([payload.model_dump()])
    return _score_dataframe(df)[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse, summary="Score a batch of credit applications")
def predict_batch(payload: BatchPredictionRequest):
    df = pd.DataFrame([item.model_dump() for item in payload.applications])
    preds = _score_dataframe(df)
    return BatchPredictionResponse(count=len(preds), predictions=preds)
