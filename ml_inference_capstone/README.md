# Real-Time ML Inference REST API & Capstone (Credit Default Risk)

Production FastAPI microservice serving a leak-free, tuned **Scikit-Learn Random Forest** pipeline for real-time credit default risk scoring, containerized with Docker and verified with `pytest`.

## System Architecture

```mermaid
flowchart LR
    Client["Client / App (JSON)"] -->|POST /predict| API["FastAPI + Pydantic v2"]
    API --> Features["CreditFeatureEngineer (ratios)"]
    Features --> CT["ColumnTransformer (Imputer + Scaler + OHE)"]
    CT --> RF["Tuned RandomForestClassifier (champion_model.joblib)"]
    RF -->|Probabilities & Risk Tier| API
    API -->|200 OK JSON| Client
```

## Project Structure
- `app/main.py` — FastAPI application (`GET /`, `GET /health`, `POST /predict`, `POST /predict/batch`) with Pydantic validation and OpenAPI docs (`/docs`).
- `app/features.py` — Shared `CreditFeatureEngineer` transformer used consistently by training and serving.
- `train_model.py` — Trains and serializes the champion pipeline to `model/champion_model.joblib`.
- `model/champion_model.joblib` — Serialized end-to-end preprocessing + tuned Random Forest model.
- `tests/test_api.py` — Unit tests verifying health checks, prediction schema, probability bounds, risk ordering, unseen categories, and `422` validation errors.
- `Dockerfile` & `.dockerignore` — Non-root container image with pinned dependencies and `HEALTHCHECK`.
- `requirements.txt` — Pinned Python dependencies.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata & endpoint directory |
| `GET` | `/health` | Readiness probe confirming model artifact is loaded |
| `POST` | `/predict` | Score one credit application and return class, probabilities, and `risk_tier` |
| `POST` | `/predict/batch` | Score up to 100 applications in a single JSON request |
| `GET` | `/docs` | Interactive Swagger UI API documentation |

### Sample Request (`POST /predict`)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "foreign_worker": "yes"
  }'
```

### Sample Response
```json
{
  "predicted_label": 0,
  "predicted_class": "good",
  "probability_good": 0.614,
  "probability_default": 0.386,
  "risk_tier": "Medium",
  "model_version": "1.0.0-rf-tuned"
}
```

## Run Locally & Run Tests
```bash
pip install -r requirements.txt
python train_model.py
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000/docs`** for interactive Swagger documentation.

## Run with Docker
```bash
docker build -t credit-risk-api:1.0 .
docker run -p 8000:8000 credit-risk-api:1.0
```
