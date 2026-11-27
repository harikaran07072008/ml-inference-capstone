# Real-Time ML Inference REST API & Capstone (Credit Default Risk)

Production FastAPI microservice serving a leak-free, tuned **Scikit-Learn Random Forest** pipeline (`Test ROC-AUC: 0.8058`) for real-time credit default risk scoring, containerized with Docker and verified with `pytest` (`8 passed`).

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

## Project Structure (`ml_inference_capstone/`)
- [`app/main.py`](ml_inference_capstone/app/main.py) — FastAPI microservice (`GET /`, `GET /health`, `POST /predict`, `POST /predict/batch`, Swagger UI `/docs`).
- [`app/features.py`](ml_inference_capstone/app/features.py) — Shared `CreditFeatureEngineer` transformer used by training and serving.
- [`train_model.py`](ml_inference_capstone/train_model.py) — Trains and serializes the champion pipeline (`Test ROC-AUC: 0.8058`).
- [`model/champion_model.joblib`](ml_inference_capstone/model/champion_model.joblib) — Serialized champion model artifact.
- [`tests/test_api.py`](ml_inference_capstone/tests/test_api.py) — Unit tests (`8 passed`) validating status codes, schema, probability bounds, risk ordering, unseen categories, and `422` errors.
- [`Dockerfile`](ml_inference_capstone/Dockerfile) & [`requirements.txt`](ml_inference_capstone/requirements.txt) — Non-root container image with pinned dependencies and `HEALTHCHECK`.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata & endpoint links |
| `GET` | `/health` | Readiness probe confirming model artifact is loaded |
| `POST` | `/predict` | Score one credit application and return class, probabilities, and `risk_tier` |
| `POST` | `/predict/batch` | Score up to 100 applications in one JSON request |
| `GET` | `/docs` | Interactive Swagger UI API documentation |

## Sample Request (`POST /predict`)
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

## Run Locally & Run Tests
```bash
cd ml_inference_capstone
pip install -r requirements.txt
python train_model.py
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Run with Docker
```bash
cd ml_inference_capstone
docker build -t credit-risk-api:1.0 .
docker run -p 8000:8000 credit-risk-api:1.0
```
