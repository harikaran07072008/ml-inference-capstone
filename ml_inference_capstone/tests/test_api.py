"""API unit tests validating schemas, HTTP status codes, and inference outputs."""

from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)

HIGH_RISK_PAYLOAD = {
    "checking_status": "<0",
    "duration": 36,
    "credit_history": "no credits/all paid",
    "purpose": "new car",
    "credit_amount": 12500,
    "savings_status": "<100",
    "employment": "<1",
    "installment_commitment": 4,
    "personal_status": "male single",
    "other_parties": "none",
    "residence_since": 1,
    "property_magnitude": "no known property",
    "age": 22,
    "other_payment_plans": "bank",
    "housing": "rent",
    "existing_credits": 2,
    "job": "unskilled resident",
    "num_dependents": 1,
    "own_telephone": "none",
    "foreign_worker": "yes",
}

LOW_RISK_PAYLOAD = {
    "checking_status": "no checking",
    "duration": 12,
    "credit_history": "critical/other existing credit",
    "purpose": "radio/tv",
    "credit_amount": 1500,
    "savings_status": ">=1000",
    "employment": ">=7",
    "installment_commitment": 2,
    "personal_status": "male mar/wid",
    "other_parties": "none",
    "residence_since": 4,
    "property_magnitude": "real estate",
    "age": 48,
    "other_payment_plans": "none",
    "housing": "own",
    "existing_credits": 1,
    "job": "skilled",
    "num_dependents": 1,
    "own_telephone": "yes",
    "foreign_worker": "yes",
}


def test_root_returns_200():
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["endpoints"]["predict"] == "/predict"


def test_health_returns_200():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_valid_schema_and_probabilities():
    res = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {
        "predicted_label",
        "predicted_class",
        "probability_good",
        "probability_default",
        "risk_tier",
        "model_version",
    }
    assert body["predicted_label"] in (0, 1)
    assert body["predicted_class"] in ("good", "bad")
    assert body["risk_tier"] in ("Low", "Medium", "High")
    assert abs((body["probability_good"] + body["probability_default"]) - 1.0) < 1e-3


def test_predict_risk_ordering():
    high_res = client.post("/predict", json=HIGH_RISK_PAYLOAD).json()
    low_res = client.post("/predict", json=LOW_RISK_PAYLOAD).json()
    assert high_res["probability_default"] > low_res["probability_default"]


def test_predict_handles_unseen_category():
    payload = {**LOW_RISK_PAYLOAD, "purpose": "unseen_future_category"}
    res = client.post("/predict", json=payload)
    assert res.status_code == 200


def test_predict_rejects_missing_field():
    incomplete = dict(LOW_RISK_PAYLOAD)
    del incomplete["age"]
    res = client.post("/predict", json=incomplete)
    assert res.status_code == 422


def test_predict_rejects_invalid_constraints():
    bad_age = {**LOW_RISK_PAYLOAD, "age": 12}
    assert client.post("/predict", json=bad_age).status_code == 422

    bad_duration = {**LOW_RISK_PAYLOAD, "duration": 0}
    assert client.post("/predict", json=bad_duration).status_code == 422

    bad_amount = {**LOW_RISK_PAYLOAD, "credit_amount": -500}
    assert client.post("/predict", json=bad_amount).status_code == 422


def test_predict_batch_valid_and_empty():
    res = client.post("/predict/batch", json={"applications": [HIGH_RISK_PAYLOAD, LOW_RISK_PAYLOAD]})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2

    empty_res = client.post("/predict/batch", json={"applications": []})
    assert empty_res.status_code == 422
