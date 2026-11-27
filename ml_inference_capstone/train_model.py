"""Train and serialize the champion Credit Default Risk pipeline for FastAPI serving."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.features import CAT_COLS, NUMERIC_COLS, CreditFeatureEngineer


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "credit_default_risk.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "champion_model.joblib"


def train_and_save() -> Path:
    """Train the tuned Random Forest champion pipeline and save it to disk."""
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["class"])
    y = (df["class"] == "bad").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    num_features = NUMERIC_COLS + ["credit_per_month", "amount_per_existing_credit"]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", num_pipe, num_features), ("cat", cat_pipe, CAT_COLS)],
        remainder="drop",
    )

    champion_pipeline = Pipeline(
        steps=[
            ("engineer", CreditFeatureEngineer()),
            ("ct", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=None,
                    min_samples_leaf=3,
                    random_state=42,
                ),
            ),
        ]
    )

    champion_pipeline.fit(X_train, y_train)
    test_auc = roc_auc_score(y_test, champion_pipeline.predict_proba(X_test)[:, 1])
    print(f"Trained Champion Pipeline | Test ROC-AUC: {test_auc:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(champion_pipeline, MODEL_PATH)
    print(f"Saved model artifact: {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
    return MODEL_PATH


if __name__ == "__main__":
    train_and_save()
