"""Importable feature engineering transformer shared by training and FastAPI inference."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


NUMERIC_COLS = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

CAT_COLS = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leak-free row-wise domain ratio features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["credit_per_month"] = out["credit_amount"] / out["duration"].replace(0, np.nan)
        out["amount_per_existing_credit"] = out["credit_amount"] / out["existing_credits"].replace(0, np.nan)
        return out
