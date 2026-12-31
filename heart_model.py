"""Shared training and inference schema for the educational heart model."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

FEATURES = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]
TARGET = "HeartDisease"
CATEGORIES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
ZERO_MISSING = ["RestingBP", "Cholesterol"]
NUMERIC = ["Age", "FastingBS", "MaxHR", "Oldpeak"]


def zero_to_nan(values):
    """Zero BP/cholesterol is a missing-value sentinel in this dataset."""
    return np.where(np.asarray(values, dtype=float) == 0, np.nan, values)


def build_pipeline(estimator):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    zero_missing = Pipeline([("zero_to_nan", FunctionTransformer(zero_to_nan)), ("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return Pipeline([("preprocess", ColumnTransformer([("numeric", numeric, NUMERIC), ("zero_missing", zero_missing, ZERO_MISSING), ("categorical", categorical, CATEGORIES)])), ("model", estimator)])


def input_frame(values):
    """Keep the same raw feature names and order for training and deployment."""
    missing = set(FEATURES) - set(values)
    if missing:
        raise ValueError(f"Missing required features: {sorted(missing)}")
    return pd.DataFrame([{name: values[name] for name in FEATURES}], columns=FEATURES)
