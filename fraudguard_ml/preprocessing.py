"""Preprocessing components used by the FraudGuard Random Forest model.

These transformer definitions intentionally live in an importable module so
joblib artifacts can resolve their classes consistently across processes.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class TextToString(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object).reshape(-1)
        return pd.Series(values).fillna("").astype(str).to_numpy()

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray(["x0"], dtype=object)
        return np.asarray(input_features, dtype=object)


class LocationParser(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object).reshape(-1)
        parsed = []
        for value in values:
            if pd.isna(value) or not str(value).strip():
                parsed.append(["Unknown", "Unknown", "Unknown"])
                continue
            parts = [part.strip() for part in str(value).split(",")]
            country = parts[0] if len(parts) >= 1 else "Unknown"
            region = parts[1] if len(parts) >= 2 else "Unknown"
            city = ", ".join(parts[2:]) if len(parts) >= 3 else "Unknown"
            parsed.append([country or "Unknown", region or "Unknown", city or "Unknown"])
        return np.asarray(parsed, dtype=object)

    def get_feature_names_out(self, input_features=None):
        base = input_features[0] if input_features is not None else "location"
        return np.asarray(
            [f"{base}_country", f"{base}_region", f"{base}_city"],
            dtype=object,
        )


class SalaryRangeExtractor(BaseEstimator, TransformerMixin):
    RANGE_PATTERN = re.compile(
        r"^\s*[$\u20ac\u00a3]?\s*([\d,]+(?:\.\d+)?)"
        r"\s*(?:-|[\u2013\u2014]|to)\s*"
        r"[$\u20ac\u00a3]?\s*([\d,]+(?:\.\d+)?)\s*$",
        re.IGNORECASE,
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=object).reshape(-1)
        extracted = []
        for value in values:
            minimum, maximum, available = np.nan, np.nan, 0
            if pd.notna(value):
                match = self.RANGE_PATTERN.match(str(value).strip())
                if match:
                    try:
                        low = float(match.group(1).replace(",", ""))
                        high = float(match.group(2).replace(",", ""))
                        if low <= high and not (low == 0 and high == 0):
                            minimum, maximum, available = low, high, 1
                    except ValueError:
                        pass
            extracted.append([minimum, maximum, available])
        return np.asarray(extracted, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        base = input_features[0] if input_features is not None else "salary_range"
        return np.asarray(
            [f"{base}_minimum", f"{base}_maximum", f"{base}_available"],
            dtype=object,
        )


TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]
CATEGORICAL_COLUMNS = [
    "department", "employment_type", "required_experience",
    "required_education", "industry", "function",
]
BINARY_COLUMNS = ["telecommuting", "has_company_logo", "has_questions"]
REQUIRED_COLUMNS = [
    "title", "location", "department", "salary_range", "company_profile",
    "description", "requirements", "benefits", "telecommuting",
    "has_company_logo", "has_questions", "employment_type",
    "required_experience", "required_education", "industry", "function",
]


def create_text_pipeline():
    return Pipeline([
        ("text_cleaner", TextToString()),
        ("tfidf", TfidfVectorizer(
            max_features=5000, min_df=2, ngram_range=(1, 2),
            sublinear_tf=True, strip_accents="unicode",
            stop_words="english", dtype=np.float32,
        )),
    ])


def create_preprocessor():
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32)),
    ])
    location_pipeline = Pipeline([
        ("location_parser", LocationParser()),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32)),
    ])
    salary_pipeline = Pipeline([
        ("salary_extractor", SalaryRangeExtractor()),
        ("imputer", SimpleImputer(strategy="median")),
    ])
    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    transformers = [(f"{column}_tfidf", create_text_pipeline(), column) for column in TEXT_COLUMNS]
    transformers.extend([
        ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
        ("location", location_pipeline, "location"),
        ("salary", salary_pipeline, ["salary_range"]),
        ("binary", binary_pipeline, BINARY_COLUMNS),
    ])
    return ColumnTransformer(
        transformers=transformers, remainder="drop", sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )


def validate_job_record(record: dict) -> dict:
    """Return a model-ready record with every expected feature present."""
    if not isinstance(record, dict):
        raise TypeError("A job posting must be supplied as a dictionary.")
    cleaned = {}
    for column in REQUIRED_COLUMNS:
        value = record.get(column, None)
        if isinstance(value, str):
            value = value.strip()
            if not value:
                value = None
        cleaned[column] = np.nan if value is None else value
    return cleaned
