"""Prediction service for FraudGuard."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .preprocessing import validate_job_record


@dataclass(frozen=True)
class PredictionResult:
    classification: str
    fraud_probability: float
    risk_level: str
    threshold: float
    disclaimer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FraudGuardPredictor:
    """Loads the fitted preprocessor and classifier and predicts one posting."""

    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parents[1] / "models"
        self.model = None
        self.preprocessor = None
        self.metadata = None
        self.threshold = 0.40

    def load(self):
        """Load and perform basic compatibility checks on model artifacts."""
        model_path = self.model_dir / "fraudguard_random_forest.joblib"
        preprocessor_path = self.model_dir / "fraudguard_preprocessor.joblib"
        metadata_path = self.model_dir / "fraudguard_model_metadata.json"

        for path in (model_path, preprocessor_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required FraudGuard artifact not found: {path}")

        model = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

        threshold = float(metadata.get("selected_validation_threshold", 0.40))
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("Model metadata contains an invalid decision threshold.")

        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError("The loaded classifier does not support predict_proba.")

        classes = list(getattr(model, "classes_", []))
        if 1 not in classes:
            raise ValueError("The loaded classifier does not contain fraud class label 1.")

        expected = getattr(model, "n_features_in_", None)
        output_slices = getattr(preprocessor, "output_indices_", None)
        if not output_slices:
            raise ValueError("The fitted preprocessor has no recorded output feature schema.")

        output_stops = [
            part.stop for part in output_slices.values()
            if isinstance(part, slice) and part.stop is not None
        ]
        if not output_stops:
            raise ValueError("The fitted preprocessor has an empty output feature schema.")

        actual_output_features = max(output_stops)
        if expected is not None and expected != actual_output_features:
            raise ValueError(
                f"Artifact feature mismatch: model expects {expected} transformed features, "
                f"preprocessor produces {actual_output_features}."
            )

        # Assign only after all artifacts pass validation.
        self.model = model
        self.preprocessor = preprocessor
        self.metadata = metadata
        self.threshold = threshold
        return self

    def predict(self, job_posting: dict) -> PredictionResult:
        if self.model is None or self.preprocessor is None:
            raise RuntimeError("Predictor is not loaded. Call load() first.")

        record = validate_job_record(job_posting)
        frame = pd.DataFrame([record])
        matrix = self.preprocessor.transform(frame)
        probabilities = self.model.predict_proba(matrix)
        fraud_index = list(self.model.classes_).index(1)

        probability = float(probabilities[0, fraud_index])
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("The classifier returned an invalid probability.")

        is_fraud = probability >= self.threshold
        if probability >= 0.70:
            risk = "High"
        elif probability >= 0.35:
            risk = "Moderate"
        else:
            risk = "Lower"

        return PredictionResult(
            classification="Potentially Fraudulent" if is_fraud else "No Fraud Detected",
            fraud_probability=round(probability, 6),
            risk_level=risk,
            threshold=self.threshold,
            disclaimer=(
                "This is an automated estimate based on the submitted job-posting information, "
                "not proof of fraud. Verify the employer independently before sharing money or personal information."
            ),
        )
