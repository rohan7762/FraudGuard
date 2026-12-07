import numpy as np
import pandas as pd

from fraudguard_ml import FraudGuardPredictor
from fraudguard_ml.preprocessing import (
    LocationParser,
    SalaryRangeExtractor,
    validate_job_record,
)


def test_location_parser():
    result = LocationParser().transform(["USA, NY, New York", None])[0]
    assert result.tolist() == ["USA", "NY", "New York"]
    assert LocationParser().transform([None])[0].tolist() == ["Unknown"] * 3


def test_salary_parser():
    result = SalaryRangeExtractor().transform(
        ["$50,000-$70,000", "0-0", "not listed", "€40,000–€60,000"]
    )
    assert result[0].tolist() == [50000.0, 70000.0, 1.0]
    assert np.isnan(result[1, 0]) and result[1, 2] == 0
    assert np.isnan(result[2, 0]) and result[2, 2] == 0
    assert result[3].tolist() == [40000.0, 60000.0, 1.0]


def test_missing_fields_are_filled():
    record = validate_job_record({"title": "Software Engineer"})
    assert record["title"] == "Software Engineer"
    assert np.isnan(record["description"])
    assert np.isnan(record["has_company_logo"])
    assert "has_company_logo" in record


def test_preprocessor_produces_no_nan_for_missing_fields():
    predictor = FraudGuardPredictor().load()

    record = validate_job_record({
        "title": "Software Engineer",
        "location": "US, NY, New York",
        "company_profile": "Established technology company",
        "description": "We are hiring a software engineer.",
        "requirements": "Python, JavaScript and SQL experience.",
        "benefits": "Health insurance and paid leave.",
    })

    frame = pd.DataFrame([record])
    matrix = predictor.preprocessor.transform(frame)

    assert matrix.shape[1] == predictor.model.n_features_in_
    assert not np.isnan(matrix.data).any()
