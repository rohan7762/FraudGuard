"""Rebuild a portable fitted preprocessor from the original training split.

The supplied preprocessor pickle referenced custom classes serialized under
__main__ and an internal scikit-learn class that changed across versions. This
script reconstructs the exact training partitions from the supplied original
CSV and fits the source-defined preprocessing pipeline again.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from fraudguard_ml.preprocessing import create_preprocessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/fake_job_postings.csv")
    parser.add_argument("--output", default="models/fraudguard_preprocessor.joblib")
    args = parser.parse_args()
    if sklearn.__version__ != "1.6.1":
        raise RuntimeError(
            f"This model was serialized with scikit-learn 1.6.1, but the active version is {sklearn.__version__}. "
            "Create the environment from requirements.txt before rebuilding the preprocessor."
        )
    root = Path(__file__).resolve().parent
    dataset = Path(args.dataset)
    if not dataset.is_absolute(): dataset = root / dataset
    output = Path(args.output)
    if not output.is_absolute(): output = root / output

    df = pd.read_csv(dataset)
    if "fraudulent" not in df or "job_id" not in df:
        raise ValueError("Dataset must contain job_id and fraudulent columns.")
    X = df.drop(columns=["job_id", "fraudulent"])
    y = df["fraudulent"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_model_train, X_val, y_model_train, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )
    preprocessor = create_preprocessor()
    train_matrix = preprocessor.fit_transform(X_model_train, y_model_train)
    validation_matrix = preprocessor.transform(X_val)
    if train_matrix.shape[1] != 25518:
        raise RuntimeError(
            f"Rebuilt feature count {train_matrix.shape[1]} does not match the saved classifier's expected 25518. "
            "Do not use this preprocessor with the supplied model."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output, compress=3)
    report = {
        "rebuild_status": "preprocessor_rebuilt_feature_count_verified",
        "scikit_learn_version_used_for_rebuild": sklearn.__version__,
        "dataset_rows": int(len(df)),
        "model_training_rows": int(len(X_model_train)),
        "validation_rows": int(len(X_val)),
        "untouched_test_rows": int(len(X_test)),
        "training_matrix_shape": list(train_matrix.shape),
        "validation_matrix_shape": list(validation_matrix.shape),
        "model_expected_features": 25518,
        "warning": "Feature count and ordering are reconstructed from the original source pipeline. Re-evaluate predictions and final model under the pinned scikit-learn version before production use."
    }
    (root / "reports" / "preprocessor_rebuild_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
