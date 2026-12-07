# Artifact compatibility and validation note

## What was inspected

- Original dataset: 17,880 rows and 18 columns; target counts: 17,014 genuine and 866 fraudulent.
- Saved Random Forest: successfully deserialized in the inspection environment; `n_features_in_ = 25,518`.
- Saved preprocessing artifact: does not load cleanly in the inspection environment because its custom transformers were serialized under `__main__` and it references a scikit-learn internal class that is not present in scikit-learn 1.8.0.
- The notebook records the model creation environment as scikit-learn 1.6.1, pandas 2.2.3 and NumPy 2.4.6.

## Rebuild performed for diagnostic purposes

The preprocessing source was moved into the importable `fraudguard_ml.preprocessing` module. Rebuilding against the exact original split in the inspection environment (scikit-learn 1.8.0) produced 25,518 output features, matching the saved classifier's expected input width. A smoke prediction executed in that environment.

This does **not** establish artifact equivalence: an attempt to transform validation rows with the old preprocessing artifact under scikit-learn 1.8.0 failed because a serialized `SimpleImputer` lacks a field expected by that newer version. Therefore, the 1.8.0 rebuilt preprocessor was not retained as a deployable artifact.

## Required next verification

1. Create the environment using `requirements.txt` (scikit-learn 1.6.1, matching the saved model's version).
2. Run `python rebuild_preprocessor.py` to fit the source-controlled preprocessor on the original 11,443-row model-training partition only.
3. Verify a prediction smoke test and run automated tests.
4. Complete out-of-fold threshold selection and then evaluate once on the untouched 3,576-row test split.

The supplied Random Forest remains an experimental candidate. Do not describe it as a production-validated model until the test evaluation and additional checks are complete.
