# Milestone 3 — API hardening

## Changes
- Added a root API information endpoint so visiting `/` no longer returns 404.
- Standardized JSON success/error indicators.
- Added per-field text length limits in addition to the 1 MiB request-body limit.
- Kept strict field allow-listing and binary-field validation.
- Added JSON 404 and 405 responses.
- Avoided returning internal exception details to API clients.
- Added predictor artifact checks for a valid threshold, `predict_proba`, fraud class label, and transformed feature count.
- Added a real-model integration test that calls `POST /api/v1/predict`.

## Important limitations
- The API remains a local development service, not production deployment.
- There is no authentication, database, rate limiting, HTTPS termination, or employer verification.
- The classifier remains an experimental validation candidate. Its untouched final test evaluation is still pending.
- The preprocessor/model feature ordering provenance concern remains open; feature-count compatibility alone does not prove exact training-time feature-order parity.
