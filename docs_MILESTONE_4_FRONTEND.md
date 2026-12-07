# Milestone 4 — First working web frontend

## What is included

- Responsive FraudGuard landing page at `GET /`.
- Job-posting analysis form with required title and description fields.
- Optional posting details, including company profile, location, requirements, benefits, salary range, categories, and binary posting attributes.
- Same-origin `POST /api/v1/predict` integration; no CORS configuration or separate frontend server is needed.
- API/model availability indicator using `GET /api/v1/health`.
- Loading, validation, request-error, and result states.
- Result presentation for the existing model probability, classification, risk band, threshold, model version, and disclaimer.
- API information moved to `GET /api` so `/` can serve the website.

## Run locally

```powershell
python run.py
```

Visit `http://127.0.0.1:5000`.

## Scope boundaries

This milestone is a local, first-version interface. It does not implement authentication, database persistence, saved analyses, user history, employer verification, model explanations, admin features, or production deployment. Do not present the model probability as calibrated or the classification as proof of fraud. The supplied model remains an experimental candidate pending out-of-fold threshold selection, exact preprocessing schema parity checks, and final untouched-test evaluation.

## Verification

Automated tests cover the landing page response, API information endpoint, static asset serving, existing API validation, and the real-model API integration. Run the full suite in the project's Python virtual environment:

```powershell
python -m pytest -v
```
