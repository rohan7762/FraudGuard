# Milestone 2 — Prediction API

Implemented a Flask API with `/api/v1/health` and `/api/v1/predict`, payload validation, JSON-only input, a 1 MiB request limit, safe error responses, and injectable predictor support for tests.

The API uses the supplied experimental model artifacts. It does not add authentication, persistence, rate limiting, CORS, or deployment hardening. Those are later milestones. Do not expose this development API publicly.
