# FraudGuard — ML Engine, API, Frontend + Accounts (Milestone 5)

This package adds user accounts and private screening history to the existing FraudGuard experimental ML application.

## Model status and limitations

The supplied classifier is the original experimental validation candidate. It has not been evaluated on the untouched test split and is not production-validated. Its current decision threshold is 0.40, as recorded in model metadata.

The model output is an estimated score, not proof that a job posting is fraudulent. The current risk bands are provisional and are not independently calibrated probabilities. Do not use this model as the sole basis for decisions about an employer or job applicant.

## Features in this milestone

- Email-based account registration and sign-in.
- Passwords stored using Werkzeug's one-way password hashing.
- Flask-Login session management.
- CSRF protection for browser POST requests, including the JSON prediction request.
- SQLite persistence through Flask-SQLAlchemy.
- Authenticated dashboard with the user's own recent screening summaries.
- Prediction history is saved only when the user is signed in.
- History stores summary fields only; the complete job description is not stored.
- Dashboard queries filter by the authenticated user's ID.

Anonymous users can still use the analyzer, but their predictions are not saved.

## Windows PowerShell setup

Use Python 3.13 and a virtual environment:

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

## Run tests

```powershell
python -m pytest -v
```

The tests include API validation, real-model prediction integration, registration, password hashing, login validation, authenticated history saving, and a check that one account cannot see another account's history.

## Start FraudGuard

```powershell
python run.py
```

Open `http://127.0.0.1:5000`.

The app binds to localhost by default. Keep it local during development.

## Accounts and database

On first startup, Flask-SQLAlchemy creates the SQLite database at:

`instance/fraudguard.sqlite3`

The `instance` directory is ignored by Git and should not be placed in source-control archives. Existing user data remains in this file when application code is updated.

Set a stable secret key before using the application beyond local development:

```powershell
$env:FRAUDGUARD_SECRET_KEY = "replace-with-a-long-random-secret"
```

For HTTPS deployment, also set:

```powershell
$env:FRAUDGUARD_COOKIE_SECURE = "1"
```

Do not deploy with the development fallback secret. Do not expose the Flask development server to the public internet.

This milestone does not yet include email verification, password reset, multi-factor authentication, rate limiting, admin roles, or database migrations. Add those before production deployment. If database schemas change in future milestones, use a migration tool rather than manually editing a live database.

## Routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Landing page and analyzer |
| GET, POST | `/register` | Create account |
| GET, POST | `/login` | Sign in |
| POST | `/logout` | Sign out |
| GET | `/dashboard` | Authenticated user's private history |
| GET | `/api` | API information |
| GET | `/api/v1/health` | Model and service health |
| POST | `/api/v1/predict` | Job-posting screening |
| POST | `/api/v1/ocr` | Extract text from a JPG/PNG vacancy poster |

## Privacy behavior

A prediction is saved only if a user is authenticated when the request is made. The stored record contains job title, location, model classification, risk band, estimated score, model version, and timestamp. The full description and other submitted text are not persisted. The dashboard selects records using the current authenticated user's database ID.

## Important next steps before production

- Add rate limiting and account recovery.
- Add email verification and optional multi-factor authentication.
- Add admin roles and audit controls only when needed.
- Add database migrations and production database configuration.
- Complete leakage-safe threshold selection and untouched-test evaluation.
- Verify original training-time feature-order parity.
- Calibrate and document model scores before presenting them as calibrated probabilities.
- Deploy behind a production WSGI server and HTTPS.

## Vacancy poster OCR (Milestone 6)

This source package also includes optional vacancy-poster OCR for JPG/JPEG/PNG images in English, Nepali, or both. Install the Python requirements and Tesseract OCR separately on Windows. Images are processed in memory and are not saved. Users review and correct extracted text before copying it into the job description and submitting it to the existing model. See `docs/MILESTONE_6_OCR.md`. OCR-derived text has not yet been separately evaluated against the classifier.
