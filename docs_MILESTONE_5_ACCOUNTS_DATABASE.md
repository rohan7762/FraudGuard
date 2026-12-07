# Milestone 5 — Accounts and private screening history

## Architecture

- Flask remains the application/API layer.
- Flask-Login manages authenticated sessions.
- Flask-WTF provides CSRF protection for browser POST requests.
- Flask-SQLAlchemy persists account and screening summary records in SQLite.
- The existing FraudGuard predictor and model artifacts are retained unchanged.

## Database tables

### users
- `id`
- `email` (normalized to lowercase, unique)
- `password_hash`
- `created_at`

### prediction_history
- `id`
- `user_id` (foreign key to users)
- `job_title`
- `location`
- `classification`
- `risk_level`
- `fraud_probability`
- `model_version`
- `created_at`

The complete job description is intentionally not stored in the history table.

## Account flow

1. A visitor registers with an email and password of at least 10 characters.
2. Passwords are hashed using Werkzeug before storage.
3. Flask-Login establishes the session.
4. Authenticated users can open `/dashboard`.
5. A prediction submitted while signed in is saved with that user's ID.
6. The dashboard query filters by `current_user.id`; other users' records are not returned.
7. Anonymous visitors can still use predictions, but those predictions are not saved.

## CSRF

Flask-WTF CSRFProtect is enabled globally. HTML forms include a hidden CSRF token. The analyzer JavaScript reads the CSRF token from the page's meta tag and sends it as `X-CSRFToken` with the prediction POST request.

Automated tests disable CSRF only in their isolated test configuration.

## Local setup

Install the added dependencies with:

```powershell
python -m pip install -r requirements.txt
```

Run:

```powershell
python run.py
```

SQLite is initialized automatically at `instance/fraudguard.sqlite3`.

## Security and production limitations

This is a development milestone, not a production identity system. Email verification, password reset, MFA, rate limiting, admin roles, migrations, production WSGI hosting, HTTPS deployment, and security review remain future work. Configure `FRAUDGUARD_SECRET_KEY` with a strong stable secret before deployment. Set `FRAUDGUARD_COOKIE_SECURE=1` only when serving over HTTPS.
