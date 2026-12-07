from dataclasses import dataclass, asdict

import pytest

from app import create_app, db, User, PredictionHistory


@dataclass
class FakeResult:
    classification: str = "Potentially Fraudulent"
    fraud_probability: float = 0.82
    risk_level: str = "High"
    threshold: float = 0.40
    disclaimer: str = "Automated estimate; not proof of fraud."

    def to_dict(self):
        return asdict(self)


class FakePredictor:
    metadata = {
        "model_version": "test-model",
        "status": "Experimental candidate - not final test evaluated",
    }

    def __init__(self):
        self.received = None

    def predict(self, payload):
        self.received = payload
        return FakeResult()


@pytest.fixture
def client():
    predictor = FakePredictor()
    app = create_app(predictor, {
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "SQLALCHEMY_DATABASE_URI": "sqlite://",
    })
    return app.test_client(), predictor


def valid_payload():
    return {
        "title": "Software Engineer",
        "description": "Develop and maintain web applications.",
    }


def test_root_endpoint_serves_frontend(client):
    test_client, _ = client
    response = test_client.get("/")
    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert b"FraudGuard" in response.data
    assert b"analysis-form" in response.data


def test_api_information_endpoint_describes_service(client):
    test_client, _ = client
    response = test_client.get("/api")
    assert response.status_code == 200
    body = response.get_json()
    assert body["service"] == "FraudGuard API"
    assert body["status"] == "running"


def test_health_endpoint(client):
    test_client, _ = client
    response = test_client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["model_loaded"] is True
    assert body["model_version"] == "test-model"


def test_predict_endpoint_returns_prediction(client):
    test_client, predictor = client
    response = test_client.post("/api/v1/predict", json=valid_payload())
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["prediction"]["fraud_probability"] == 0.82
    assert body["model"]["version"] == "test-model"
    assert predictor.received["title"] == "Software Engineer"


def test_predict_requires_title_and_description(client):
    test_client, _ = client
    response = test_client.post(
        "/api/v1/predict",
        json={"title": "Software Engineer"},
    )
    assert response.status_code == 400
    body = response.get_json()
    assert body["success"] is False
    assert body["field"] == "description"


def test_predict_rejects_unknown_fields(client):
    test_client, _ = client
    payload = valid_payload()
    payload["is_verified_company"] = True
    response = test_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"] == "unknown_fields"


def test_predict_rejects_invalid_binary_values(client):
    test_client, _ = client
    payload = valid_payload()
    payload["has_company_logo"] = 5
    response = test_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_binary_value"


def test_predict_accepts_boolean_binary_values(client):
    test_client, predictor = client
    payload = {**valid_payload(), "has_company_logo": True, "has_questions": False}
    response = test_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    assert predictor.received["has_company_logo"] is True


def test_predict_rejects_non_string_text_fields(client):
    test_client, _ = client
    payload = {**valid_payload(), "company_profile": {"unexpected": "object"}}
    response = test_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_field_type"


def test_predict_rejects_oversized_field(client):
    test_client, _ = client
    payload = {**valid_payload(), "description": "x" * 20_001}
    response = test_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 400
    assert response.get_json()["error"] == "field_too_long"


def test_predict_requires_json_content_type(client):
    test_client, _ = client
    response = test_client.post(
        "/api/v1/predict",
        data='{"title":"Engineer","description":"Build software"}',
        content_type="text/plain",
    )
    assert response.status_code == 415
    assert response.get_json()["success"] is False


def test_unknown_route_returns_json(client):
    test_client, _ = client
    response = test_client.get("/api/v1/not-a-route")
    assert response.status_code == 404
    assert response.get_json()["error"] == "not_found"


def test_real_model_prediction_through_api():
    """Integration test: use the real saved artifacts, not the fake predictor."""
    app = create_app(test_config={
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "SQLALCHEMY_DATABASE_URI": "sqlite://",
    })
    client = app.test_client()

    payload = {
        "title": "Work From Home Data Entry Assistant",
        "description": (
            "We are hiring remote data entry assistants. Applicants must submit "
            "their personal details and pay a registration fee before starting work. "
            "No prior experience required."
        ),
        "company_profile": "A newly established online recruitment company.",
        "requirements": "Basic computer skills and internet connection.",
        "benefits": "Flexible working hours.",
        "location": "Kathmandu, Nepal",
        "employment_type": "Full-time",
        "required_experience": "Entry level",
        "required_education": "Bachelor's Degree",
        "industry": "Information Technology",
        "function": "Administrative",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
    }

    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    body = response.get_json()
    prediction = body["prediction"]
    assert body["success"] is True
    assert 0.0 <= prediction["fraud_probability"] <= 1.0
    assert prediction["classification"] in {"Potentially Fraudulent", "No Fraud Detected"}
    assert prediction["risk_level"] in {"Lower", "Moderate", "High"}
    assert body["model"]["version"] == "initial_validation_candidate"


def test_frontend_static_assets_are_served(client):
    test_client, _ = client
    css_response = test_client.get("/static/css/styles.css")
    js_response = test_client.get("/static/js/app.js")
    assert css_response.status_code == 200
    assert b".hero" in css_response.data
    assert js_response.status_code == 200
    assert b"/api/v1/predict" in js_response.data



def test_registration_hashes_password_and_logs_user_in(client):
    test_client, _ = client
    response = test_client.post("/register", data={
        "email": "Rohan@example.com",
        "password": "a-strong-test-password",
        "confirm_password": "a-strong-test-password",
    }, follow_redirects=True)
    assert response.status_code == 200
    assert b"Your screening history" in response.data
    with test_client.application.app_context():
        user = db.session.execute(db.select(User).filter_by(email="rohan@example.com")).scalar_one()
        assert user.password_hash != "a-strong-test-password"
        assert user.check_password("a-strong-test-password")


def test_registration_rejects_weak_password(client):
    test_client, _ = client
    response = test_client.post("/register", data={
        "email": "weak@example.com", "password": "short", "confirm_password": "short",
    })
    assert response.status_code == 400
    assert b"between 10 and 128 characters" in response.data


def test_login_rejects_wrong_password(client):
    test_client, _ = client
    test_client.post("/register", data={
        "email": "login@example.com", "password": "strong-password-123",
        "confirm_password": "strong-password-123",
    })
    test_client.post("/logout")
    response = test_client.post("/login", data={
        "email": "login@example.com", "password": "wrong-password",
    })
    assert response.status_code == 401
    assert b"Email or password is incorrect" in response.data


def test_dashboard_requires_authentication(client):
    test_client, _ = client
    response = test_client.get("/dashboard")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_authenticated_prediction_is_saved_to_own_history(client):
    test_client, _ = client
    test_client.post("/register", data={
        "email": "history@example.com", "password": "strong-password-123",
        "confirm_password": "strong-password-123",
    })
    response = test_client.post("/api/v1/predict", json=valid_payload())
    assert response.status_code == 200
    assert response.get_json()["history_saved"] is True
    dashboard = test_client.get("/dashboard")
    assert b"Software Engineer" in dashboard.data
    with test_client.application.app_context():
        rows = db.session.execute(db.select(PredictionHistory)).scalars().all()
        assert len(rows) == 1
        assert rows[0].user.email == "history@example.com"


def test_user_cannot_see_another_users_history(client):
    test_client, _ = client
    test_client.post("/register", data={
        "email": "first@example.com", "password": "strong-password-123",
        "confirm_password": "strong-password-123",
    })
    test_client.post("/api/v1/predict", json={**valid_payload(), "title": "Private First User Job"})
    test_client.post("/logout")
    test_client.post("/register", data={
        "email": "second@example.com", "password": "strong-password-456",
        "confirm_password": "strong-password-456",
    })
    dashboard = test_client.get("/dashboard")
    assert b"Private First User Job" not in dashboard.data
    assert b"No saved screenings yet" in dashboard.data


def test_duplicate_email_is_rejected(client):
    test_client, _ = client
    data = {"email": "duplicate@example.com", "password": "strong-password-123",
            "confirm_password": "strong-password-123"}
    first = test_client.post("/register", data=data)
    assert first.status_code == 302
    test_client.post("/logout")
    second = test_client.post("/register", data=data)
    assert second.status_code == 409
