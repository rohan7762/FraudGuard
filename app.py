"""FraudGuard Flask application: ML screening, accounts, and private history."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any

from flask import Flask, jsonify, render_template, request, redirect, url_for, flash
from flask_login import (
    LoginManager, UserMixin, current_user, login_required, login_user, logout_user
)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash
from fraudguard_ocr import OCRService, OCRServiceError

from fraudguard_ml import FraudGuardPredictor
from fraudguard_ml.preprocessing import BINARY_COLUMNS, REQUIRED_COLUMNS

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()

TEXT_FIELDS = {
    "title", "location", "department", "salary_range", "company_profile",
    "description", "requirements", "benefits", "employment_type",
    "required_experience", "required_education", "industry", "function",
}
REQUIRED_TEXT_FIELDS = ("title", "description")
MAX_FIELD_LENGTHS = {
    "title": 500, "description": 20_000, "company_profile": 10_000,
    "requirements": 10_000, "benefits": 10_000,
}
DEFAULT_MAX_TEXT_LENGTH = 2_000
MAX_REQUEST_BYTES = 6 * 1024 * 1024
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class User(UserMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(254), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    predictions = db.relationship(
        "PredictionHistory", backref="user", lazy=True,
        cascade="all, delete-orphan", order_by="desc(PredictionHistory.created_at)"
    )

    def set_password(self, password: str) -> None:
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)


class PredictionHistory(db.Model):
    __tablename__ = "prediction_history"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    job_title = db.Column(db.String(500), nullable=False)
    location = db.Column(db.String(500), nullable=True)
    classification = db.Column(db.String(80), nullable=False)
    risk_level = db.Column(db.String(30), nullable=False)
    fraud_probability = db.Column(db.Float, nullable=False)
    model_version = db.Column(db.String(100), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)


def _error(error: str, message: str, status: int, **details):
    body = {"success": False, "error": error, "message": message}
    if details:
        body.update(details)
    return jsonify(body), status


def _validate_payload(payload: Any) -> tuple[dict | None, dict | None]:
    if not isinstance(payload, dict):
        return None, {"error": "invalid_request", "message": "The JSON request body must be an object."}
    allowed = set(REQUIRED_COLUMNS)
    unknown = sorted(set(payload) - allowed)
    if unknown:
        return None, {"error": "unknown_fields", "message": "The request contains unsupported fields.", "fields": unknown}
    for field in REQUIRED_TEXT_FIELDS:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            return None, {"error": "missing_required_field", "message": f"'{field}' must be a non-empty string.", "field": field}
    for field in TEXT_FIELDS:
        if field not in payload or payload[field] is None:
            continue
        value = payload[field]
        if not isinstance(value, str):
            return None, {"error": "invalid_field_type", "message": f"'{field}' must be a string or null.", "field": field}
        max_length = MAX_FIELD_LENGTHS.get(field, DEFAULT_MAX_TEXT_LENGTH)
        if len(value) > max_length:
            return None, {"error": "field_too_long", "message": f"'{field}' exceeds the maximum length of {max_length} characters.", "field": field, "max_length": max_length}
    for field in BINARY_COLUMNS:
        if field not in payload or payload[field] is None:
            continue
        value = payload[field]
        if isinstance(value, bool):
            continue
        if not isinstance(value, int) or value not in (0, 1):
            return None, {"error": "invalid_binary_value", "message": f"'{field}' must be 0, 1, true, false, or null.", "field": field}
    return payload, None


@login_manager.user_loader
def load_user(user_id: str):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


def create_app(predictor=None, test_config: dict | None = None, ocr_service=None) -> Flask:
    app = Flask(__name__, instance_relative_config=True)
    os.makedirs(app.instance_path, exist_ok=True)
    app.config.update(
        SECRET_KEY=os.environ.get("FRAUDGUARD_SECRET_KEY") or os.urandom(32),
        SQLALCHEMY_DATABASE_URI=os.environ.get(
            "FRAUDGUARD_DATABASE_URI",
            "sqlite:///" + os.path.join(app.instance_path, "fraudguard.sqlite3").replace("\\", "/"),
        ),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        MAX_CONTENT_LENGTH=MAX_REQUEST_BYTES,
        OCR_MAX_IMAGE_BYTES=5 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("FRAUDGUARD_COOKIE_SECURE", "0") == "1",
        REMEMBER_COOKIE_HTTPONLY=True,
        REMEMBER_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "login"
    login_manager.login_message = "Please sign in to view your dashboard."
    login_manager.login_message_category = "info"
    csrf.init_app(app)

    if predictor is None:
        predictor = FraudGuardPredictor().load()
    app.extensions["fraudguard_predictor"] = predictor
    ocr_service = ocr_service or OCRService()
    app.extensions["fraudguard_ocr"] = ocr_service

    with app.app_context():
        db.create_all()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/register")
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="register")

    @app.post("/register")
    def register_post():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""
        if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
            flash("Enter a valid email address.", "error")
            return render_template("auth.html", mode="register"), 400
        if len(password) < 10 or len(password) > 128:
            flash("Use a password between 10 and 128 characters.", "error")
            return render_template("auth.html", mode="register"), 400
        if password != confirm:
            flash("The passwords do not match.", "error")
            return render_template("auth.html", mode="register"), 400
        if db.session.execute(db.select(User).filter_by(email=email)).scalar_one_or_none():
            flash("An account with that email already exists. Please sign in.", "error")
            return render_template("auth.html", mode="register"), 409
        user = User(email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash("Your account has been created.", "success")
        return redirect(url_for("dashboard"))

    @app.get("/login")
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        return render_template("auth.html", mode="login")

    @app.post("/login")
    def login_post():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        user = db.session.execute(db.select(User).filter_by(email=email)).scalar_one_or_none()
        if user is None or not user.check_password(password):
            flash("Email or password is incorrect.", "error")
            return render_template("auth.html", mode="login"), 401
        login_user(user, remember=False, fresh=True)
        flash("You are signed in.", "success")
        return redirect(url_for("dashboard"))

    @app.post("/logout")
    @login_required
    def logout():
        logout_user()
        flash("You have been signed out.", "success")
        return redirect(url_for("index"))

    @app.get("/dashboard")
    @login_required
    def dashboard():
        entries = db.session.execute(
            db.select(PredictionHistory)
            .where(PredictionHistory.user_id == current_user.id)
            .order_by(PredictionHistory.created_at.desc())
            .limit(50)
        ).scalars().all()
        return render_template("dashboard.html", entries=entries)

    @app.get("/api")
    def api_information():
        return jsonify({
            "service": "FraudGuard API", "status": "running",
            "health_endpoint": "/api/v1/health", "prediction_endpoint": "/api/v1/predict", "ocr_endpoint": "/api/v1/ocr",
            "frontend": "/", "accounts": ["/register", "/login", "/dashboard"],
        }), 200

    @app.get("/api/v1/health")
    def health():
        metadata = getattr(predictor, "metadata", None) or {}
        return jsonify({
            "success": True, "status": "ok", "model_loaded": True,
            "model_version": metadata.get("model_version", "unknown"),
            "model_status": metadata.get("status", "unknown"),
            "database": "connected",
        }), 200

    @app.post("/api/v1/ocr")
    def ocr():
        """Extract text from a vacancy poster; never saves the uploaded image."""
        # Form submissions without an image are reported as a missing image,
        # while other unsupported media types (for example JSON) receive 415.
        if request.content_type is None:
            return _error("missing_image", "Choose a vacancy image to upload.", 400)
        if "multipart/form-data" not in request.content_type.lower():
            if request.mimetype == "application/x-www-form-urlencoded":
                return _error("missing_image", "Choose a vacancy image to upload.", 400)
            return _error("unsupported_media_type", "Upload an image using multipart/form-data.", 415)
        uploaded = request.files.get("image")
        if uploaded is None:
            return _error("missing_image", "Choose a vacancy image to upload.", 400)
        if not uploaded.filename:
            return _error("missing_image", "Choose a vacancy image to upload.", 400)
        extension = uploaded.filename.rsplit(".", 1)[-1].lower() if "." in uploaded.filename else ""
        if extension not in {"jpg", "jpeg", "png"}:
            return _error("unsupported_image", "Only JPG, JPEG, and PNG images are supported.", 400)
        language = request.form.get("language", "eng+nep")
        image_bytes = uploaded.stream.read(5 * 1024 * 1024 + 1)
        try:
            result = app.extensions["fraudguard_ocr"].extract(image_bytes, language)
        except OCRServiceError as exc:
            return _error("ocr_input_error", str(exc), 400)
        except Exception:
            app.logger.exception("Unexpected FraudGuard OCR failure")
            return _error("ocr_failed", "Text extraction failed. Please try another image.", 500)
        return jsonify({"success": True, "ocr": result}), 200

    @app.post("/api/v1/predict")
    def predict():
        if not request.is_json:
            return _error("unsupported_media_type", "Send the request with Content-Type: application/json.", 415)
        payload, validation_error = _validate_payload(request.get_json(silent=True))
        if validation_error:
            return jsonify({"success": False, **validation_error}), 400
        try:
            result_data = predictor.predict(payload).to_dict()
        except (TypeError, ValueError):
            app.logger.info("Rejected prediction input", exc_info=True)
            return _error("invalid_prediction_input", "The supplied job-posting information could not be processed.", 400)
        except Exception:
            app.logger.exception("Unexpected FraudGuard prediction failure")
            return _error("prediction_failed", "The prediction could not be completed. Please try again later.", 500)

        metadata = getattr(predictor, "metadata", None) or {}
        history_saved = False
        if current_user.is_authenticated:
            try:
                record = PredictionHistory(
                    user_id=current_user.id,
                    job_title=payload["title"].strip(),
                    location=(payload.get("location") or "").strip()[:500] or None,
                    classification=result_data["classification"],
                    risk_level=result_data["risk_level"],
                    fraud_probability=float(result_data["fraud_probability"]),
                    model_version=str(metadata.get("model_version", "unknown"))[:100],
                )
                db.session.add(record)
                db.session.commit()
                history_saved = True
            except Exception:
                db.session.rollback()
                app.logger.exception("Prediction succeeded but history could not be saved")
        return jsonify({
            "success": True, "prediction": result_data,
            "model": {"version": metadata.get("model_version", "unknown"), "status": metadata.get("status", "unknown")},
            "history_saved": history_saved,
        }), 200

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error_exception):
        return _error("request_too_large", "The request exceeds the 6 MiB limit.", 413)

    @app.errorhandler(404)
    def not_found(_error_exception):
        if request.path.startswith("/api/"):
            return _error("not_found", "The requested API route does not exist.", 404)
        return "Page not found", 404

    @app.errorhandler(405)
    def method_not_allowed(_error_exception):
        if request.path.startswith("/api/"):
            return _error("method_not_allowed", "The HTTP method is not supported for this route.", 405)
        return "Method not allowed", 405

    return app
