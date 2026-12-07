from io import BytesIO

import pytest

from app import create_app
from fraudguard_ocr import OCRServiceError


class FakePredictor:
    metadata = {"model_version": "test-model", "status": "test"}

    def predict(self, payload):
        raise AssertionError("OCR endpoint must not run the ML predictor")


class FakeOCR:
    def __init__(self):
        self.received = None

    def extract(self, image_bytes, language):
        self.received = (image_bytes, language)
        return {"text": "Vacancy\nSoftware Developer", "language": language, "characters": 26}


@pytest.fixture
def ocr_client():
    ocr = FakeOCR()
    app = create_app(FakePredictor(), {
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "SQLALCHEMY_DATABASE_URI": "sqlite://",
    }, ocr_service=ocr)
    return app.test_client(), ocr


def test_ocr_endpoint_extracts_text_without_calling_predictor(ocr_client):
    client, ocr = ocr_client
    response = client.post("/api/v1/ocr", data={
        "language": "eng+nep",
        "image": (BytesIO(b"fake-image-bytes"), "poster.png", "image/png"),
    }, content_type="multipart/form-data")
    assert response.status_code == 200
    body = response.get_json()
    assert body["success"] is True
    assert body["ocr"]["text"] == "Vacancy\nSoftware Developer"
    assert ocr.received == (b"fake-image-bytes", "eng+nep")


def test_ocr_rejects_unsupported_extension(ocr_client):
    client, _ = ocr_client
    response = client.post("/api/v1/ocr", data={
        "image": (BytesIO(b"not-an-image"), "poster.pdf", "application/pdf"),
    }, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.get_json()["error"] == "unsupported_image"


def test_ocr_requires_image(ocr_client):
    client, _ = ocr_client
    response = client.post("/api/v1/ocr", data={"language": "eng"})
    assert response.status_code == 400
    assert response.get_json()["error"] == "missing_image"


def test_ocr_service_rejects_invalid_image_bytes():
    from fraudguard_ocr import OCRService
    with pytest.raises(OCRServiceError):
        OCRService().extract(b"not an image", "eng")


def test_ocr_service_rejects_unknown_language():
    from fraudguard_ocr import OCRService
    with pytest.raises(OCRServiceError):
        OCRService().extract(b"some bytes", "fra")
