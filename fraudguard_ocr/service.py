"""Safe, in-memory OCR for vacancy poster images."""
from __future__ import annotations

from io import BytesIO
import os
import re

from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract
from pytesseract import TesseractNotFoundError


ALLOWED_LANGUAGES = {"eng", "nep", "eng+nep"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_OUTPUT_CHARS = 20_000


class OCRServiceError(ValueError):
    """An expected, user-correctable OCR input or configuration error."""


class OCRService:
    def __init__(self, tesseract_cmd: str | None = None):
        configured = tesseract_cmd or os.environ.get("TESSERACT_CMD")
        if not configured and os.name == "nt":
            default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            if os.path.isfile(default_path):
                configured = default_path
        if configured:
            pytesseract.pytesseract.tesseract_cmd = configured

    def extract(self, image_bytes: bytes, language: str = "eng+nep") -> dict:
        if language not in ALLOWED_LANGUAGES:
            raise OCRServiceError("Choose English, Nepali, or English + Nepali.")
        if not image_bytes:
            raise OCRServiceError("Choose an image before starting OCR.")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise OCRServiceError("The image is too large. Maximum size is 5 MB.")

        try:
            with Image.open(BytesIO(image_bytes)) as probe:
                image_format = probe.format
                width, height = probe.size
                if image_format not in ALLOWED_FORMATS:
                    raise OCRServiceError("Unsupported image format. Upload a JPG or PNG image.")
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise OCRServiceError("The image dimensions are too large to process safely.")
                probe.verify()
            with Image.open(BytesIO(image_bytes)) as opened:
                image = ImageOps.exif_transpose(opened).convert("L")
        except OCRServiceError:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise OCRServiceError("The uploaded file is not a valid supported image.") from None

        image = ImageOps.autocontrast(image)
        # Enlarge small posters for better character recognition, without creating huge images.
        if image.width < 1400:
            scale = min(2.0, 1400 / image.width)
            new_size = (int(image.width * scale), int(image.height * scale))
            if new_size[0] * new_size[1] <= MAX_IMAGE_PIXELS:
                image = image.resize(new_size, Image.Resampling.LANCZOS)

        try:
            text = pytesseract.image_to_string(
                image, lang=language, config="--oem 3 --psm 6", timeout=25
            )
        except TesseractNotFoundError:
            raise OCRServiceError(
                "Tesseract was not found. Install it or set the TESSERACT_CMD environment variable."
            ) from None
        except pytesseract.TesseractError as exc:
            detail = str(exc).lower()
            if "failed loading language" in detail or "could not initialize" in detail:
                raise OCRServiceError(
                    "The selected OCR language data is unavailable. Check that eng and nep are installed."
                ) from None
            raise OCRServiceError("Tesseract could not read this image. Try a clearer image.") from None
        except RuntimeError:
            raise OCRServiceError("OCR took too long. Try a smaller or clearer image.") from None

        # Remove control characters while preserving line breaks and tabs.
        text = "".join(ch for ch in text if ch in "\n\r\t" or ord(ch) >= 32)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            raise OCRServiceError("No readable text was found. Try a clearer, higher-resolution image.")
        if len(text) > MAX_OUTPUT_CHARS:
            text = text[:MAX_OUTPUT_CHARS]
        return {"text": text, "language": language, "characters": len(text)}
