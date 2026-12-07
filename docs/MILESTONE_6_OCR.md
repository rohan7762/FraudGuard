# FraudGuard Milestone 6 — Vacancy Poster OCR

## What this adds
- JPG/JPEG/PNG upload at `POST /api/v1/ocr`.
- English (`eng`), Nepali (`nep`), and combined (`eng+nep`) extraction.
- In-memory image processing; uploaded images are not written to disk or saved in prediction history.
- Text preview/editing in the frontend before copying it into the job-description field.
- OCR remains separate from the ML prediction endpoint. The user must review the extracted text and submit the posting for screening.

## External requirement
Tesseract OCR is a separate Windows application. This project uses the Python packages Pillow and pytesseract to call it. The default Windows executable path is `C:\Program Files\Tesseract-OCR\tesseract.exe`. If installed elsewhere, set `TESSERACT_CMD` to the full executable path before starting Flask.

## Install
```powershell
python -m pip install -r requirements.txt
```

## Verify Tesseract language data
```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```
Ensure `eng` and `nep` appear.

## Run
```powershell
python -m pytest -v
python run.py
```
Open `http://127.0.0.1:5000`, upload a vacancy poster in the analyzer, choose a language, extract, review/correct the text, and copy it into the description. Check the title and all fields before clicking Analyze.

## Limits and evaluation
OCR quality depends on image resolution, contrast, font, layout, and language. Nepali/English mixed-script recognition must be evaluated with representative real posters. OCR extraction does not establish whether a job is genuine. The existing classifier was trained on structured job-posting text, not poster images or OCR output; its existing validation metrics do not automatically apply to OCR-derived text. Evaluate OCR errors and downstream model performance separately before describing this as validated.

## Upload safety
The endpoint checks extension, decoded image format, file size, and pixel dimensions; it processes images in memory and does not retain them. It accepts JPG/JPEG/PNG only. The app has a 6 MiB total request limit and a 5 MiB image limit.
