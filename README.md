# Aadhaar Evidence Extractor

Lightweight, local-first FastAPI service and deterministic OCR pipeline for extracting structured fields (**Name**, **DOB**, **Gender**, **Aadhaar Number**) from Aadhaar card images using **OpenCV**, **Tesseract OCR**, and **Verhoeff checksum validation**.

All image processing and OCR run locally—no uploaded images or extracted PII are sent to external APIs or persisted to disk.

---

## Features

- **Image validation & preprocessing:** EXIF orientation correction, size/blank checks, sharpness/blur diagnostics, Hough skew correction (`>= 2°`), denoising, and height-aware digit-crop preprocessing ([`src/preprocessing/image_processing.py`](src/preprocessing/image_processing.py)).
- **Layout-aware Tesseract OCR:** Groups tokens by `(block_num, par_num, line_num)` to prevent cross-block line merging, with sparse-text (`--psm 11`) fallback ([`src/ocr/tesseract_engine.py`](src/ocr/tesseract_engine.py)).
- **Deterministic field extraction:**
  - **DOB:** Supports `DD/MM/YYYY`, `DD-MM-YYYY`, and `Year of Birth: YYYY`, deprioritizes `Issue`/`Download` dates ([`src/extraction/dob.py`](src/extraction/dob.py)).
  - **Gender:** Word-boundary matching checking `Female` before `Male` ([`src/extraction/gender.py`](src/extraction/gender.py)).
  - **Name:** Guardian/header filtering and single-word name support ([`src/extraction/name.py`](src/extraction/name.py)).
  - **Aadhaar Number:** Digit-crop re-OCR + bottom-strip fallback + Verhoeff validation ([`src/validation/verhoeff.py`](src/validation/verhoeff.py), [`src/extraction/aadhaar.py`](src/extraction/aadhaar.py)).
- **Separate confidence & checksum indicators:** OCR confidence (`0–100`) and `verhoeff_valid` (`true` / `false` / `null`) are returned independently alongside `needs_manual_review` and `review_reasons`.
- **FastAPI backend + simple upload UI:** `GET /` (browser upload form), `POST /extract`, and `GET /health` ([`src/api/app.py`](src/api/app.py)).

---

## Prerequisites

- **Python 3.12** (tested with `3.12.10`)
- **Tesseract OCR** (`eng` traineddata) installed on the host or inside Docker

---

## Local Setup & Execution

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the FastAPI server
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in a browser to upload an image and view extracted fields, confidence scores, and manual-review indicators.

---

## API Usage

### `GET /health`
Returns service readiness and whether Tesseract is configured.

### `POST /extract`
Upload an image via `multipart/form-data` (`file` field). Validates content type, payload size (`MAX_UPLOAD_BYTES`), and image integrity (`400` empty, `413` oversized, `415` unsupported media type, `422` unreadable/blank image).

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -F "file=@data/synthetic/images/synth_001.png"
```

Example response shape:
```json
{
  "filename": "synth_001.png",
  "status": "success",
  "needs_manual_review": false,
  "review_reasons": [],
  "fields": {
    "name": { "value": "Aarav Testuser", "confidence": 91.0, "status": "extracted", "reason": "", "line_index": 2, "verhoeff_valid": null },
    "dob": { "value": "14/05/1992", "confidence": 93.0, "status": "extracted", "reason": "", "line_index": 3, "verhoeff_valid": null },
    "gender": { "value": "Male", "confidence": 96.0, "status": "extracted", "reason": "", "line_index": 4, "verhoeff_valid": null },
    "aadhaar": { "value": "999000000011", "confidence": 95.67, "status": "extracted", "reason": "valid", "line_index": 7, "verhoeff_valid": true }
  },
  "quality": {
    "width": 1035,
    "height": 650,
    "laplacian_variance": 1398.42,
    "mean_brightness": 227.6,
    "contrast_std": 51.35,
    "skew_angle_deg": 0.0,
    "is_low_sharpness": false
  },
  "warnings": [],
  "error": null
}
```

---

## Configuration (Environment Variables)

See [`.env.example`](.env.example) for all supported variables:

| Variable | Default | Purpose |
|---|---|---|
| `TESSERACT_CMD` | Auto-detected | Explicit path to `tesseract` binary if not on `PATH` |
| `TESSERACT_LANG` | `eng` | Tesseract language code(s) |
| `MAX_UPLOAD_BYTES` | `10485760` (10 MB) | Maximum accepted upload payload size |
| `MIN_IMAGE_WIDTH` / `MIN_IMAGE_HEIGHT` | `120` / `80` | Minimum accepted image dimensions (px) |
| `MIN_BLUR_VARIANCE` | `35.0` | Laplacian variance threshold flagging low sharpness |
| `MIN_FIELD_CONFIDENCE` | `40.0` | Confidence threshold below which demographic fields abstain |
| `MIN_AADHAAR_CONFIDENCE` | `45.0` | Confidence threshold below which Aadhaar extraction abstains |
| `ALLOW_UNVERIFIED_AADHAAR` | `false` | If `false`, rejects 12-digit candidates failing Verhoeff checksum |
| `APP_ENV` / `LOG_LEVEL` | `development` / `INFO` | Runtime environment metadata |

---

## Running Tests

Run the core unit, extractor, and API tests against the synthetic fixtures ([`data/synthetic/`](data/README.md)):

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_verhoeff.py tests/test_extractors.py tests/test_api.py -v
```

---

## Docker Deployment

The provided [`Dockerfile`](Dockerfile) builds a non-root Python 3.12 image with `tesseract-ocr` (`eng`) and `uvicorn`:

```bash
docker build -t aadhaar-extractor:latest .
docker run --rm -p 8000:8000 -e APP_ENV=production aadhaar-extractor:latest
```

Then visit `http://127.0.0.1:8000/` or probe `http://127.0.0.1:8000/health`.
