<<<<<<< HEAD
# Document AI Pipeline — Privacy-First Local Document Extractor

Local-first multi-document information extraction system combining a **Chrome Extension (`extension/`)**, a **FastAPI backend (`127.0.0.1:8008`)**, deterministic validators, OpenCV + Tesseract OCR, scoped RapidOCR PP-OCRv5 EN Passport MRZ fallback, optional lazy-loaded GLiNER semantic extraction (`urchade/gliner_multi-v2.1`), and `pypdf`/`pypdfium2` PDF support.

**Architecture:** `Chrome Extension (Manifest V3) -> Local FastAPI Backend (http://127.0.0.1:8008) -> OCR & Deterministic/Semantic Extraction Pipeline`

All document processing runs locally on your machine — no uploaded documents or extracted PII are transmitted to external APIs or stored persistently by default.

---

## Supported Documents & Inputs

- **Document Types:** Aadhaar cards, PAN cards, Resumes (full semantic extraction requires optional GLiNER in native Python `.venv`), Education & Professional Certificates, and Indian Passports (ICAO TD3 MRZ parsing & check digits).
- **Input Formats:** `PNG`, `JPG`, `JPEG`, and `PDF` (embedded text-layer PDFs and rasterized image-only PDFs, including multi-page Resume PDFs).
- **Key Safeguards:**
  - Strict Verhoeff (`Aadhaar`), regex (`PAN`), date guardrails, and ICAO TD3 4x check digits (`Passport`).
  - Independent confidence metadata (`ocr_pct`, `rapidocr_pct`, `model_score`, `pdf_text`) kept separate from checksum validity (`confidence_calibration_report.md`).
  - Browser popup & web UI (`GET /`, `POST /extract`, `POST /extract-document`, `GET /health`) supporting editable extracted fields and local JSON export.

---

## Prerequisites

- **Python 3.12** (tested with `3.12.10`)
- **Tesseract OCR** (`eng` traineddata) installed on the host or inside Docker

---

## Local Setup & Quick Start

All document extraction runs locally on `127.0.0.1:8008` (no cloud uploads).

### Windows (`start.bat` or Standalone Executable)

1. **Install Tesseract OCR (`eng` traineddata):** Install to `C:\Program Files\Tesseract-OCR\` (or add `tesseract` to `PATH` / set `TESSERACT_CMD`).
2. **Source Startup (Recommended — full pipeline + optional GLiNER/RapidOCR):**
   Double-click [`start.bat`](start.bat) (or run `start.bat` from Command Prompt/PowerShell). On first launch it verifies Python 3.12 / `.venv` and dependencies, generates a persistent `LOCAL_API_TOKEN` in `.env` (never overwriting an existing `.env` token or printing it to console), checks port `8008` without killing existing processes, and starts the backend on `http://127.0.0.1:8008`.
3. **Standalone Windows Executable (`dist/DocumentAI/DocumentAI.exe`):**
   Built via `.\.venv\Scripts\pyinstaller.exe --noconfirm --clean DocumentAI.spec` (directory-based `--onedir` build). Double-clicking `dist\DocumentAI\DocumentAI.exe` creates/reuses `.env` alongside `DocumentAI.exe`, bundles `pypdfium2`/PDFium and optional RapidOCR PP-OCRv5 EN Passport MRZ fallback checkpoints (if present at build time), and intentionally excludes PyTorch/GLiNER (`Resume` uploads return `status="semantic_unavailable"` gracefully). Target hosts still require **Tesseract OCR** (`eng`).

### macOS & Linux (`start.sh`)

1. **Install prerequisites:** Python 3.12 + Tesseract OCR:
   - macOS: `brew install python@3.12 tesseract`
   - Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv tesseract-ocr tesseract-ocr-eng libglib2.0-0`
2. **Run:** `chmod +x start.sh && ./start.sh` (creates `.venv`, installs `requirements.txt`, generates/reuses persistent `.env` token, checks port `8008`, and starts on `127.0.0.1:8008`).
3. **Platform Notice:** Native macOS/Linux source execution and native macOS/Linux PyInstaller binaries have **not** been tested on target macOS/Linux hosts (only shell syntax was verified via `bash -n start.sh`).

### Chrome Extension Setup & Token Persistence

1. Start the local backend (`start.bat`, `start.sh`, or `dist\DocumentAI\DocumentAI.exe`).
2. Open Chrome -> `chrome://extensions` -> enable **Developer mode** -> click **Load unpacked** and select [`extension/`](extension/). *(Chrome Web Store submission is currently **deferred** — see [`docs/CHROME_WEB_STORE_LISTING.md`](docs/CHROME_WEB_STORE_LISTING.md); no published Chrome Web Store listing or GitHub Release ZIP exists yet.)*
3. Open `.env`, copy the auto-generated `LOCAL_API_TOKEN` value once, open the extension popup, and paste it into **Local Token** (saved in extension `localStorage` across sessions unless storage is cleared or the extension is reinstalled).
   - *Security note:* Automatic token pairing is intentionally omitted to avoid unauthenticated loopback token endpoints or broader permissions (`nativeMessaging`). Optionally pin your unpacked ID via `ALLOWED_EXTENSION_IDS` in `.env`.
4. Select a `PNG`, `JPG`, `JPEG`, or `PDF` document, click **Extract Document**, review/edit extracted fields (`ocr_pct`, `rapidocr_pct`, `model_score`, `pdf_text`), and export with **Download JSON**.
   - *Scope note:* **Arbitrary webpage form autofill is not supported.** The extension only handles document selection, local extraction, field review/editing, and JSON export.

### Privacy, Token Scope & Extraction Limitations

- **Local-only secret scope:** `.env` holds `LOCAL_API_TOKEN` and is gitignored (`never commit or share it`). `LOCAL_API_TOKEN` defends against unauthorized browser-origin requests (`Host`/`Origin`/`X-Local-Token` checks), **not** against malware or another process running under the same OS user account.
- **Manual review & model boundaries:** OCR confidence and GLiNER scores do not prove correctness; manually review extracted values before use. GLiNER is optional (`Resume` + fallback), RapidOCR is scoped strictly to Passport MRZ fallback, and Docker remains a separate minimal Tesseract-only deployment (see [Docker Deployment](#docker-deployment)).

### Manual Uvicorn / Python Execution

```powershell
.\.venv\Scripts\python.exe -m src.server --ensure-token
```

Or open `http://127.0.0.1:8008/` directly in a browser for the local web upload UI (`GET /health` returns readiness without exposing secrets).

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

## Evaluation Scope & Known Limitations

1. **Aadhaar Real-Document Evidence:** Real-document accuracy was measured only on eight reused, in-sample anonymized Aadhaar cards (not independent validation). Real Aadhaar images have been removed from the working tree for publication safety.
2. **PAN, Resume, Certificate & Passport Evidence:** Evaluated on synthetic fixtures ([`data/synthetic/`](data/README.md)) only; real-world accuracy has **not** been measured for these document types.
3. **Confidence vs Correctness:** OCR confidence and GLiNER scores are uncalibrated indicators (`reports/confidence_calibration_report.md`) and never guarantee correctness.
4. **Manual Verification:** Always manually review extracted values and review reasons before relying on or exporting them.
5. **Windows Packaged Executable (`DocumentAI.exe`):** Intentionally excludes PyTorch/GLiNER (`Resume` semantic extraction returns `status="semantic_unavailable"` gracefully) and requires **Tesseract OCR** (`eng`) installed separately on the host. No GitHub Release ZIP is published; build locally via `DocumentAI.spec`.
6. **macOS / Linux Startup (`start.sh`):** Source-based only and **runtime-unverified** on target macOS/Linux machines (`bash -n start.sh` syntax-checked on Windows).
7. **Chrome Extension Scope:** Requires the local backend running on `127.0.0.1:8008`, performs no standalone browser OCR/ML, and does **not** support arbitrary webpage form autofill.
8. **Docker Deployment:** Remains a minimal Tesseract-only deployment intentionally excluding GLiNER (`Resume` semantic unavailable) and RapidOCR Passport fallback.

---

## Distribution Status & Maintenance

- **Chrome Extension:** Ready and verified for local **unpacked installation** via `chrome://extensions` (`extension/`). Chrome Web Store listing, privacy disclosures, and permissions rationale are documented in [`docs/CHROME_WEB_STORE_LISTING.md`](docs/CHROME_WEB_STORE_LISTING.md) with Store submission **deferred** (not published).
- **Windows Executable & Source Launchers:** Verified on Windows 11 (`start.bat` and `dist/DocumentAI/DocumentAI.exe`; [`reports/packaging_report.md`](reports/packaging_report.md)).
- **Docker:** Separate minimal Tesseract-only configuration (`Dockerfile`, `docker-compose.yml`; live container builds unverified where host Docker daemon was unavailable).
- **Maintenance & Releases:** See [`docs/MAINTENANCE.md`](docs/MAINTENANCE.md).

---

## Running Tests

Run the complete test suite (`pytest`) against the frozen synthetic fixtures ([`data/synthetic/`](data/README.md)):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Docker Deployment

The provided [`Dockerfile`](Dockerfile) builds a non-root Python 3.12 image with `tesseract-ocr` (`eng`) and `uvicorn`:

```bash
docker build -t aadhaar-extractor:latest .
docker run --rm -p 8000:8000 -e APP_ENV=production aadhaar-extractor:latest
```

Then visit `http://127.0.0.1:8000/` or probe `http://127.0.0.1:8000/health`.

### Docker vs Native Capabilities

The Docker image (`Dockerfile` + `requirements.txt`) is a **minimal Tesseract-only deployment** (`python:3.12-slim`, `tesseract-ocr`, `pypdf`, `pypdfium2`, OpenCV, FastAPI/Uvicorn):

- **Supported in minimal Docker:** Aadhaar (image & text-layer PDF), PAN (image & text-layer PDF), Certificate (image & text-layer PDF), Text-layer PDF Passports, and VIZ fields on image-only Passports.
- **Excluded in minimal Docker — GLiNER Resume extraction (native `.venv` only):** PyTorch/Transformers/`gliner` (`urchade/gliner_multi-v2.1`) are intentionally excluded to avoid adding ~1.7 GiB of runtime packages and model weights and ~2.1–2.7 GiB peak RAM overhead. Evaluating `gliner` ONNX/INT8 export did not bypass PyTorch because `gliner` unconditionally imports `torch` even in ONNX Runtime mode and has not been integrated. In Docker, Resume uploads return `status="semantic_unavailable"` (`gliner_status="unavailable"`, `needs_manual_review=True`) with deterministic contact/demographic fallback fields preserved.
- **Excluded in minimal Docker — RapidOCR Passport MRZ fallback (native `.venv` only):** `rapidocr`, `onnxruntime`, and the explicitly configured PP-OCRv5 EN checkpoints (`13.08 MiB`, not bundled in the `rapidocr` PyPI wheel) are intentionally omitted from the minimal Docker image (`~117 MiB` on disk plus ~468–579 MiB ONNX Runtime RSS overhead; live container builds remain unverified where Docker daemon is unavailable). In Docker, image-only Passports run Tesseract-only: if Tesseract fails TD3 MRZ validation, `rapidocr_mrz_fallback_unavailable` is recorded in `review_reasons` and `needs_manual_review=True` is set.
