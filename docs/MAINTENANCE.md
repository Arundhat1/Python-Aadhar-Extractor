# Maintenance & Release Guide

This guide defines proportionate operational practices for maintaining the **Document AI Pipeline** as a solo-maintained, local-first software project.

---

## 1. Issue Triage & Security Handling

- **Submitting Reproducible Bug Reports:** Record operating system, Python version, Tesseract version (`tesseract --version`), startup mode (`start.bat`, `start.sh`, `DocumentAI.exe`, Docker, or Docker Compose), input file type (`PNG`/`JPG`/`PDF`), and exact error/traceback. **Never attach real Aadhaar, PAN, passport, resume, or certificate documents or `.env` tokens to issues or logs.** Reproduce bugs using synthetic fixtures (`data/synthetic/`) or newly created synthetic examples.
- **Severity Tiers:**
  - **P0 (Critical):** Accidental external data transmission, token/PII logging, `Host`/`Origin`/`X-Local-Token` bypass, or accidental weakening of Verhoeff / TD3 check-digit rejections.
  - **P1 (High):** Startup failure (`start.bat`, `start.sh`, `DocumentAI.exe`), API `500` crash on valid uploads, corrupted `.env` token handling, or silent suppression of manual-review warnings.
  - **P2 (Medium):** Extraction accuracy/layout bugs on specific document formats, false disagreements, or Chrome popup UI rendering issues.
  - **P3 (Low):** Documentation clarity, non-blocking warnings, or cosmetic UI adjustments.
- **Security Handling:** Treat `.env` / `LOCAL_API_TOKEN` exposure locally as requiring immediate token deletion/regeneration (delete `LOCAL_API_TOKEN` line from `.env` and restart backend; update token once in Chrome extension). Fix P0/P1 bugs before feature work and verify every fix with focused regression tests plus `pytest -v`.

---

## 2. Dependency Maintenance Policy

Do **not** blindly upgrade all packages simultaneously; pin major compatibility bounds and validate systematically:

| Component | Role | Upgrade Cadence / Rule & Required Verification |
|---|---|---|
| **Python (`3.12`)** | Target runtime | Stay on patched `3.12.x` releases; re-run full `pytest -v` and rebuild `DocumentAI.spec` on minor upgrades. |
| **FastAPI / Uvicorn / Pydantic** | Local HTTP server & schemas | Upgrade only for security patches or Python compatibility; verify `/health`, `/extract`, `/extract-document`, and OpenAPI/popup parity. |
| **OpenCV / Pillow / NumPy** | Preprocessing & array ops | Verify `test_preprocessing_variants.py`, image decoding, and `DocumentAI.spec` DLL bundling after upgrades. |
| **pypdf / pypdfium2** | Text-layer PDF & rasterization | Keep `!=4.30.1` constraint on `pypdfium2`; always verify `test_pdf_support.py`, `test_multipage_pdf.py`, and `pdfium.dll` inside `DocumentAI.exe`. |
| **Tesseract OCR (`pytesseract`)** | Primary OCR engine | Host binary + `eng.traineddata`; verify Passport `<` MRZ behavior (`test_passport_mrz_fallback.py`) and Aadhaar synthetic suite (`22` docs). |
| **ONNX Runtime / RapidOCR** | Scoped Passport MRZ fallback (`PP-OCRv5 EN`) | Keep isolated to `Passport` MRZ fallback only; verify `test_passport_mrz_fallback.py`, offline checkpoint availability, and rebuild `DocumentAI.spec` if upgraded. |
| **GLiNER (`torch` / `transformers`)** | Optional lazy-loaded Resume extractor | Native `.venv` only (excluded from Docker and `DocumentAI.exe`); verify `test_semantic_gliner.py`, `test_precedence_and_heldout.py`, and `test_p15_resume_and_integrity.py` after any upgrade. |

---

## 3. Model & Weight Management

- **GLiNER (`urchade/gliner_multi-v2.1`):** Lazy-loaded once on first Resume or unlabelled Certificate request via `LazyGlinerManager`. Keep weights in the user's Hugging Face cache; never bundle weights into Docker or `DocumentAI.exe`, and preserve `status="semantic_unavailable"` graceful fallback.
- **RapidOCR PP-OCRv5 EN:** Uses `ch_PP-OCRv5_det_mobile.onnx` (`4.60 MiB`), `en_PP-OCRv5_rec_mobile.onnx` (`7.51 MiB`), and `ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx` (`0.97 MiB`) explicitly configured in `src/ocr/experimental_rapidocr.py`. Do not swap to PP-OCRv6 or Devanagari for Passport MRZ without re-running the Prompt 24/25 scan benchmark.
- **Tesseract Traineddata:** Hosts must retain compatible `eng.traineddata`. Do not deploy Docker images without `tesseract-ocr-eng`.

---

## 4. Evaluation & Calibration Maintenance

- **Frozen Synthetic Regression Suite:** Frozen fixtures and SHA-256 manifests (`data/synthetic/certificate/`, `passport/`, `passport_mrz_scans/`, `heldout/`, `heldout_resumes_p15/`, `pdf/`, `pdf_multipage/`) must not be edited to pass failing tests; checksum tests detect tampering automatically.
- **Evidence Boundaries:**
  - Real-document accuracy is established only on eight reused, in-sample anonymized Aadhaar cards (`aadhar/` + `Aadhar autofulfill.csv`).
  - PAN, Resume, Certificate, and Passport accuracy claims apply **strictly to synthetic fixtures** (`real-document accuracy unmeasured`).
  - Confidence scales (`ocr_pct`, `rapidocr_pct`, `model_score`, `pdf_text`) remain uncalibrated (`reports/confidence_calibration_report.md`) and must never override Verhoeff or TD3 check digits.
- **When Re-Evaluation Is Required:** Run a scoped benchmark before shipping if OCR engines, confidence thresholds, MRZ/Verhoeff rules, or preprocessing defaults change — or if a consented real-document evaluation set is introduced later.

---

## 5. Release & Chrome Extension Versioning

- **Semantic Versioning:**
  - **`v1.0.0`:** Initial project completion baseline.
  - **`PATCH` (`1.0.x`):** Bug fixes, security hardening, startup/packaging fixes, dependency security bumps.
  - **`MINOR` (`1.x.0`):** Backward-compatible extractor improvements, UI enhancements, or optional capabilities.
  - **`MAJOR` (`x.0.0`):** Breaking API schemas (`/extract`, `/extract-document`), removed endpoints, or incompatible extension/backend protocols.
- **Chrome Extension Release Triggers:** Any change under `extension/` (`manifest.json`, `popup.html`, `popup.js`, `icons/`) requires incrementing `"version"` in `extension/manifest.json`, running `node --check extension/popup.js`, verifying unpacked loading in Chrome (`chrome://extensions`), rebuilding the separate extension ZIP, updating its SHA-256 record, and (if published) uploading the new ZIP to the Chrome Web Store Developer Dashboard.
