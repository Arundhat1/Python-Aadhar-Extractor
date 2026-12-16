# Prompt 29 — Packaging, Cross-Platform Startup & Token UX Report

**Status:** Windows source launcher (`start.bat`), Windows standalone executable (`dist/DocumentAI/DocumentAI.exe` via `DocumentAI.spec`), cross-platform source script (`start.sh`), persistent `.env` token management, `.gitignore`, and `README.md` completed and verified on Windows 11. Docker configuration and core extraction logic remain **unchanged**.  
**Privacy:** Zero secrets, `LOCAL_API_TOKEN` values, real identity documents, or real PII appear in this report or startup logs.

---

## 1. Status Matrix (Built vs Installed vs Launched vs Verified vs Not Tested)

| Component / Target | Built | Installed | Launched | Tested Live (HTTP/CLI) | Verified on Target Platform | Not Tested / Notes |
|---|---|---|---|---|---|---|
| **Windows Standalone EXE** (`dist/DocumentAI/DocumentAI.exe`) | Yes (`pyinstaller==6.22.3`, `--onedir`, `DocumentAI.spec`) | Standalone dir (`538` files, `253.41 MiB`) | Yes (detached from `.venv`, clean env) | Yes (`/health`, `/`, `/extract`, `/extract-document` across all 5 doc types + PDF + conflict + restarts) | **Verified on Windows 11** (`10.0.26300-SP0`) | Tested with local Tesseract installed; missing-Tesseract host behavior relies on `PATH` discovery warning/health flag |
| **Windows Source Launcher** (`start.bat`) | N/A (batch script) | Verified with repo `.venv` (Python `3.12.10`) | Yes (`cmd.exe /c start.bat`) | Yes (`.env` persistence, restart reuse, env override, port conflict, `401`/`200`) | **Verified on Windows 11** | `.venv` already existed during run; cold-start venv creation branch inspected only |
| **macOS / Linux Launcher** (`start.sh`) | N/A (bash script) | LF normalized (`\n` only) | No (no macOS/Linux host available) | Syntax check only (`bash -n start.sh` -> exit `0` via Git Bash) | **Not tested on macOS/Linux** | Runtime `.venv` creation, `pip install`, and native PyInstaller macOS/Linux executables **not built or tested** |
| **Chrome Extension** (`extension/`) | Manifest V3 (`manifest.json`, `popup.html`, `popup.js`) | Checked via `node --check` & pytest asset tests | Previously E2E verified in Prompt 19/24 baseline | Yes (unchanged token persistence in `localStorage` + `http://127.0.0.1:8008`) | **Verified compatibility on Windows** | Unchanged by Prompt 29; clearing extension storage/reinstall requires re-pasting token |

---

## 2. Packaging Architecture & PyInstaller Decision

- **Selected Packaging Format:** **Directory-based (`--onedir`)** build via [`DocumentAI.spec`](DocumentAI.spec) producing `dist/DocumentAI/DocumentAI.exe` (`538` files, **`253.41 MiB`** total).
- **Why `--onedir` over `--onefile`:** Bundling OpenCV, `numpy`, `onnxruntime`, `rapidocr` models (`13.08 MiB`), and native `pdfium.dll` (`pypdfium2_raw`) inside `--onefile` forces extracting hundreds of megabytes to a temporary `_MEIxxxx` directory on every startup, slowing launch and risking Windows Defender / temp-cleanup failures. `--onedir` launches reliably and keeps `.env` directly alongside `DocumentAI.exe`.
- **What `DocumentAI.spec` Bundles vs Excludes:**
  - **Bundled:** FastAPI, Uvicorn (`collect_submodules`), `src/api/ui.html`, OpenCV, `pypdf`, `pypdfium2` + `pypdfium2_raw` (`pdfium.dll`), `pytesseract` wrapper, `onnxruntime`, and `rapidocr` with **only** the 3 PP-OCRv5 EN Passport MRZ fallback checkpoints (`ch_PP-OCRv5_det_mobile.onnx`, `en_PP-OCRv5_rec_mobile.onnx`, `ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx`). Verified neither `torch/` nor `gliner/` exists under `dist/DocumentAI/_internal`.
  - **Excluded:** `torch`, `transformers`, `gliner`, `tokenizers`, `sentencepiece`, `safetensors`, `huggingface_hub`, `pandas`, `scipy`, `matplotlib`, `pytest` (avoiding `> 1.7 GiB` bloat; Resumes degrade gracefully to `status="semantic_unavailable"`).
- **External Runtime Dependencies Required on Target Hosts:**
  - **Tesseract OCR binary + `eng.traineddata`** (installed on `PATH`, `TESSERACT_CMD`, or `C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows; `brew install tesseract` on macOS; `apt-get install tesseract-ocr tesseract-ocr-eng libglib2.0-0` on Debian/Ubuntu).

---

## 3. Token Persistence & Security Behavior

- **Mechanism (`src/config.py`, `src/server.py`):**
  - `load_dotenv_file()` uses stdlib-only parsing (preserving explicit shell/process env vars: `LOCAL_API_TOKEN` env override never gets overwritten by `.env` and never modifies `.env`).
  - `ensure_persistent_local_token()` (invoked by `start.bat`, `start.sh`, and frozen `DocumentAI.exe` via `--ensure-token`) reuses an existing non-placeholder token in env/`.env` or generates one once with `secrets.token_urlsafe(32)` and writes it to `.env` (next to `DocumentAI.exe` when frozen, or project root/working dir in source mode).
  - Bare `python -m src.server` loads `.env` if present and fails closed (`exit 2`) if no valid token exists.
- **Leakage & Boundary Verification:**
  - Live `DocumentAI.exe` and `start.bat` captures confirmed the generated token never appeared in terminal `stdout`/`stderr`, `GET /health`, `GET /` HTML UI, or error messages (`exit 1` port conflicts).
  - Both launchers bind exclusively to `127.0.0.1:8008` by default, verify `Host`/`Origin`/`X-Local-Token`, and never terminate existing listeners (`exit 1` with actionable error).
  - **Threat Limitation:** Local token + Origin validation defends against unauthorized browser/cross-origin requests, **not** against malware or another process running under the same OS user account. `.env` is ignored by [`.gitignore`](.gitignore) alongside `build/`, `dist/`, `*.exe`, `*.msi`, and `*.manifest`.

---

## 4. Synthetic Extraction Verification inside `dist/DocumentAI/DocumentAI.exe`

Executed against a live `DocumentAI.exe` process completely detached from `.venv` (`VIRTUAL_ENV`, `PYTHONPATH`, `PYTHONHOME`, and `LOCAL_API_TOKEN` scrubbed):

| Endpoint / Synthetic Document | HTTP Status | Observed Result |
|---|---|---|
| `GET /health` | `200` | `status="ok"`, `tesseract_configured="true"`, `gliner_loaded="false"` |
| `GET /` | `200` | Web upload UI served; no token injected |
| `POST /extract-document` (no / wrong token) | `401` | Rejected cleanly |
| `POST /extract-document` (bad `Origin`) | `403` | Rejected cleanly |
| `POST /extract` (`synth_001.png` legacy) | `200` | Valid Aadhaar `"999000000011"` extracted |
| `POST /extract-document` (`synth_001.png` Aadhaar) | `200` | `document_type="aadhaar"`, `status="success"`, `gliner_status="not_required"` |
| `POST /extract-document` (`pan_001.png` PAN) | `200` | `document_type="pan"`, `status="success"` |
| `POST /extract-document` (`resume_001.png` Resume) | `200` | `document_type="resume"`, `status="semantic_unavailable"`, `gliner_status="unavailable"` |
| `POST /extract-document` (`cert_degree_text.pdf`) | `200` | `document_type="certificate"`, `input_format="pdf_text"`, `status="success"` |
| `POST /extract-document` (`cert_degree_image.pdf`) | `200` | `document_type="certificate"`, `input_format="pdf_image"`, `status="success"` |
| `POST /extract-document` (`passport_valid_mrz_text.pdf`) | `200` | `document_type="passport"`, `input_format="pdf_text"`, `Z9876543`, `status="success"` |
| `POST /extract-document` (`passport_valid_mrz_image.pdf`) | `200` | `document_type="passport"`, `input_format="pdf_image"`, `extraction_method="tesseract_plus_rapidocr_mrz_fallback"`, `K1234567`, `confidence_scale="rapidocr_pct"` |

---

## 5. Files Created/Modified, Verification & Git Status

- **Created:** [`DocumentAI.spec`](DocumentAI.spec), [`start.bat`](start.bat), [`start.sh`](start.sh), `reports/packaging_report.md`.
- **Modified:** [`src/config.py`](src/config.py), [`src/server.py`](src/server.py), [`src/api/app.py`](src/api/app.py), [`tests/test_document_ai.py`](tests/test_document_ai.py), [`.gitignore`](.gitignore), [`README.md`](README.md). *(Note: `pyinstaller==6.22.3` was installed into `.venv` as a build tool; `requirements.txt`, `Dockerfile`, and extraction behavior are unchanged.)*
- **Checks Executed:**
  - `node --check extension/popup.js` -> `exit 0`.
  - Git Bash `bash -n start.sh` -> `exit 0` (runtime execution on macOS/Linux **not tested**).
  - Live `DocumentAI.exe` & `start.bat` E2E harness -> all assertions passed.
  - Full bare `pytest -v` regression suite executed after final file updates (`119`-test baseline; see run output summary).
- **Git HEAD:** `c75d386` (uncommitted local changes only; zero commits or pushes performed).
