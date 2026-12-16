# Chrome Web Store Listing & Privacy Submission Package

## 1. Store Metadata & Listing Copy

- **Extension Name (Manifest `name`):** `Document AI - Private Local Document Extractor` (48 chars; max 75)
- **Suggested CWS Display Name:** `Document AI — Private Local Document Extractor`
- **Version:** `0.1.0` (Manifest V3)
- **Category:** Productivity / Developer Tools
- **Language:** English

### Short Description (`97` characters; CWS max `132` characters)
> Extract Aadhaar, PAN, Resume, Certificate & Passport fields locally via your 127.0.0.1 backend.

### Detailed Description
Document AI — Private Local Document Extractor provides a browser popup interface for extracting structured fields from user-selected documents using your own locally running FastAPI Document AI backend (`http://127.0.0.1:8008`).

**Important Requirement — Local Companion Backend:**
This extension does **not** perform OCR or machine-learning inference inside the browser and does **not** connect to any cloud extraction API. You must install and run the accompanying Document AI local backend on your own computer (`start.bat`, `start.sh`, or the standalone Windows executable) before uploading files through the popup.

**Supported Documents & Formats:**
- **Document Types:** Aadhaar cards, PAN cards, Resumes (when optional GLiNER is enabled in your local Python backend), Education/Professional Certificates, and Indian Passports (including ICAO TD3 MRZ check-digit verification).
- **Input Formats:** PNG, JPG, JPEG, and PDF (up to 10 MiB; text-layer and rasterized image-only PDFs).

**Workflow:**
1. Start the local Document AI backend on `127.0.0.1:8008`.
2. Paste your one-time `LOCAL_API_TOKEN` (from your local `.env` file) into the extension popup. The token is saved in extension `localStorage` so it persists across popup sessions unless browser storage is cleared or the extension is reinstalled.
3. Choose a local PNG, JPG, JPEG, or PDF document and click **Extract Document**.
4. Review all extracted fields, confidence metadata (`ocr_pct`, `rapidocr_pct`, `model_score`, `pdf_text`), validation status (Verhoeff checksum, TD3 check digits, PAN regex), and manual-review warnings.
5. Edit any incorrect or missing value directly in the table and click **Download JSON** to save the structured result locally.

**Accuracy & Usage Disclosures:**
- **Evaluation Scope:** Aadhaar extraction has been tested on synthetic fixtures and a small reused in-sample evaluation of eight anonymized cards. PAN, Resume, Certificate, and Passport accuracy has been tested on synthetic fixtures only; real-world accuracy for those document types has not been independently measured.
- **No Guarantees:** OCR confidence and model scores do not guarantee correctness. Always manually verify extracted values before using them. This tool is not government-approved, officially affiliated with UIDAI/Income Tax/Passport Seva, or certified for identity verification.

---

## 2. Privacy Practices & Data Usage Disclosure (Matched to Code)

Inspection of `extension/manifest.json`, `extension/popup.html`, and `extension/popup.js`:

- **Single Purpose Statement:** Provides a local-only popup uploader for user-selected document files (`PNG`, `JPG`, `JPEG`, `PDF`), displays editable structured extraction fields returned by the user's local loopback backend (`http://127.0.0.1`), and exports the corrected JSON locally.
- **Does the extension collect or transmit user data to remote/external servers?** **No.** Uploads go strictly to user-configured `http://127.0.0.1:<port>/extract-document` (`default: 8008`) with user-provided `X-Local-Token`. Zero external APIs, analytics SDKs, telemetry, or remote JS exist.
- **What does the extension store locally?** Only two configuration items in `window.localStorage`: `local_doc_ai_api_token` (user's local backend token) and `local_doc_ai_port` (local port, default `8008`). Document files and extracted JSON responses are kept only in popup memory until closed or exported via user-initiated `Download JSON`.
- **Does the extension read open tabs, browsing history, cookies, or page DOM?** **No.** No `content_scripts`, no `tabs`, `history`, `cookies`, or `webRequest` permissions exist.
- **CWS Privacy Policy URL Requirement:** Before submitting in the Chrome Web Store Developer Dashboard, host a concise static Privacy Policy page on the project's public/documentation site confirming local-only loopback transfer, zero remote transmission, and `localStorage` configuration persistence.

---

## 3. Permissions Justification

- **`permissions: []`:** No Chrome extension APIs (`tabs`, `scripting`, `storage`, `activeTab`, `cookies`, `history`) are requested. Zero background service worker runs continuously.
- **`host_permissions: ["http://127.0.0.1/*"]`:** Required solely so the popup `fetch()` calls to `http://127.0.0.1:<port>/extract-document` (with `X-Local-Token`) succeed under Manifest V3 CSP/host rules without accessing any internet origin (`http://*`, `https://*`, or `<all_urls>` are deliberately excluded).

---

## 4. Local-Backend Architecture Review Considerations

Per Chrome Web Store Program Policies (`developer.chrome.com/docs/webstore`):
- **Single Purpose & Companion Server Scrutiny:** Because core OCR/ML extraction requires a separate local companion service running on `127.0.0.1:8008`, reviewers scrutinize extensions that appear "incomplete out of the box" without an external app.
- **Mitigations Implemented:**
  - The store description prominently explains the local backend prerequisite.
  - `extension/popup.js` fails gracefully when the backend is stopped (clear connection error instead of crashing or blank UI) and shows the exact endpoint and extension ID tip (`ALLOWED_EXTENSION_IDS`).
  - No remote code execution, minimal loopback-only `host_permissions`.
- **Uncertainty:** Automated or manual CWS reviewers may still ask why a standalone HTTP server (`http://127.0.0.1/*`) is used instead of Chrome's `nativeMessaging` API (`chrome.runtime.connectNative`). Store approval therefore **cannot be guaranteed** ahead of manual CWS review.

---

## 5. Store Visual Assets & Manual Capture Checklist

### Icons Included in Extension Package
- `extension/icons/icon16.png` (`16x16` RGBA PNG)
- `extension/icons/icon48.png` (`48x48` RGBA PNG)
- `extension/icons/icon128.png` (`128x128` RGBA PNG — required by CWS)

### Manual Screenshot & Promotional Asset Checklist (Required Before CWS Upload)
Automated unpacked Chrome (`159.0.8154.59`) ignores `--load-extension`, and no CWS developer account is authenticated. Capture the following **using synthetic fixtures only** (e.g. `data/synthetic/images/synth_001.png`, `data/synthetic/pdf/files/pdf_text_aadhaar.pdf`), masking or clearing `LOCAL_API_TOKEN` first:

1. **Screenshot 1 (`1280x800` PNG/JPEG):** Open popup + local endpoint (`127.0.0.1:8008`) showing password-masked token field (`••••••`) and ready upload selector.
2. **Screenshot 2 (`1280x800`):** Synthetic fixture selected (`synth_001.png` or `passport_valid_mrz_text.pdf`) showing filename and size indicator.
3. **Screenshot 3 (`1280x800`):** Extracted results table showing `document_type`, `Verhoeff Valid` / `mrz_verified` badges, and confidence notes.
4. **Screenshot 4 (`1280x800`):** Editable input field modified (`user_corrected` edit count shown) + manual-review indicator badge visible.
5. **Screenshot 5 (`1280x800`):** Expanded **Preview Export JSON** and **Download JSON** control with zero real PII or tokens visible.
6. **Small Promotional Tile (`440x280` PNG/JPEG):** Required by the CWS Store Listing form.

*(Note: A web UI capture using synthetic `resume_001.png` exists in session artifacts, not the `1280x800` Chrome extension popup captures listed above.)*

---

## 6. Submission Status: **C. Deferred**

Submission to the Chrome Web Store is **deferred** for the following concrete blockers:
1. **Developer Account & Fee:** No Google Chrome Web Store developer account is registered or authenticated (requires user action: $5 USD one-time fee, verified contact email, legal agreement acceptance).
2. **Public Privacy Policy URL & Store Assets:** Requires a hosted public Privacy Policy link, `1280x800` manual popup screenshots, and a `440x280` promotional tile.
3. **Local-Companion Policy Review Risk:** Loopback companion architecture requires explicit reviewer justification vs `nativeMessaging`.

**Supported Distribution Path Today:** The unpacked extension in `extension/` and the verified clean ZIP under `dist/` work immediately via `chrome://extensions` (**Developer mode -> Load unpacked**) alongside `start.bat`, `start.sh`, or `dist/DocumentAI/DocumentAI.exe`.
