# Browser-First Product Architecture and CI/CD Assessment

**Project:** Document AI Pipeline (`Python-Aadhar-Extractor`)  
**Date:** 2026-12-20  
**Scope:** Architecture, security, privacy, cross-browser compatibility, GitHub Actions CI/CD design, and release readiness assessment only. Zero application code, manifests, workflows, dependencies, or Git history were modified.  
**Target Product Shape:** Strictly two runtime components — **(1) Portable WebExtensions-compatible Browser Extension** and **(2) Existing Local Loopback FastAPI Backend** (`127.0.0.1`). Explicitly excludes desktop applications, PyInstaller packaging/installers, Native Messaging hosts, cloud document processing, hosted backend services, user accounts/cloud sync, separate desktop UIs, or new ML model architectures.

---

## 1. Existing Architecture and Implementation Status

This section strictly separates verified repository capabilities from proposed future additions.

### 1.1 Verified Implemented Capabilities
- **Local FastAPI Backend ([`src/api/app.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/api/app.py), [`src/server.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/server.py), [`src/config.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/config.py)):**
  - `AppConfig` binds to `127.0.0.1:8008` by default and persists `local_api_token` (`secrets.token_urlsafe(32)`) to `.env` when started with `--ensure-token` via `ensure_persistent_local_token()`.
  - Request guardrails: `_HOST_ALLOW_RE` permits only `127.0.0.1` (optional port) and `testserver`. `_build_origin_regex` permits only `http://127.0.0.1` (optional port) and `chrome-extension://<32-char-id>` (or explicit `allowed_extension_ids` from `ALLOWED_EXTENSION_IDS`). `_verify_local_request` enforces Host, Origin, and constant-time `hmac.compare_digest` check against `X-Local-Token`.
  - Endpoints:
    - `GET /health` (`_verify_host_and_origin`): returns `status`, `env`, `tesseract_configured`, and `gliner_loaded` (zero secrets or PII exposed).
    - `GET /` (`_verify_host_and_origin`): serves static local upload HTML (`_UI_HTML_PATH`).
    - `POST /extract` (`_verify_host_and_origin`): legacy Aadhaar extractor returning `ExtractionResponse`.
    - `POST /extract-document` (`_verify_local_request`): multi-document extraction returning `DocumentExtractionResponse` / `DocumentExtractionResult`.
- **Extraction Pipeline & Validators ([`src/document_ai.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/document_ai.py), [`src/semantic/schema.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/semantic/schema.py)):**
  - Accepted input formats: `.png`, `.jpg`, `.jpeg`, `.pdf` (`ALLOWED_EXTENSIONS`), enforced up to `max_upload_bytes`.
  - Document types: `aadhaar`, `pan`, `resume`, `certificate`, `passport`, `unknown`.
  - Deterministic extractors + validators (Aadhaar Verhoeff checksum, PAN format regex, TD3 Passport MRZ structure & check digits) take strict precedence over optional lazy-loaded GLiNER semantic candidates (`deterministic_candidate`, `semantic_candidate`, `selected_source`, `disagreement`, `conflicting_candidates`, `source_page`).
  - Tesseract (`pytesseract`) is the default OCR engine; RapidOCR PP-OCRv5 EN runs locally only as a gated fallback on image-only Passport MRZ; PDF text extraction uses `pypdf>=5.1,<6` and rasterization uses `pypdfium2>=4.30,<5,!=4.30.1` ([`requirements.txt`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/requirements.txt)).
- **Existing Chrome Extension ([`extension/manifest.json`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/manifest.json), [`extension/popup.html`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/popup.html), [`extension/popup.js`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/popup.js)):**
  - Manifest V3 (`version: "0.1.0"`), `"permissions": []`, `"host_permissions": ["http://127.0.0.1/*"]`, popup-only (`action.default_popup: "popup.html"`), zero `content_scripts`.
  - Persists `local_doc_ai_api_token` and `local_doc_ai_port` (`DEFAULT_PORT = "8008"`) in `window.localStorage` via manual user paste; uploads selected document to `POST /extract-document`; displays editable fields, validation/manual-review badges; exports JSON locally (`_extracted.json`).
- **Existing Test, Synthetic, Store-Prep & Tooling Inventory:**
  - `24` test modules under `tests/` configured via [`pytest.ini`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/pytest.ini) (`pythonpath = . src`) covering synthetic units, API checks, layout, PDFs, Passport/Certificate/PAN/Resume, confidence calibration, and import hygiene. Zero JavaScript unit tests or Playwright test specs exist (`package.json` is absent).
  - Frozen synthetic datasets and generators exist under `data/synthetic/` (`images`, `multidoc`, `heldout`, `heldout_resumes_p15`, `certificate`, `passport`, `passport_mrz_scans`, `pdf`, `pdf_multipage`, `manifest.json`, `ground_truth.csv`) and `scripts/`.
  - `.github/` contains only agent runtime hook files under `.github/modernize/` — **no `.github/workflows/` CI/CD workflows exist**.
  - Store/ops documentation exists in [`docs/CHROME_WEB_STORE_LISTING.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/docs/CHROME_WEB_STORE_LISTING.md) (`Submission Status: C. Deferred`) and [`docs/MAINTENANCE.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/docs/MAINTENANCE.md). Note: legacy `DocumentAI.spec` (PyInstaller packaging) still exists on disk from earlier work and should be retired/ignored in the browser-first release pipeline rather than expanded.

### 1.2 Proposed Capabilities (Not Yet Implemented)
- Shared WebExtensions modular split + browser API adapter (Chrome, Edge, Firefox parity).
- Automated PKCE loopback pairing without manual token copy-paste.
- Local backend saved user profile store (`/profiles`) and popup profile management UI.
- User-triggered website form autofill (`activeTab` + `scripting` + preview/confirm modal).
- GitHub Actions CI, reproducible synthetic evaluation regression gating, browser E2E automation, and approval-gated release/CWS upload pipelines.

---

## 2. Recommended Browser-Independent Extension Architecture

Maintain **one shared vanilla ES-module codebase** under `extension/` without duplicating extension logic per browser or introducing heavy frontend frameworks/bundlers unless complexity later warrants it:

```text
extension/
├── manifest.base.json          # Shared MV3 fields (Chrome, Edge, Firefox)
├── manifest.json               # Chromium MV3 manifest (or generated target)
├── popup.html                  # Popup shell loading ES modules
├── popup.js                    # Thin UI state/event controller
├── shared/                     # Pure JS — zero chrome.*/browser.* globals (unit-testable in Node)
│   ├── api_client.js           # Loopback HTTP calls (/health, /extract-document, /pair*, /profiles*)
│   ├── field_mapper.js         # Canonical field normalization, badge labels & JSON export serializer
│   ├── autofill_matcher.js     # Pure DOM descriptor <-> canonical field ranking & ambiguity rules
│   └── pkce.js                 # Web Crypto (crypto.subtle) SHA-256 code_challenge & state helpers
├── adapters/                   # Thin browser capability abstraction
│   └── webext_adapter.js       # Unifies globalThis.browser ?? globalThis.chrome (storage, tabs, scripting)
└── autofill/                   # On-demand scripts injected ONLY via scripting.executeScript
    └── content_filler.js       # Read-only DOM scan mode + user-confirmed field fill mode
```

### Separation of Responsibilities
- **Shared Logic (`extension/shared/`):** Zero browser globals; contains API marshaling, canonical schema formatting (`person.*`, `identity.*`, `education.*`, `employment.*`, `certificate.*`), form-field matching heuristics, and PKCE crypto. Enables fast Node unit testing across every PR without launching a browser.
- **Browser Adapter (`extension/adapters/webext_adapter.js`):** Wraps `storage.local`, `tabs.query/create/update`, `scripting.executeScript`, and `runtime.getURL` behind uniform Promises so the popup and shared modules never branch on `chrome` vs `browser`.
- **Popup Interface (`popup.html` / `popup.js`):** Coordinates user actions across four focused panels: Connection/Pairing status, Document Upload & Editable Extraction Review, Saved Profiles, and Autofill Preview & Confirm.
- **Minimal Manifest Generation:** A small deterministic build script (`scripts/build_extension.py` or `.mjs`) reads `manifest.base.json` and emits clean browser packages into `dist/ext-chromium/` (Chrome + Edge) and `dist/ext-firefox/` (adding `browser_specific_settings.gecko`), eliminating duplicated source code while keeping unpacked Chrome loading clean.

---

## 3. FastAPI Architecture and Required Changes

Existing extraction engines, OCR adapters, GLiNER lazy-loading (`LazyGlinerManager`), deterministic extractors (`src/extraction/`), and deterministic validators (`src/validation/`) remain **unchanged**. Existing contracts (`/health`, `/`, `/extract`, `/extract-document`) stay backward-compatible.

### 3.1 Preserved Core Invariants
- **Local-only processing:** Loopback binding on `127.0.0.1` (default port `8008` in `AppConfig`); no remote OCR/LLM calls, no cloud storage, no wildcard CORS (`*` never permitted).
- **Config & hygiene:** Keep `.env` + `AppConfig`; never log document filenames/PII, OCR text, `local_api_token`, paired bearer tokens, or profile values; keep `/health` free of secrets and PII.
- **Error handling:** Continue structured HTTP errors (`400` empty upload, `401` invalid token, `403` invalid Host/Origin, `413` oversized upload, `415` unsupported media, `422` invalid image/PDF) and add consistent JSON error envelopes for `/pair*` and `/profiles*`.

### 3.2 Required Backend Additions ([`src/api/app.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/api/app.py) + New Focused Modules)
1. **Browser-Independent `Origin` Validation (`_build_origin_regex`):**
   - Current `_build_origin_regex()` allows `http://127\.0\.0\.1(?::\d+)?` and `chrome-extension://([a-p]{32}|ALLOWED_EXTENSION_IDS)`, which **rejects Firefox** (`moz-extension://<uuid>`).
   - Extend `_build_origin_regex()` to allow:
     - `http://127\.0\.0\.1(?::\d+)?`
     - `chrome-extension://[a-p]{32}` (Chrome & Edge)
     - `moz-extension://[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}` (case-insensitive per-install Firefox UUID)
   - Preserve `ALLOWED_EXTENSION_IDS` optional allowlisting and bind issued pairing tokens to the exact `Origin` that completed pairing (`paired_origin == request.headers["origin"]`).
2. **Loopback PKCE Pairing Module (`src/api/pairing.py`):**
   - `POST /pair/start` (Host + valid browser extension `Origin`): accepts `(code_challenge, client_label)`, registers a 60s in-memory `pairing_id` + CSRF secret, returns `{pairing_id, pair_url}` (zero secrets).
   - `GET /pair` (Loopback Host only; `Cache-Control: no-store`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'; style-src 'unsafe-inline'`): renders consent UI showing requesting browser `Origin`, requested permissions (`extract`, `profiles`), optional 6-digit console PIN input, and CSRF-protected submit form.
   - `POST /pair/approve` (Loopback Host + valid CSRF + optional console PIN): marks `pairing_id` approved (single-use, 60s TTL).
   - `POST /pair/exchange` (Host + matching `Origin == pending.origin` + `pairing_id` + `code_verifier`): checks `SHA256(code_verifier) == code_challenge`, invalidates `pairing_id`, issues a minted bearer token (`paired_token`), and persists `{token_id, sha256_hash, origin, created_at}` locally next to `.env` / user state dir.
   - **Rate limiting / abuse guard:** Cap concurrent unapproved pending pairings (e.g. max 10 active, 60s expiry) to prevent memory/flooding on localhost.
3. **Local Profile Storage Module (`src/storage/profiles.py`) + Endpoints:**
   - `GET /profiles`, `GET /profiles/{profile_id}`, `POST /profiles`, `PUT /profiles/{profile_id}`, `DELETE /profiles/{profile_id}`, and `GET /profiles/{profile_id}/export` protected by `_verify_local_request`.

---

## 4. Authentication and Pairing Design

### 4.1 Investigation of Current Manual Token Workflow
Currently, [`src/server.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/server.py) (`--ensure-token`) writes a 32-byte URL-safe secret to `.env`, and [`extension/popup.js`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/popup.js) requires the user to open `.env`/terminal logs, copy `LOCAL_API_TOKEN`, paste it into the popup input, and persist `local_doc_ai_api_token` in `window.localStorage`. This creates significant onboarding friction across browsers (especially when multiple extensions/profiles run locally) and invites users to keep secrets visible in editors or screenshots.

### 4.2 Proposed PKCE Loopback Pairing Flow
```text
Extension Popup                     Local FastAPI (127.0.0.1:8008)               Foreground Consent Tab
  |-- generate verifier/challenge -->|                                                  |
  |-- POST /pair/start (Origin, ch)->|                                                  |
  |<-- {pairing_id, pair_url} -------|                                                  |
  |-- tabs.create(pair_url) ----------------------------------------------------------->| GET /pair?id=...
  |                                  |<-- POST /pair/approve (CSRF + optional PIN) -----| [User confirms Origin]
  |                                  |--- 200 "Approved; return to extension popup" --->|
  |-- POST /pair/exchange ---------->| verify approved + Origin match + SHA256(verif)   |
  |<-- {token} ----------------------| store hash(token)+Origin; delete pairing_id      |
  | save token in storage.local      |                                                  |
```
*(Backward Compatibility: Keep legacy `.env` `LOCAL_API_TOKEN` accepted by `_verify_local_request` alongside paired extension tokens until multi-browser PKCE pairing is verified end-to-end, keeping manual token entry tucked under an "Advanced / Manual Token" section.)*

### 4.3 Threat Model, Implementation Effort & Honest Limitations
- **Threats Mitigated:**
  - *Malicious websites in browser:* Browsers forbid JS from setting/spoofing `Origin`, prevent reading loopback responses (`no wildcard CORS`), and cannot view the `pairing_id` or forge `code_verifier`. Even if a website guesses `pair_url` or navigates a user to `/pair`, `pair` displays no token and `POST /pair/exchange` cannot match the extension `Origin` + `code_verifier`.
  - *Wrong extension / cross-browser impersonation:* Each issued token is bound on the backend to the exact extension `Origin` that requested `/pair/start` and completed `/pair/exchange`.
  - *Token leakage:* No secrets appear in URL query params, `/health`, HTML responses, or application logs.
- **Explicit Security Limitations:**
  - **Local same-OS-user processes (`curl`, malware running as the same user):** HTTP `Origin` headers are enforced *only by browsers*; native processes on the same OS account can forge/omit `Origin` headers when talking to `127.0.0.1`. Requiring an optional short 6-digit startup pairing PIN printed in the backend terminal during `/pair/approve` raises the bar against blind localhost CSRF/probing, **but no local loopback protocol can isolate secrets from a compromised OS user session running on the same account.**
  - **Effort Estimate:** Small-to-medium (~250–350 lines Python for `pairing.py` + HTML template + tests; ~120 lines JS for `pkce.js` + pairing UI). Requires zero Native Messaging hosts or external binaries.

---

## 5. Autofill Design and Permission Implications

### 5.1 User-Triggered Workflow (Zero Passive Injection, Zero Auto-Submit)
1. User navigates to a web form, opens the extension popup, selects a saved profile (or verified current extraction in memory), and clicks **Scan Current Page Form**.
2. Extension checks active tab protocol (`http://` or `https://` only; blocks internal browser pages) and injects `autofill/content_filler.js` (`scan` mode) via `scripting.executeScript` granted temporarily by `activeTab`.
3. `content_filler.js` inspects **only visible, editable inputs** (`<input>`, `<select>`, `<textarea>`) and explicitly ignores `type="password"`, `type="hidden"`, `type="file"`, `disabled`, and `readonly` fields, returning sanitized DOM metadata (`elementKey`, `tagName`, `type`, `autocomplete`, `labelText`, `ariaLabel`, `name`, `id`, `placeholder`, `hasExistingValue`, option labels for `<select>`).
4. Pure JS `autofill_matcher.js` ranks matches deterministically inside the popup:
   1. W3C `autocomplete` attributes (`name`, `given-name`, `family-name`, `bday`, `sex`, `email`, `tel`, `street-address`, `organization`, `organization-title`).
   2. Explicit `<label>` / `aria-label` / `aria-labelledby`.
   3. Normalized `name` / `id` / `placeholder` tokens.
   - **Strict Semantic Guards:** Never map `certificate.date`, `identity.passport_issue_date`, or `identity.passport_expiry` to DOB/birth inputs; separate `person.fathers_name` from `person.name`; leave ambiguous matches (multiple competing date/name inputs or non-matching split components) **unchecked by default**; require explicit opt-in verification for high-sensitivity IDs (`identity.aadhaar_number`, `identity.pan_number`, `identity.passport_number`).
5. Popup renders a **Preview & Confirm** table where the user toggles checkboxes or edits proposed values before clicking **Fill Selected Fields**.
6. Applying executes `content_filler.js` (`fill` mode) for the user-checked element map only, setting values safely (native input value setter + dispatching `input` and `change` events for controlled frameworks), highlighting filled vs skipped vs already-populated inputs, and returning counts in popup. **The extension must never click submit buttons or trigger form submission.**

### 5.2 Permission Expansion, Security & Chrome Web Store Review Implications
| Permission | Current (`v0.1.0`) | Proposed (`Autofill Phase`) | Security & Review Impact |
|---|---|---|---|
| `"permissions"` | `[]` | `["storage", "activeTab", "scripting"]` | Expands beyond zero-permission popup uploader. `activeTab` grants **temporary host access solely to the active tab and solely when the user invokes the extension**, avoiding permanent `<all_urls>` or automatic `content_scripts`. `scripting` enables dynamic injection of `content_filler.js`. `storage` allows clean extension `storage.local` config persistence across contexts. |
| `"host_permissions"` | `["http://127.0.0.1/*"]` | Unchanged (`["http://127.0.0.1/*"]`) | Avoids broad website host warnings ("Read and change all your data on all websites"). |

- **Chrome Web Store Review Impact (Relative to [`docs/CHROME_WEB_STORE_LISTING.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/docs/CHROME_WEB_STORE_LISTING.md)):**
  - Requesting `activeTab` + `scripting` alongside `http://127.0.0.1/*` is vastly safer and more review-friendly than `<all_urls>` or persistent `content_scripts`, **but still increases CWS review scrutiny**: reviewers expect clear single-purpose justification for `activeTab`/`scripting` ("user-triggered form filling from locally extracted document fields"), updated Privacy Practices disclosures confirming page DOM is scanned *only on explicit click and never transmitted externally*, and an updated CWS listing + Privacy Policy URL.
  - **APPROVAL GATE:** Because this expands the extension permission profile from `[]` to `["storage", "activeTab", "scripting"]`, **explicit user approval is required before modifying `extension/manifest.json`**.

---

## 6. Local Profile Storage Recommendation

- **Reject Browser `window.localStorage` for PII:** Currently [`extension/popup.js`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/popup.js) stores `local_doc_ai_api_token` and `local_doc_ai_port` in `window.localStorage` (plain extension-origin disk storage). Sensitive identity data (`aadhaar_number`, `pan_number`, `passport_number`, `date_of_birth`, addresses) must **never** be placed in `window.localStorage` or browser sync storage (`storage.sync`). Migrate connection settings (`port`, paired `token`) to extension `storage.local`.
- **Store Approved Profiles on the Local FastAPI Backend:**
  - Location: OS user-private directory outside the Git workspace (e.g., `%LOCALAPPDATA%/DocumentAI/profiles.json` on Windows, `~/.local/share/document-ai/profiles.json` on Linux/macOS, overridable via `PROFILE_STORE_PATH`), created with restrictive owner-only permissions (`0700` dir / `0600` file on POSIX; user-profile isolation on Windows).
  - **User Consent & Data Minimization:** Never auto-save on `/extract-document`. Save only fields explicitly reviewed/approved by the user with a profile label and timestamps; **never store original PNG/JPG/PDF files, image crops, thumbnails, or full OCR dumps by default**.
  - **Lifecycle Controls:** Configurable `MAX_PROFILES` cap (default e.g. `20`), single-profile delete (`DELETE /profiles/{id}`), clear-all delete, and clean JSON export (`GET /profiles/{id}/export`). Zero cloud sync or external accounts.

---

## 7. Cross-Browser Compatibility Plan

### 7.1 Browser Matrix (Strict Evidence Boundaries)
| Browser | Origin Format | Manifest & API Deltas | Status & Testing Boundary |
|---|---|---|---|
| **Google Chrome** | `chrome-extension://<32-char-id>` | Current MV3 target; `storage.local`, `activeTab`, `scripting.executeScript` all native. | Baseline tested manually for current upload UI; full autofill/pairing parity **must be tested via Playwright Chromium once implemented**. |
| **Microsoft Edge** | `chrome-extension://<32-char-id>` | Chromium MV3 compatible; shares Chromium build artifact cleanly. Must verify loopback permission behavior and Edge Add-ons privacy policy disclosures independently. | Near-term target; **do not claim verified compatibility until tested on actual Edge build** (cannot rely solely on Chrome verification). |
| **Mozilla Firefox** | `moz-extension://<uuid-v4>` (random per profile install) | Requires `"browser_specific_settings": { "gecko": { "id": "...", "strict_min_version": "109.0" } }`; uses Promise-first `browser.*` API (normalized via `webext_adapter.js`); supports `activeTab` + `scripting.executeScript` (`>=109`). **Currently blocked by `_build_origin_regex()` in `src/api/app.py`.** | Supported via shared codebase + Firefox manifest + Origin regex update; **requires explicit Firefox E2E/manual verification before claiming support**. |
| **Apple Safari** | `safari-web-extension://<uuid>` | **Not compatible via shared raw ZIP.** Requires Xcode macOS/iOS `.app` + `.appex` wrapper, enforces distinct per-website `activeTab`/host confirmation prompts, ignores `file://` URLs, and cannot be built or tested on Windows/Linux GitHub runners. | **Explicitly separated as out-of-scope / unverified** unless dedicated macOS Xcode packaging is requested later. |

---

## 8. GitHub Actions — CI/CD Architecture

Keep automation maintainable with **three focused workflows** under `.github/workflows/`. Workflows must strictly test **only capabilities that actually exist** at each milestone (no placeholder assertions claiming autofill/browser parity before implemented).

### 8.1 Recommended Workflow Overview
| Workflow | Triggers | Purpose | Core Failure Conditions |
|---|---|---|---|
| **`.github/workflows/ci.yml`** | `pull_request`, `push` to `main` | Backend tests, static checks, manifest & JS validation, privacy/PII/secret gates, Playwright Chromium extension E2E (loopback backend + extension). | Any test failure, lint error, missing/invalid manifest, secret/PII hit, blocked artifact tracked, or Playwright extension failure. |
| **`.github/workflows/evaluation.yml`** | `pull_request` (touching `src/ocr/**`, `src/extraction/**`, `src/preprocessing/**`, `src/semantic/**`, `src/validation/**`, `src/document_ai.py`, `data/synthetic/**`), `workflow_dispatch` | Deterministic reproducible evaluation on **synthetic & sanitized fixtures only** comparing accuracy, coverage, validation pass rates, and runtime against frozen baseline thresholds. | Synthetic checksum mismatch, accuracy/coverage drop below defined regression threshold, or validator pass-rate regression. |
| **`.github/workflows/release.yml`** | `push` tag `v*.*.*`, `workflow_dispatch` (explicit approval required for Store upload/publish) | Version consistency check, extension ZIP + backend source archive build, `SHA256SUMS.txt`, GitHub Release creation, and gated Chrome Web Store API v2 upload/publish. | Tag/manifest/pyproject version mismatch, dirty check failure, failed artifact smoke checks, rejected environment approval, or CWS upload API error. |

### 8.2 Detailed Workflow Specifications

#### A. `.github/workflows/ci.yml`
1. **Backend Job (`ubuntu-latest`, Python `3.12` matrix `["3.12"]`, expandable to `["3.11", "3.12"]` if needed):**
   - Install `tesseract-ocr` and `tesseract-ocr-eng` via `apt-get`, install [`requirements.txt`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/requirements.txt) (keeping heavy PyTorch/GLiNER optional or mocked in unit CI, with an optional cached job or lightweight smoke check where practical).
   - Run Python formatting/lint (`ruff check`, `ruff format --check` or project-pinned linter).
   - Run full `pytest -v`.
2. **Privacy, Secret & Dependency Gate Job (`ubuntu-latest`):**
   - Run dependency vulnerability checks (`pip-audit`) and secret scanning (`gitleaks` / pattern checks).
   - Fail immediately if any tracked file or test output contains `aadhar/`, `Aadhar autofulfill.csv`, `output/`, `.env`, unapproved real images/PDFs outside `data/synthetic/` & `extension/icons/`, or real-document PII patterns (`real_12digit_hits` check equivalent).
3. **Extension Static & Unit Validation Job (`ubuntu-latest`, Node `20`):**
   - Validate JSON syntax & MV3 schema fields of `extension/manifest.json` (`manifest_version == 3`, restricted `permissions` & `host_permissions`).
   - Run `eslint` / syntax validation (`node --check`) on `extension/**/*.js`.
   - Once Phase B introduces `extension/shared/*.js` and `package.json`, run JS unit tests (`node --test`) for `field_mapper.js`, `autofill_matcher.js`, and `pkce.js`.
4. **Browser Extension E2E Job (`ubuntu-latest`):**
   - **GitHub-Hosted Runner Capabilities vs. Separate Validation:**
     - **Runs reliably on `ubuntu-latest`:** Playwright **Chromium** (`channel: 'chromium'`, headless persistent context with `--load-extension`) wired to a locally launched loopback FastAPI backend (`127.0.0.1:8008`) uploading frozen synthetic documents (`data/synthetic/`), validating response rendering, field editing, JSON export, and (once Phase D/E are implemented) profile CRUD + synthetic local test-form autofill without auto-submit. *Note:* If the extension has no background service worker (`popup`-only today), derive `extensionId` by listing loaded extensions or inspecting `chrome://extensions` / lightweight test-only helper or manifest key pinning in CI fixtures rather than polling a non-existent service worker.
     - **Requires separate/manual validation (NOT falsely claimed in `ci.yml`):** Microsoft Edge sideloaded E2E checks, Mozilla Firefox `moz-extension://` UUID installation + dynamic `activeTab` verification (Playwright does not natively load unsigned XPIs via Chromium CLI flags; requires `web-ext` / `playwright-webextext` or dedicated Firefox CI harness if added later), and any OS-specific Windows `start.bat` / macOS Safari behavior.

#### B. `.github/workflows/evaluation.yml`
- **Inputs:** Strictly frozen synthetic fixtures (`data/synthetic/**`) verified via `data/synthetic/*/manifest.json` SHA-256 checksums before scoring. Never downloads, generates from external data, trains models, or reads local private `aadhar/` / `Aadhar autofulfill.csv` (`--include-local-sample` must remain **disabled**).
- **Metrics Recorded (`reports/ci_eval_summary.json` uploaded only as sanitized aggregate numbers — no extracted values/raw OCR text uploaded in public artifacts):**
  - Per-document-type field exact-match accuracy (`aadhaar`, `pan`, `resume`, `certificate`, `passport`).
  - Field coverage (`extracted / expected`).
  - Deterministic validator pass rates (`Verhoeff` valid/invalid rejection precision, `PAN` format, `TD3 MRZ` 4/4 check digits).
  - Median / P95 local inference latency per document on runner CPU (informational trend, soft warning rather than noisy hard fail unless extreme).
- **Regression Thresholds (Fail Conditions):** Fail job if synthetic manifest checksum check fails, deterministic validator precision drops (`< 100%` on existing frozen invalid-checksum traps), or per-doctype exact-match / coverage falls below accepted baseline tolerance (e.g. `> 2` percentage points or `>= 1` regressed frozen case below locked JSON baseline).
- **Explicit Disclaimer:** Enforce a required banner in evaluation output stating that **passing synthetic benchmarks guards against code regressions only and does NOT establish real-world accuracy** on unmeasured document distributions (PAN, Resume, Certificate, Passport).

#### C. `.github/workflows/release.yml`
1. **Trigger & Version Parity Check:** Triggered on signed/annotated SemVer tag push `v*.*.*` (builds release draft + validated artifacts) OR `workflow_dispatch` (publishing step). Verifies tag `X.Y.Z` matches [`pyproject.toml`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/pyproject.toml) `project.version` and [`extension/manifest.json`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/manifest.json) `version` (when released together, or explicit extension tag parity).
2. **Build & Package Job (`ubuntu-latest`, `permissions: contents: write` only in release job):**
   - Package **extension ZIP** (`dist/document-ai-extension-chromium-vX.Y.Z.zip`, strictly excluding dev tests/Node modules/secrets; optionally Firefox ZIP once Firefox support passes verification).
   - Package **backend Python source release archive** (`python -m build --sdist` or clean filtered `tar.gz`/`zip` excluding `data/private`, `.env`, `.git`, legacy `DocumentAI.spec`, and `dist/`). **Explicitly exclude PyInstaller / `.exe` packaging.**
   - Generate `SHA256SUMS.txt` covering all archives and run smoke checks (ZIP manifest validation + `sdist` install/import test in fresh venv).
   - Attach validated archives + auto-generated release notes to a **GitHub Release** (`draft: true` until checks pass).
3. **Gated Chrome Web Store Upload & Publish Job:**
   - Bound to a protected GitHub Environment (`environment: chrome-web-store-publish`) configured with **Required Reviewers** so **no extension version can upload/publish automatically without explicit human approval**.
   - **Preconditions (Manual Setup Required Once):** Initial extension item creation in Chrome Web Store Developer Dashboard, privacy disclosures, screenshots/tiles, Google Cloud project + Chrome Web Store API v2 enablement, 2-Step Verification, and OAuth/Service Account provisioning remain manual (CWS API cannot create a new item).
   - **Required GitHub Actions Secrets:** `CHROME_EXTENSION_ID`, `CHROME_CLIENT_ID`, `CHROME_CLIENT_SECRET`, `CHROME_REFRESH_TOKEN` (or Service Account credentials).
   - **Execution:** Exchanges refresh token for short-lived bearer token (`oauth2.googleapis.com/token`), uploads ZIP via CWS API v2 (`PUT https://www.googleapis.com/upload/chromewebstore/v2/items/${CHROME_EXTENSION_ID}`), optionally triggers publish (`POST .../publish`) *only* when approved input `publish_to_store=true` is explicitly selected, and verifies upload/submission status cleanly without printing access tokens or full credentials (`::add-mask::`).

---

## 9. Privacy and Git-History Findings

Verified directly against the current local repository (`HEAD = 1950596f8d4bb0fdc63772f65f2aa6157e8d17da`, `main` & `origin/main`):

1. **Working Tree & Index Status (Verified Clean of Real Documents):**
   - `aadhar/` does **not** exist on disk (`False`), `git ls-files aadhar` returns empty, and the `140` real Aadhaar `.jpg` files are staged for deletion (`D`) in the index. **`src/aadhar_extractor/` remains preserved.**
   - `Aadhar autofulfill.csv` and `output/` do **not** exist on disk (`False`) and `git ls-files` returns empty (`D` staged in index).
   - [`.gitignore`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/.gitignore) ignores `aadhar/`, `Aadhar autofulfill.csv`, `data/private/`, `data/raw/`, raw image/PDF patterns (with explicit `!data/synthetic/**` and `!extension/icons/**` exceptions), `output/`, `reports/*.csv`, `.env`, `.env.*` (`!.env.example`), `*.egg-info/`, `.venv/`, `build/`, `dist/`, `*.exe`, and model weights.
   - Synthetic fixtures, tests, docs, and [`reports/final_repository_cleanup.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/reports/final_repository_cleanup.md) show **`real_12digit_hits = []`**; [`src/ocr/preprocessing_benchmark.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/ocr/preprocessing_benchmark.py#L30-L39) and [`scripts/benchmark_ocr_ab.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/scripts/benchmark_ocr_ab.py#L324-L326) contain only anonymized tuple aliases (`"real_01"`..`"real_08"`) and conditional local path lookups, with zero PII stored.
2. **Git History Exposure — CRITICAL PUBLIC-RELEASE BLOCKER:**
   - Cleaning the working tree / staging `git rm` **does not purge Git object history**. Because merge commit `1950596` (`main` and `origin/main`) descends from remote commits `1e47449`, `3d95b41`, and `c1be290`, **`140` real Aadhaar JPGs (`aadhar/`), `Aadhar autofulfill.csv`, and `7` `output/*.csv` PII files remain completely reachable in Git history on both local `main` and `origin/main`**.
   - By contrast, local branch `backup/local-main-before-sync` (`a6cc980` -> `c75d386` -> `c8e050e` -> `3f115ae`) contains `0` real Aadhaar images, `0` CSV PII files, and `0` `output/` files (`a6cc980` retains minor `(Prompts 1-30)` wording noted earlier).
   - **Blocker:** The repository **must NOT be made public, published, or connected to public GitHub Actions workflows** until an explicit history-rewrite cleanup (e.g., resetting onto clean orphan history + committing staged cleanup, or `git filter-repo`) and coordinated `origin/main` force-push are approved and completed.
3. **GitHub Actions Artifact & Log Exposure Risks:**
   - **Shallow/full `actions/checkout` before history cleanup:** If GitHub Actions runs on a repo whose history still contains `1950596`/`1e47449`, runners fetch or expose legacy objects (plus PR forks inherit full history).
   - **CI debug logging & failure artifacts:** Enabling verbose HTTP/OCR debug traces or uploading failing Playwright screenshots/backend logs can leak `X-Local-Token`, paired tokens, or synthetic/user inputs if a developer tests locally or misconfigures `--include-local-sample`. CI must upload **only aggregate numeric metrics** in `evaluation.yml`, enforce secret masking, and run `actions/checkout` with explicit privacy scans on every PR.

---

## 10. Bounded Implementation Sequence

1. **Step 1 — Privacy & History Cleanup Gate *(Mandatory Prerequisite)*:** Obtain user approval to commit the staged cleanup (`174` entries) cleanly, rewrite `main` without legacy PII ancestors (`1e47449`/`3d95b41`/`c1be290`), and purge `origin/main`. Deprecate/archive legacy PyInstaller references (`DocumentAI.spec`) in docs if moving strictly to browser-first.
2. **Step 2 — Extension Modular Split + Baseline `ci.yml` / `evaluation.yml`:** Refactor `extension/` into `shared/`, `adapters/webext_adapter.js`, and `popup.js` (ES modules), migrate token/port out of `window.localStorage` to `storage.local`, add manifest validator + JS `node --test` + `ci.yml` (backend `pytest`, Python/JS lint, privacy/secret scans, Chromium Playwright upload/edit/export E2E) and `evaluation.yml` (synthetic-only baseline lock).
3. **Step 3 — Multi-Browser `Origin` + PKCE Loopback Pairing:** Update `_build_origin_regex()` in [`src/api/app.py`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/src/api/app.py) for `moz-extension://<uuid>`, add `src/api/pairing.py` (`POST /pair/start`, `GET /pair`, `POST /pair/approve`, `POST /pair/exchange`), update popup pairing UX while retaining legacy `.env` manual token fallback until verified.
4. **Step 4 — Local Profile Storage (`/profiles`):** Implement backend `ProfileStore` (OS private app-data dir, owner-only permissions, `MAX_PROFILES`, zero raw docs, delete/export APIs) and popup profile UI + explicit save consent flow.
5. **Step 5 — Approved Permission Expansion & User-Triggered Autofill:** Obtain **explicit approval** to update `extension/manifest.json` `permissions` from `[]` to `["storage", "activeTab", "scripting"]`, implement `autofill_matcher.js` + `content_filler.js` + Preview & Confirm popup UI (no auto-submit), update [`docs/CHROME_WEB_STORE_LISTING.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/docs/CHROME_WEB_STORE_LISTING.md) & Privacy Policy, and add Playwright synthetic DOM autofill tests.
6. **Step 6 — Cross-Browser Verification & Release Workflow:** Verify unpacked packages on Chrome, Edge, and Firefox (updating compatibility matrix strictly based on observed runs), finalize `release.yml` (ZIP + Python `sdist` + checksums + environment-gated CWS API v2 upload/publish).

---

## 11. Risks, Dependencies, and Unresolved Decisions

1. **Public-Release Blocker (`Critical`):** Real Aadhaar images and PII CSVs remain reachable in `main` and `origin/main` Git commit history until an explicit history rewrite and force-push are approved.
2. **Permission Expansion Approval Gate (`Required Before Step 5`):** Moving from `permissions: []` to `["storage", "activeTab", "scripting"]` alters user consent warnings and Chrome Web Store review scope and must not proceed without explicit user sign-off.
3. **Chrome Web Store Loopback Companion Policy (`Medium-High`):** As noted in [`docs/CHROME_WEB_STORE_LISTING.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/docs/CHROME_WEB_STORE_LISTING.md), automated/manual CWS reviewers scrutinize `http://127.0.0.1/*` companion architectures compared to `nativeMessaging`; approval requires transparent listing copy, screenshots, and Privacy Policy disclosures and cannot be guaranteed pre-submission.
4. **Same-Machine Pairing Threat Trade-Off (`Unresolved Decision`):** HTTP `Origin` protects against web origins, not same-OS-user processes. Decide whether `/pair/approve` should mandate a 6-digit console startup PIN by default or make it optional.
5. **Profile Encryption at Rest (`Unresolved Decision`):** OS owner-restricted plaintext JSON under `%LOCALAPPDATA%` / `~/.local/share` isolates web origins and other OS accounts; decide whether passphrase encryption (Argon2id/PBKDF2 + AES-GCM) is required in Step 4 or deferred to a hardening follow-up.
6. **Extension CI Runner Limits vs. Target Browsers (`Medium`):** GitHub `ubuntu-latest` Playwright cleanly tests Chromium MV3, **not** Firefox/Edge store binaries cleanly out-of-the-box; a documented manual/dedicated browser verification checklist remains required before claiming Edge or Firefox compatibility.
7. **Real-World Accuracy Boundary (`High`):** Synthetic evaluation suites protect against code regressions only; non-Aadhaar extraction accuracy (PAN, Resume, Certificate, Passport) and live multi-framework webpage form-filling accuracy remain unmeasured on real documents/sites.
8. **Legacy Desktop Artifact Alignment (`Low`):** [`pyproject.toml`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/pyproject.toml) (`version = "0.2.0"`, package name `aadhar-extractor`) vs [`extension/manifest.json`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/extension/manifest.json) (`version = "0.1.0"`), plus legacy `DocumentAI.spec` / [`docs/MAINTENANCE.md`](file:///c:/Users/ARUNDHATI/Python-Aadhar-Extractor/docs/MAINTENANCE.md) `DocumentAI.exe` references, require version alignment and cleanup before activating `release.yml`.
