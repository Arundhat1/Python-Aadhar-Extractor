# Prompt 24 — OCR Engine Evaluation and Promotion Decision Report

**Status:** Evaluation & decision only. Production OCR behavior (`src/pipeline.py`, `src/document_ai.py`, `src/ocr/tesseract_engine.py`, `src/extraction/passport.py`), frozen datasets, and existing historical reports remain **unchanged**.  
**Privacy:** Zero extracted names, DOBs, Aadhaar numbers, passport numbers, MRZ strings, or original real filenames appear in this report or in `evaluation_results.json`.

---

## 1. Dataset Inventory & Provenance

| Target | Dataset | Sample Count | Provenance Classification |
|---|---|---:|---|
| Aadhaar (Real) | Anonymized cards `real_01`–`real_08` (`aadhar/` + `Aadhar autofulfill.csv` read in memory only) | 8 | **Reused in-sample evaluation set** (previously evaluated in Prompt 18; **not** independent held-out validation) |
| Aadhaar (Synthetic) | `data/synthetic/images/` (`16` extractable + `6` blur/masked/invalid-checksum guardrails) | 22 | Frozen synthetic development/regression fixtures |
| Passport (Image OCR) | `data/synthetic/passport/files/passport_valid_mrz_image.pdf` (rasterized at 200 DPI, Courier `<` MRZ + Arial VIZ) | 1 | Frozen synthetic image-only OCR fixture |
| Passport (Text Baselines) | `passport_valid_mrz_text.pdf`, `passport_no_mrz_text.pdf`, `passport_expired_text.pdf`, `passport_invalid_mrz_check_text.pdf`, `passport_issue_place_address_text.pdf` | 5 | Text-layer parser & guardrail baselines (**not** an OCR comparison) |

---

## 2. Engine Versions, Checkpoints & Resource Footprint

- **Tesseract:** `5.5.0.20241111` (`pytesseract==0.3.13`), CPU subprocess execution. Cold model load: `0.0000s`.
- **RapidOCR:** `rapidocr==3.10.1` (`Apache-2.0`), `onnxruntime==1.32.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']` — **CPU-only**, no CUDA GPU provider installed; Peak VRAM: `0.0 MiB`).
- **PP-OCRv5 Checkpoints Evaluated:**
  - Detection (`4.60 MiB`): `ch_PP-OCRv5_det_mobile.onnx`
  - Orientation Classifier (`0.97 MiB`): `ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx`
  - English Recognition (`7.51 MiB`): `en_PP-OCRv5_rec_mobile.onnx` (`13.08 MiB` active ONNX weights)
  - Devanagari Recognition (`7.57 MiB`): `devanagari_PP-OCRv5_rec_mobile.onnx` (`13.14 MiB` active ONNX weights)
- **Additional Package Storage on Disk:** `rapidocr` directory `52.24 MiB` + `onnxruntime` directory `52.16 MiB` (`104.40 MiB` combined in `.venv\Lib\site-packages`).

---

## 3. Aadhaar Comparison Results

All strategies share `src.preprocessing.image_processing.preprocess_for_full_ocr` and `src.ocr.experimental_runner.run_with_ocr_engine`. Strategy C fallback triggers are deterministic (`empty_ocr`, `aadhaar_invalid_or_missing`, `incomplete_demographics`) — never OCR confidence alone — and preserve conflicting candidates for manual review rather than silently overwriting Tesseract outputs.

### 3A. Reused In-Sample Real Cards (`n=8`, Not Held-Out Validation)

| Strategy | 4/4 Exact | Name (P / R) | DOB (P / R) | Gender (P / R) | Aadhaar (P / R) | Verhoeff Valid Acc. | Wrong Acc. Aadhaar | Manual Review |
|---|---:|---|---|---|---|---:|---:|---:|
| **A: Tesseract** | `2/8` | `3/8` (`0.500` / `0.375`) | `4/8` (`0.800` / `0.500`) | `7/8` (`1.000` / `0.875`) | `4/8` (`0.800` / `0.500`) | `5` | `1` (`real_05`) | `8/8` |
| **B1: RapidOCR EN** | `1/8` | `1/8` (`0.143` / `0.125`) | `3/8` (`0.750` / `0.375`) | `8/8` (`1.000` / `1.000`) | `6/8` (`0.857` / `0.750`) | `7` | `1` (`real_05`) | `6/8` |
| **B2: RapidOCR Devanagari** | `2/8` | `3/8` (`0.375` / `0.375`) | `6/8` (`0.857` / `0.750`) | `8/8` (`1.000` / `1.000`) | `6/8` (`0.857` / `0.750`) | `7` | `1` (`real_05`) | `3/8` |
| **C1: Tesseract + RapidOCR EN Fallback** | `3/8` | `3/8` (`0.429` / `0.375`) | `6/8` (`0.857` / `0.750`) | `8/8` (`1.000` / `1.000`) | `6/8` (`0.857` / `0.750`) | `7` | `1` (`real_05`) | `8/8` |
| **C2: Tesseract + RapidOCR Dev Fallback** | `3/8` | `4/8` (`0.500` / `0.500`) | `6/8` (`0.857` / `0.750`) | `8/8` (`1.000` / `1.000`) | `6/8` (`0.857` / `0.750`) | `7` | `1` (`real_05`) | `8/8` |

### 3B. Synthetic Aadhaar Suite (`n=22`: `16` Extractable + `6` Guardrail/Failure)

| Strategy | Extractable 4/4 | Name | DOB | Gender | Aadhaar | Guardrail Aadhaar Rejections | Review Rate (`n=22`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Tesseract** | `16/16` (`100%`) | `16/16` | `16/16` | `16/16` | `16/16` | `6/6` (`100%`) | `7/22` (`31.8%`) |
| **B1: RapidOCR EN** | `16/16` (`100%`) | `16/16` | `16/16` | `16/16` | `16/16` | `6/6` (`100%`) | `6/22` (`27.3%`) |
| **B2: RapidOCR Devanagari** | `15/16` (`93.8%`) | `15/16` (`synth_006` error) | `16/16` | `16/16` | `16/16` | `6/6` (`100%`) | `6/22` (`27.3%`) |
| **C1: Tesseract + RapidOCR EN Fallback** | `16/16` (`100%`) | `16/16` | `16/16` | `16/16` | `16/16` | `6/6` (`100%`) | `7/22` (`31.8%`) |
| **C2: Tesseract + RapidOCR Dev Fallback** | `16/16` (`100%`) | `16/16` | `16/16` | `16/16` | `16/16` | `6/6` (`100%`) | `7/22` (`31.8%`) |

*(Note: On synthetic guardrail cards `synth_016`–`synth_020`, demographic text fields remain visible alongside intentionally corrupted Aadhaar numbers; `guardrail_safe_aadhaar = 6/6` confirms zero false-positive Aadhaar acceptances under any strategy.)*

---

## 4. Passport MRZ Evaluation

### 4A. Image-Only OCR Passport (`passport_valid_mrz_image.pdf`)

| Strategy | Prep | Lines Detected | Line Lengths | `<` Fillers | Parser Struct Valid | Check Digits (PP/DOB/EXP/Comp) | Exact Non-Null | Latency | Peak RSS | Outcome Class |
|---|---|---:|---|---|---|---|---:|---:|---:|---|
| **A: Tesseract** | `gray_ocr` | `2` | `46 / 44` | False | **False** (`mrz_invalid_line_length`) | `None` | `3/9` (VIZ only) | `0.4650s` | `173.07 MiB` | OCR substitution causing structural failure |
| **B1: RapidOCR EN** | `gray_ocr` | `2` | **`44 / 44`** | **True** | **True** | **Pass / Pass / Pass / Pass** | **`9/9`** | `2.8257s` | `579.18 MiB` | Full MRZ + VIZ success |
| **B1: RapidOCR EN** | `raw_bgr` | `2` | **`44 / 44`** | **True** | **True** | **Pass / Pass / Pass / Pass** | **`9/9`** | `2.6231s` | `579.18 MiB` | Full MRZ + VIZ success |
| **B2: RapidOCR Dev** | `gray_ocr` | `2` | `41 / 44` | False | **False** (`mrz_invalid_line_length`) | `None` | `1/9` | `2.8710s` | `579.55 MiB` | OCR substitution causing structural failure |
| **B2: RapidOCR Dev** | `raw_bgr` | `2` | `44 / 44` | True | True | Pass / Pass / Pass / Pass | `6/9` (`mrz_visual_conflict` on name) | `2.5033s` | `579.55 MiB` | Weak VIZ Latin label recognition |
| **C: Tesseract + RapidOCR EN Fallback** | `gray_ocr` | `2` | Tess `46/44` -> FB **`44/44`** | FB **True** | FB **True** | FB **All Pass** | **`9/9`** | `4.2314s` (`0.4405s` Tess + `0.9872s` load + `2.8037s` FB) | `467.72 MiB` | Triggered fallback recovered valid MRZ |

### 4B. Text-Layer Parser & Guardrail Baselines (Not OCR Comparisons)
- `passport_valid_mrz_text.pdf`: `44/44`, all 4 check digits pass, `9/9` exact.
- `passport_no_mrz_text.pdf`: MRZ absent, `8/8` VIZ fields, `needs_manual_review=True` (`passport_mrz_not_detected`).
- `passport_expired_text.pdf`: `44/44`, all check digits pass, `8/8` exact with `passport_expiry` flagged `expired`.
- `passport_invalid_mrz_check_text.pdf`: corrupted passport check digit caught (`mrz_passport_check_digit_failed`), corrupted `identity.passport_number` rejected (`5/5` safe).
- `passport_issue_place_address_text.pdf`: `44/44`, `9/9` exact, unlabelled print date ignored.

---

## 5. Latency, Memory & Fallback Breakdown

| Workload & Strategy | Cold Load (s) | Warm Avg Latency (s) | Median / P95 (s) | CPU Time (s) | Peak Process RSS (MiB) | Peak VRAM (MiB) |
|---|---:|---:|---|---:|---:|---:|
| **Aadhaar — A (`tesseract`)** | `0.0000` | `0.9106` (real) / `0.5467` (synth) | `0.9121 / 1.1762` (real) | `4.44` (30 docs) | `82.58` | `0.0` (CPU) |
| **Aadhaar — B1 (`rapidocr_en`)** | `1.0380` | `2.9876` (real) / `2.9925` (synth) | `2.6994 / 4.4886` (real) | `551.64` (30 docs) | `630.71` | `0.0` (CPU) |
| **Aadhaar — B2 (`rapidocr_devanagari`)** | `1.0021` | `3.1365` (real) / `2.9988` (synth) | `2.9029 / 4.4919` (real) | `559.33` (30 docs) | `638.14` | `0.0` (CPU) |
| **Aadhaar — C1 (`fallback_en`)** | `0.8666` (on first trig) | `2.9369` (real) / `1.6810` (synth) | `3.1658 / 6.1141` (real) | `261.80` (30 docs) | `630.02` | `0.0` (CPU) |
| **Aadhaar — C2 (`fallback_devanagari`)** | `0.9686` (on first trig) | `3.0921` (real) / `1.6502` (synth) | `3.1097 / 6.1644` (real) | `263.98` (30 docs) | `629.39` | `0.0` (CPU) |
| **Passport — C (`fallback_en`)** | `0.9872` (FB load) | `4.2314` total (`0.4405s` Tess + `2.8037s` FB) | — | — | `467.72` | `0.0` (CPU) |

- **Aadhaar Fallback Trigger Rates (`C1` / `C2`):** Triggered on **5/8 (`62.5%`)** real cards (`3` `aadhaar_invalid_or_missing`, `4` `incomplete_demographics`) and **6/22 (`27.3%`)** synthetic fixtures (`6` guardrail failure/checksum fixtures -> `0` false recoveries, saving latency on all `16/16` clean cards). On real cards, fallback recovered `6` fields (`C1`) / `7` fields (`C2`), triggered `4` cross-engine conflicts routed to manual review, and required `~629–630 MiB` peak RSS once triggered.

---

## 6. Failure Analysis Summary
1. **Aadhaar (`real_01`–`real_08`):** `RapidOCR EN` improved Aadhaar recall (`4/8 -> 6/8`) and Gender (`7/8 -> 8/8`), but **severely degraded Name extraction (`3/8 -> 1/8`, precision `0.143`, `6` wrong accepted names)** due to Devanagari/English line splitting and script confusion on bilingual headers. `RapidOCR Devanagari` improved DOB (`4/8 -> 6/8`) and Aadhaar (`4/8 -> 6/8`), yet still produced `5` wrong Names (`precision 0.375`), misread `synth_006`, and on `real_05` **all engines** accepted the same wrong Verhoeff-valid digit sequence (`X`) — proving checksum validity does not equal ground-truth accuracy. Peak RSS jumps `~7.7x` (`82.58 -> ~631 MiB`) and total CPU compute jumps `~59x–126x`.
2. **Passport MRZ (`passport_valid_mrz_image.pdf`):** Tesseract `eng.traineddata` failed exclusively due to **OCR character substitution on `<` fillers** (`<<<` -> `cceeeeeeeeeece`, making Line 1 length `46 != 44`), which the strict MRZ parser properly flagged (`mrz_invalid_line_length`). `RapidOCR PP-OCRv5 EN` preserved `44/44` characters and every `<` cleanly, passing all 4 ICAO check digits (`9/9`). `RapidOCR Devanagari` broke Latin VIZ/MRZ (`1/9` prep, `6/9` raw) and should **never** be used for Passport MRZ.

---

## 7. Recommendations

### Aadhaar Recommendation: **Make no production change because evidence is insufficient** *(retain Tesseract default)*
- **Why not promote RapidOCR default:** Lower exact-match rate on reused real cards (`1/8` EN) and synthetic regression (`15/16` Devanagari), worse Name precision (`0.143` EN / `0.375` Dev vs `0.500` Tesseract), `~7.7x` RAM (`~631–638 MiB` on an `8 GB` host), and `~125x` CPU overhead.
- **Why not deploy Aadhaar fallback yet:** Although Strategy C raised in-sample 4/4 from `2/8` to `3/8` (and DOB/Aadhaar `4/8 -> 6/8`), `n=8` previously reused cards is insufficient without an independent held-out evaluation set, Name precision stays `<= 0.500`, wrong Verhoeff-valid acceptance on `real_05` remains unresolved, and `62.5%` real-card trigger rate still locks `~630 MiB` RAM in the FastAPI worker alongside GLiNER.

### Passport MRZ Recommendation: **Use Tesseract with RapidOCR fallback** *(explicitly `RapidOCR PP-OCRv5 EN` ONLY, queued for a future implementation prompt)*
- **Rationale:** Tesseract fails cleanly on Passport image `<` fillers (`mrz_invalid_line_length`), whereas `RapidOCR PP-OCRv5 EN` cleanly preserves `44/44` TD3 lines and passes all 4 ICAO check digits (`9/9` exact). Running RapidOCR EN **only as a lazy fallback when Tesseract fails MRZ structural or check-digit validation** avoids penalizing text-layer passport PDFs (`0.008s`) and non-passport workflows (`Aadhaar`, `PAN`, `Certificate`), while isolating the `~468 MiB` ONNXRuntime footprint strictly to OCR passports needing MRZ recovery.
- **Pre-promotion caveat:** Evidence currently rests on `n=1` frozen synthetic image-only passport PDF; a future implementation prompt should add diverse synthetic image passport scans (skewed, low-DPI, noisy, sans/serif MRZ fonts) to confirm fallback recovery without silently overwriting conflicting VIZ fields.
