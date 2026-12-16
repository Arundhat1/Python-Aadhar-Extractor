# Prompt 28 — Per-Engine Confidence Evaluation & Calibration Report

**Status:** Evaluation complete with minimal evidence-backed confidence-scale metadata fixes (`src/document_ai.py`, `tests/test_confidence_calibration.py`). Numeric confidence thresholds, extraction heuristics, precedence invariants, Docker files, and historical reports remain **unchanged**.  
**Privacy:** Zero real Aadhaar numbers, names, dates of birth, passport numbers, or raw `aadhar/` filenames appear in this report.

---

## 1. Existing Confidence Implementation & Threshold Inventory

The pipeline maintains four distinct confidence/verification signal categories (`src/document_ai.py`, `src/semantic/schema.py`, `src/config.py`):

| Engine / Layer | Native Score Scale | Where Produced | Existing Thresholds / Gates | Propagation to Field Metadata (`DocumentFieldView`) |
|---|---|---|---|---|
| **Tesseract OCR** | Word `0.0–100.0` (blocks `-1.0` skipped); line `mean_conf` = unweighted word mean | `src/ocr/tesseract_engine.py`, `src/extraction/*.py`, `src/config.py` | **`40.0`** (`MIN_FIELD_CONFIDENCE`): abstain demographic/PAN/Aadhaar fields (`dob`, `gender`, `name`, PAN); **`45.0`** (`MIN_AADHAAR_CONFIDENCE`): abstain Aadhaar/PAN numbers; **`70.0`** (`src/pipeline.py:148`, `src/document_ai.py:423,798`): mark extracted OCR fields `uncertain` & require manual review | Propagated as `confidence_scale="ocr_pct"`, `confidence` rounded to 1 decimal; PDF text layers set `confidence=None`, `confidence_scale="pdf_text"` (`low_conf=False`) |
| **RapidOCR PP-OCRv5 EN** *(Passport MRZ fallback only)* | Raw `0.0–1.0` per recognized text polygon, normalized to `0.0–100.0` | `src/ocr/experimental_rapidocr.py` | `Global.text_score=0.25`, `Det.box_thresh=0.45`; **no numeric acceptance cutoff** in `_process_passport` (MRZ accepted solely by strict ICAO TD3 parsing + 4 check digits) | **Before fix:** labeled `"ocr_pct"` and subjected to Tesseract's `< 70.0` review check. **After fix:** RapidOCR-sourced fields emit `confidence_scale="rapidocr_pct"` with `"uncalibrated score"` note and do not inherit Tesseract's `< 70.0` cutoff |
| **GLiNER (`urchade/gliner_multi-v2.1`)** | Span confidence `0.0–1.0` | `src/semantic/experimental_gliner.py`, `src/semantic/experimental_combined.py` | **`0.25`** (`scan_threshold`), **`0.45`** (`accept_threshold`), **`0.70`** (`high_confidence_threshold`: `[0.45, 0.70)` accepted with `manual_review_required=True` when uncorroborated; agreed candidates auto-accepted) | Emits `confidence_scale="model_score"`. **Before fix:** Resume deterministic/GLiNER disagreements surfaced GLiNER's rejected score as `model_score`. **After fix:** deterministic winners emit `"ocr_pct"` or `"pdf_text"` while noting GLiNER's score in `confidence_note` |
| **Deterministic Validation** | Binary / discrete verification (`verhoeff_valid`, TD3 4x check digits, PAN regex, date plausibility) | `src/validation/verhoeff.py`, `src/extraction/passport.py`, `src/extraction/pan.py`, `src/extraction/dob.py` | Hard rejection (`rejected_checksum`, `rejected_format`) overrides any high OCR confidence; deterministic candidates outrank conflicting semantic candidates | `verhoeff_valid`, `validation_status` (`verhoeff_valid`, `mrz_verified`, `pan_format_valid`, `expired`, `rejected_mrz_checksum`, etc.) stored separately from confidence |

### Token-to-Field Confidence Aggregation Limitation
Deterministic field extractors propagate `line.mean_conf` (mean of all non-negative Tesseract tokens on the matched line) — or in `src/extraction/passport.py`, whole-document `mean_conf` / `max(mean_conf, viz_cand[1])` for `td3_mrz_verified` fields. Because noisy background tokens on the same line or page lower/raise `mean_conf` independently of the extracted entity substring, field OCR confidence is a **line/page heuristic proxy**, not an exact substring recognition probability.

---

## 2. Measured Confidence Distributions & Correctness Analysis (PII-Free)

### 2A. Tesseract (`ocr_pct`, scale `0–100`)

Measured across all `2,412` recognized OCR tokens (`min=0.0`, `max=97.0`, `mean=85.93`, `median=95.0`) and `586` OCR lines (`min=0.0`, `max=96.5`, `mean=84.43`, `median=93.78`):

| Dataset Partition (Provenance) | Slots / GT Present | Predicted (Correct / Incorrect) | Rejected / Abstained | FAR (All Predicted / Auto-Accepted) | FRR (vs GT Present) | Field / Doc Review Rate | Conf Predicted (min / mean / med / max) | Conf Correct (mean / med) | Conf Incorrect (mean / med) | Conf Rejected/Abstained (mean / med) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| **Anonymized Real Aadhaar (`n=8`, reused in-sample)** | `32 / 32` | `23` (`18 / 5`) | `3` | `21.74%` / `15.38%` (`2/13`) | `28.12%` | `59.38%` / `8/8` (`100%`) | `42.4 / 71.33 / 73.5 / 96.0` | `73.78 / 75.42` | `62.53 / 64.00` (`max 77.0`) | `23.33 / 14.00` |
| **Synthetic Aadhaar (`n=22`: 16 extractable + 6 guardrails)** | `88 / 84` | `79` (`79 / 0`) | `3` | `0.00%` / `0.00%` | `5.95%` | `11.36%` / `7/22` (`31.8%`) | `59.0 / 92.48 / 94.33 / 96.0` | `92.48 / 94.33` | `n=0` | `63.78 / 95.33` |
| **Synthetic PAN (`n=4`: multidoc + heldout)** | `20 / 11` | `16` (`11 / 5`) | `0` | `31.25%` / `31.25%` | `0.00%` | `0.00%` | `79.3 / 92.75 / 93.60 / 96.0` | `92.82 / 94.00` | `92.60 / 92.00` (`min 91.5`) | `n=0` |
| **Synthetic Certificate OCR (`n=2` PDF-image)** | `16 / 11` | `11` (`11 / 0`) | `0` | `0.00%` / `0.00%` | `0.00%` | `0.00%` | `93.7 / 95.27 / 95.60 / 96.0` | `95.27 / 95.60` | `n=0` | `n=0` |
| **Synthetic Passport OCR (`n=1` baseline + `n=5` MRZ scans)** | `54 / 54` | `36` (`33 / 3`) | `18` | `8.33%` / `0.00%` | `33.33%` | `38.89%` | `89.7 / 94.85 / 95.50 / 96.2` | `94.82 / 95.60` | `95.23 / 95.20` (`n=3`) | `83.13 / 81.40` |
| **All Synthetic OCR Combined** | `178 / 160` | `142` (`134 / 8`) | `21` | `5.63%` / `3.62%` (`5/138`) | `14.37%` | `17.42%` | `59.0 / 93.33 / 95.00 / 96.2` | `93.31 / 95.32` | **`93.59 / 94.00`** (`min 91.5`) | `80.37 / 81.40` (`max 96.0`) |

**Empirical Relationship (`ocr_pct` vs Correctness):**
- **Real Aadhaar (`n=8`, reused in-sample):** `[40, 45)`: `2/3` (`66.7%`); `[45, 70)`: `5/7` (`71.4%`); `[70, 85)`: `4/6` (`66.7%`); `[85, 100]`: `7/7` (`100.0%`). High OCR confidence (`77.0%`) still produced wrong auto-accepted values when characters formed a plausible Verhoeff-valid string (`real_05`) or noisy name line, while lower-confidence `[40, 70)` lines still recovered `7/10` true fields (`flagged uncertain` for review).
- **Synthetic OCR (`142` predicted):** `[45, 70)`: `1/1` (`100%`); `[70, 85)`: `6/6` (`100%`); `[85, 100]`: `127/135` (`94.07%`). Notably, **all `8` incorrect synthetic OCR predictions (`5` PAN + `3` Passport VIZ) occurred at `91.5%–95.5%` confidence** — higher on average (`93.59%`) than correct predictions (`93.31%`). Those errors stem from layout/regex associations on crisp synthetic text, proving high OCR confidence does not prevent downstream extraction errors. Meanwhile, deterministic validators rejected high-confidence corrupted IDs (`81.4%–96.0%` OCR conf).

### 2B. RapidOCR PP-OCRv5 EN (Passport MRZ Fallback Path)

Evaluated on the `5` frozen Prompt 25 synthetic Passport MRZ scan variations (`clean_baseline`, `skew_3.8deg`, `lowres_110dpi`, `blur_jpeg`, `perspective_warp`) via the actual `_process_passport` fallback path and direct `RapidOcrAdapter` inspection:
- **Fallback Trigger Frequency:** `2/5` (`clean_baseline`, `perspective_warp`) where Tesseract failed MRZ structure/length.
- **Line Confidence (`0–100` normalized from `0.0–1.0`):** Across all `70` lines (`min=94.62`, `max=99.99`, `mean=99.02`, `median=99.43`); across the `10` MRZ lines (`min=97.77`, `max=99.95`, `mean=99.26`, `median=99.31`).
- **Fallback Field Outcome:** `18/18` predicted fallback fields exact (`min=96.4`, `max=100.0`, `mean=98.99`, `median=99.10`), `0` incorrect (`FAR=0.0%`, `FRR=0.0%`).
- **Cross-Benchmark Context (Prompt 24 `reports/ocr_ab_benchmark.md`):** On the `8` reused real Aadhaar cards, RapidOCR PP-OCRv5 EN averaged `81.39%` line confidence vs Tesseract's `51.95%` (a `+29.44` point distributional shift) yet still produced `6/8` wrong accepted names (`precision=0.143`) due to script/line-splitting errors — demonstrating directly that RapidOCR's raw confidence scale (`0–100`) is **not interchangeable** with Tesseract's `"ocr_pct"`.

### 2C. GLiNER (`urchade/gliner_multi-v2.1`, scale `0.0–1.0` `model_score`)

Evaluated across `13` synthetic documents (`4` multidoc resumes, `3` multidoc certificates, `2` Prompt 14 held-out resumes, `4` Prompt 15 held-out resumes; `114` GT-present slots, `42` GT-absent slots):
- **Score Distribution:** All raw candidate spans `[0.25, 1.0]` (`n=156`: `min=0.2547`, `max=0.9361`, `mean=0.5261`, `median=0.4868`). Raw top accepted spans `>= 0.45` (`n=68`: `mean=0.6703`, `median=0.6528`; correct `n=48` `mean=0.6833` vs incorrect `n=20` `mean=0.6392`); abstained `[0.25, 0.45)` spans (`n=22`: `mean=0.3746`, `median=0.3902`).

#### GLiNER Threshold Sweep (Raw Top Candidate Spans, `n=13` docs, `114` GT Present / `42` GT Absent)
| Threshold | Predicted | TP | Wrong (Present) | FP (Absent) | FN | Precision | Recall | F1 | FAR (Predicted) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.25` | 90 | 60 | 29 | **1** | 54 | 0.6667 | 0.5263 | 0.5882 | 0.3333 |
| `0.35` | 84 | 57 | 26 | **1** | 57 | 0.6786 | 0.5000 | 0.5758 | 0.3214 |
| **`0.45` *(current accept)*** | **68** | **48** | **20** | **0** | **66** | **0.7059** | **0.4211** | **0.5275** | **0.2941** |
| `0.55` | 53 | 37 | 16 | 0 | 77 | 0.6981 | 0.3246 | 0.4431 | 0.3019 |
| `0.65` | 34 | 25 | 9 | 0 | 89 | 0.7353 | 0.2193 | 0.3378 | 0.2647 |
| **`0.70` *(current review)*** | **26** | **21** | **5** | **0** | **93** | **0.8077** | **0.1842** | **0.3000** | **0.1923** |
| `0.80` | 17 | 14 | 3 | 0 | 100 | 0.8235 | 0.1228 | 0.2137 | 0.1765 |

#### Reliability Bins (Descriptive Only — Synthetic Ranking Behavior vs Calibration)
| Score Bin | Raw GLiNER (`n` / Correct / Empirical Acc / Mean Score) | Combined GLiNER (`agreed` + `semantic`, `n` / Correct / Empirical Acc) |
|---|---:|---:|
| `[0.25, 0.45)` | `22` / `12` / **`54.55%`** (mean `0.3746`) — *underconfident* | Abstained / passed to deterministic rules |
| `[0.45, 0.70)` | `42` / `27` / **`64.29%`** (mean `0.5771`) | `27` / `26` / **`96.30%`** (due to `agreed` corroboration) |
| `[0.70, 0.85)` | `17` / `13` / **`76.47%`** (mean `0.7878`) | `12` / `12` / **`100.0%`** |
| `[0.85, 1.00]` | `9` / `8` / **`88.89%`** (mean `0.8834`) | `8` / `8` / **`100.0%`** |

- **Probability Calibration Assessment:** Raw GLiNER scores show monotonic ranking (`54.6% -> 64.3% -> 76.5% -> 88.9%`), making them useful for *ordinal gating*, **not calibrated posterior probabilities** (`[0.25, 0.45)` hits `54.5%` at mean `0.375`, while synthetic certificate headers can still hit `0.8684` wrongly). ECE/Brier are intentionally not reported as formal calibration guarantees because `n=13` synthetic documents (`90` spans) is neither real-world nor large enough for post-hoc Platt/temperature fitting.
- **Combined Outcomes (`156` slots):** `agreed`=`44/44` exact (`0` manual review), `deterministic`=`53/62` exact (`51` manual review, `15` disagreements), `semantic`=`2/3` exact (`3/3` manual review).

---

## 3. Production Confidence-Scale Fixes & Before/After Impact

Inspection uncovered two **confidence-scale metadata errors** (both permitted under Section 6 without altering numeric thresholds or extraction heuristics):

1. **RapidOCR Passport MRZ Fallback Scale Separation (`src/document_ai.py`):**
   - **Before:** RapidOCR-sourced fields emitted `confidence_scale="ocr_pct"` (identical to Tesseract) and evaluated Tesseract's `conf < 70.0` manual-review cutoff against RapidOCR's normalized scores.
   - **After:** Fields originating from RapidOCR EN fallback emit **`confidence_scale="rapidocr_pct"`** with `"uncalibrated score"` in `confidence_note`, skip Tesseract's `< 70.0` cutoff (relying strictly on ICAO TD3 validation, `viz_label_unverified_by_mrz`, and OCR engine conflict checks), while optional VIZ fields preserved from Tesseract retain `confidence_scale="ocr_pct"`.
2. **Resume Deterministic-Winner Disagreement Scale Fix (`src/document_ai.py`):**
   - **Before:** When deterministic and GLiNER candidates disagreed (`15` slots in the `13`-doc evaluation), `_process_resume` emitted the rejected GLiNER score as `confidence` with `confidence_scale="model_score"`.
   - **After:** Any field with `selected_source == "deterministic"` (including `disagreement=True`) emits `confidence_scale="ocr_pct"` (image) or `confidence_scale="pdf_text"` (`confidence=None`, embedded PDF), while recording GLiNER's conflicting score cleanly in `confidence_note` and preserving `manual_review_required=True`.

- **Before/After Behavioral & Accuracy Metrics:** Accuracy, precision, recall, F1, abstention counts, and manual-review rates remain identical (`0` threshold changes) on clean/synthetic suites, while `15/15` Resume disagreement slots and `18/18` RapidOCR MRZ fallback slots now carry accurate engine-specific `confidence_scale` attribution.

---

## 4. Per-Engine Calibration Decisions

| Engine | Decision Outcome | Rationale |
|---|---|---|
| **Tesseract (`ocr_pct`)** | **3. Keep existing thresholds (`40.0` / `45.0` / `70.0`) unchanged; mark probability calibration as insufficient.** | `n=8` reused real cards (`32` slots) + synthetic cluster around `~93%` are insufficient for recalibration. Raising `40/45` cuts real-card `[40, 70)` recovery (`7/10` valid), while `[91.5, 95.5]%` synthetic layout errors and Verhoeff-valid misreads prove OCR confidence cannot prevent layout/ID errors alone. |
| **RapidOCR PP-OCRv5 EN (`rapidocr_pct`)** | **4. Do not use confidence as an acceptance signal; keep thresholds uncalibrated (`insufficient evidence`).** | Evaluated on `5` synthetic scans (`18` fallback fields, `0` errors; `96.4–100.0%`), leaving zero error variance for cutoff tuning; cross-engine real-card means (`81.4%` vs Tesseract `52.0%`) confirm incompatibility with Tesseract's `70%`. Strict ICAO TD3 check digits + engine conflict detection remain the acceptance gates. |
| **GLiNER (`model_score`)** | **1 & 3. Retain `0.25 / 0.45 / 0.70` thresholds; mark formal probability calibration as insufficient.** | On `13` synthetic documents, `0.45` is the exact point achieving `0` false positives on absent slots (`FP_absent=0`), while raw `[0.45, 0.70)` accuracy (`64.3%`) vs `>= 0.70` (`80.8%`) justifies manual review for uncorroborated `< 0.70` spans (and auto-acceptance only when deterministic agreement boosts bin accuracy to `96.3%`). Real-resume calibration remains unmeasured. |

---

## 5. Limitations, Sample-Size Warnings & Verification

- **Sample-Size & Domain Limitations:** Real-document evidence covers only `8` previously studied anonymized Aadhaar cards (`reused_in_sample`, not independent held-out validation). Real PAN, Resume, Certificate, and Passport distributions are unmeasured.
- **Scale Non-Interchangeability:** Numerical equality across `"ocr_pct"`, `"rapidocr_pct"`, `"model_score"`, and `"pdf_text"` does not imply equal error probability.
- **Files Changed:** `src/document_ai.py`, `tests/test_confidence_calibration.py`, and this report (`reports/confidence_calibration_report.md`). Docker, extractors, and frozen datasets are untouched.
- **Test Verification & Git Status:** Full suite executed via `.\.venv\Scripts\python.exe -m pytest -v`: **`119 collected, 119 passed, 0 failed, 0 skipped`**. Repository `HEAD` remains `c75d386` (uncommitted working-tree additions/modifications only; zero commits or pushes performed).
