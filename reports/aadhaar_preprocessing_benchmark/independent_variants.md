# Aadhaar Preprocessing A/B Benchmark Report

- **Python:** `3.12.10` | **Platform:** `Windows-11-10.0.26300-SP0`
- **Command:** `python -m src.ocr.preprocessing_benchmark --all --json-name independent_variants.json --md-name independent_variants.md`
- **Privacy:** Zero extracted Aadhaar numbers, names, DOBs, or original real filenames are persisted in this report or JSON outputs.
- **Dataset Limitation:** The 8 anonymized real Aadhaar cards (`real_01`–`real_08`) were previously evaluated in prior experiments and serve as an engineering comparison set, **not** an independent held-out dataset.

## 1. Anonymized Real Sample (`n=8`, `real_01`–`real_08`)

| Variant | Transformation | Name Acc | DOB Acc | Gender Acc | Aadhaar Acc | 4/4 Exact | Review Rate | Avg Lat (s) | Peak RAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | Existing production preprocessing (conditional upscale, deskew, denoise, CLAHE) | 3/8 (37.5%) | 4/8 (50.0%) | 7/8 (87.5%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.1306 | 74.12 |
| `B` | Resolution normalization / cubic upscaling (min side -> 900px, max scale 3.0x) | 2/8 (25.0%) | 6/8 (75.0%) | 6/8 (75.0%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.0168 | 73.77 |
| `C` | CLAHE local contrast enhancement (clipLimit=2.0, tileGridSize=8x8) | 2/8 (25.0%) | 3/8 (37.5%) | 5/8 (62.5%) | 4/8 (50.0%) | 0/8 | 100.0% | 0.853 | 70.61 |
| `D` | Edge-preserving denoising (bilateralFilter d=5, sigma=35) | 0/8 (0.0%) | 4/8 (50.0%) | 5/8 (62.5%) | 5/8 (62.5%) | 0/8 | 100.0% | 0.7974 | 70.16 |
| `E` | Deskew correction only (Hough median angle >= 2.0 deg) | 3/8 (37.5%) | 3/8 (37.5%) | 6/8 (75.0%) | 5/8 (62.5%) | 2/8 | 87.5% | 0.7014 | 74.32 |
| `F` | Adaptive Gaussian thresholding (blockSize=31, C=11) | 1/8 (12.5%) | 3/8 (37.5%) | 5/8 (62.5%) | 3/8 (37.5%) | 1/8 | 100.0% | 0.8703 | 69.64 |

### 1A. Real-Sample Per-Field Precision, Recall, Coverage & Errors

| Variant | Field | Correct | Incorrect | FP | Missing | Precision | Recall | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A` | `name` | 3 | 3 | 3 | 2 | 50.0% | 37.5% | 75.0% |
| `A` | `dob` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |
| `A` | `gender` | 7 | 0 | 0 | 1 | 100.0% | 87.5% | 87.5% |
| `A` | `aadhaar` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |
| `B` | `name` | 2 | 5 | 5 | 1 | 28.6% | 25.0% | 87.5% |
| `B` | `dob` | 6 | 1 | 1 | 1 | 85.7% | 75.0% | 87.5% |
| `B` | `gender` | 6 | 0 | 0 | 2 | 100.0% | 75.0% | 75.0% |
| `B` | `aadhaar` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |
| `C` | `name` | 2 | 4 | 4 | 2 | 33.3% | 25.0% | 75.0% |
| `C` | `dob` | 3 | 0 | 0 | 5 | 100.0% | 37.5% | 37.5% |
| `C` | `gender` | 5 | 0 | 0 | 3 | 100.0% | 62.5% | 62.5% |
| `C` | `aadhaar` | 4 | 0 | 0 | 4 | 100.0% | 50.0% | 50.0% |
| `D` | `name` | 0 | 4 | 4 | 4 | 0.0% | 0.0% | 50.0% |
| `D` | `dob` | 4 | 0 | 0 | 4 | 100.0% | 50.0% | 50.0% |
| `D` | `gender` | 5 | 0 | 0 | 3 | 100.0% | 62.5% | 62.5% |
| `D` | `aadhaar` | 5 | 1 | 1 | 2 | 83.3% | 62.5% | 75.0% |
| `E` | `name` | 3 | 4 | 4 | 1 | 42.9% | 37.5% | 87.5% |
| `E` | `dob` | 3 | 1 | 1 | 4 | 75.0% | 37.5% | 50.0% |
| `E` | `gender` | 6 | 0 | 0 | 2 | 100.0% | 75.0% | 75.0% |
| `E` | `aadhaar` | 5 | 2 | 2 | 1 | 71.4% | 62.5% | 87.5% |
| `F` | `name` | 1 | 4 | 4 | 3 | 20.0% | 12.5% | 62.5% |
| `F` | `dob` | 3 | 0 | 0 | 5 | 100.0% | 37.5% | 37.5% |
| `F` | `gender` | 5 | 0 | 0 | 3 | 100.0% | 62.5% | 62.5% |
| `F` | `aadhaar` | 3 | 1 | 1 | 4 | 75.0% | 37.5% | 50.0% |

### 1B. Per-Document Breakdown (`real_01`–`real_08`, Baseline A vs. Variants)

| Doc ID | `A` (N/D/G/A) | `B` (N/D/G/A) | `C` (N/D/G/A) | `D` (N/D/G/A) | `E` (N/D/G/A) | `F` (N/D/G/A) |
|---|---|---|---|---|---|---|
| `real_01` | `1111` (0.7769s) | `1111` (0.5884s) | `X111` (0.5237s) | `X111` (0.7004s) | `1111` (0.5016s) | `1111` (0.6132s) |
| `real_02` | `X111` (1.2634s) | `X111` (0.5355s) | `X111` (0.589s) | `X-11` (0.6896s) | `X-11` (0.7201s) | `X11-` (0.8963s) |
| `real_03` | `--1-` (1.4828s) | `X1--` (1.3253s) | `----` (0.931s) | `X1--` (0.9406s) | `X--X` (0.6578s) | `---X` (0.9304s) |
| `real_04` | `XX1-` (1.1807s) | `XX1-` (1.3586s) | `--11` (0.6793s) | `X-11` (0.6154s) | `1-11` (0.6131s) | `----` (0.7396s) |
| `real_05` | `X-1X` (1.0776s) | `X11X` (0.5912s) | `X---` (1.0703s) | `-11X` (0.7729s) | `X11X` (0.4543s) | `X---` (1.3956s) |
| `real_06` | `1111` (0.8513s) | `1111` (1.1315s) | `111-` (0.9127s) | `-1-1` (0.7167s) | `1111` (0.6792s) | `X111` (0.4263s) |
| `real_07` | `--1-` (1.2907s) | `--1-` (1.3691s) | `1-1-` (1.1747s) | `--1-` (1.11s) | `X-1-` (1.2065s) | `X-1-` (1.2053s) |
| `real_08` | `11-1` (1.1216s) | `X1-1` (1.2347s) | `X--1` (0.9436s) | `---1` (0.8336s) | `-X-1` (0.7785s) | `--11` (0.756s) |

_Legend: `1` = exact match, `X` = wrong non-empty prediction, `-` = abstained/missing/rejected (`name`/`dob`/`gender`/`aadhaar`)._

## 2. Synthetic Fixtures (`n=22`: `16` Extractable + `6` Guardrail/Failure)

| Variant | Extractable 4/4 (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar (n=16) | Guardrail Safe Aadhaar (n=6) | Review Rate (n=22) | Avg Lat (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 16/16 (100.0%) | 16/16 | 16/16 | 16/16 | 16/16 | 6/6 (100.0%) | 31.8% | 0.6638 |
| `B` | 12/16 (75.0%) | 13/16 | 12/16 | 13/16 | 14/16 | 6/6 (100.0%) | 54.5% | 0.7425 |
| `C` | 10/16 (62.5%) | 14/16 | 12/16 | 14/16 | 13/16 | 6/6 (100.0%) | 54.5% | 0.7211 |
| `D` | 12/16 (75.0%) | 14/16 | 12/16 | 14/16 | 16/16 | 6/6 (100.0%) | 50.0% | 0.6816 |
| `E` | 14/16 (87.5%) | 15/16 | 14/16 | 15/16 | 16/16 | 6/6 (100.0%) | 45.5% | 0.6418 |
| `F` | 10/16 (62.5%) | 11/16 | 10/16 | 15/16 | 12/16 | 6/6 (100.0%) | 72.7% | 0.7572 |
