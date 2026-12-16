# Aadhaar Preprocessing A/B Benchmark Report

- **Python:** `3.12.10` | **Platform:** `Windows-11-10.0.26300-SP0`
- **Command:** `python -m src.ocr.preprocessing_benchmark --variants A G1 G2 --json-name combined_variants.json --md-name combined_variants.md`
- **Privacy:** Zero extracted Aadhaar numbers, names, DOBs, or original real filenames are persisted in this report or JSON outputs.
- **Dataset Limitation:** The 8 anonymized real Aadhaar cards (`real_01`–`real_08`) were previously evaluated in prior experiments and serve as an engineering comparison set, **not** an independent held-out dataset.

## 1. Anonymized Real Sample (`n=8`, `real_01`–`real_08`)

| Variant | Transformation | Name Acc | DOB Acc | Gender Acc | Aadhaar Acc | 4/4 Exact | Review Rate | Avg Lat (s) | Peak RAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | Existing production preprocessing (conditional upscale, deskew, denoise, CLAHE) | 3/8 (37.5%) | 4/8 (50.0%) | 7/8 (87.5%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.0277 | 73.33 |
| `G1` | Combined 1: Variant B resolution (900px) + Variant A deskew & conditional denoise/CLAHE | 2/8 (25.0%) | 4/8 (50.0%) | 5/8 (62.5%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.1862 | 82.86 |
| `G2` | Combined 2: Variant B resolution (900px) + Variant E deskew + gentle bilateral denoise | 2/8 (25.0%) | 5/8 (62.5%) | 6/8 (75.0%) | 4/8 (50.0%) | 1/8 | 100.0% | 0.9967 | 82.51 |

### 1A. Real-Sample Per-Field Precision, Recall, Coverage & Errors

| Variant | Field | Correct | Incorrect | FP | Missing | Precision | Recall | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A` | `name` | 3 | 3 | 3 | 2 | 50.0% | 37.5% | 75.0% |
| `A` | `dob` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |
| `A` | `gender` | 7 | 0 | 0 | 1 | 100.0% | 87.5% | 87.5% |
| `A` | `aadhaar` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |
| `G1` | `name` | 2 | 4 | 4 | 2 | 33.3% | 25.0% | 75.0% |
| `G1` | `dob` | 4 | 2 | 2 | 2 | 66.7% | 50.0% | 75.0% |
| `G1` | `gender` | 5 | 0 | 0 | 3 | 100.0% | 62.5% | 62.5% |
| `G1` | `aadhaar` | 4 | 0 | 0 | 4 | 100.0% | 50.0% | 50.0% |
| `G2` | `name` | 2 | 4 | 4 | 2 | 33.3% | 25.0% | 75.0% |
| `G2` | `dob` | 5 | 1 | 1 | 2 | 83.3% | 62.5% | 75.0% |
| `G2` | `gender` | 6 | 0 | 0 | 2 | 100.0% | 75.0% | 75.0% |
| `G2` | `aadhaar` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |

### 1B. Per-Document Breakdown (`real_01`–`real_08`, Baseline A vs. Variants)

| Doc ID | `A` (N/D/G/A) | `G1` (N/D/G/A) | `G2` (N/D/G/A) |
|---|---|---|---|
| `real_01` | `1111` (0.5989s) | `1111` (0.6527s) | `1111` (0.6263s) |
| `real_02` | `X111` (1.088s) | `X111` (1.203s) | `X111` (0.5864s) |
| `real_03` | `--1-` (1.4384s) | `XX--` (1.0797s) | `XX1-` (1.0445s) |
| `real_04` | `XX1-` (1.0165s) | `XX1-` (1.3351s) | `--1-` (1.3079s) |
| `real_05` | `X-1X` (0.9553s) | `----` (1.4988s) | `X11X` (0.6045s) |
| `real_06` | `1111` (0.8358s) | `1111` (1.1574s) | `11-1` (1.2525s) |
| `real_07` | `--1-` (1.2309s) | `--1-` (1.3546s) | `--1-` (1.3062s) |
| `real_08` | `11-1` (1.0579s) | `X1-1` (1.2079s) | `X1-1` (1.2456s) |

_Legend: `1` = exact match, `X` = wrong non-empty prediction, `-` = abstained/missing/rejected (`name`/`dob`/`gender`/`aadhaar`)._

## 2. Synthetic Fixtures (`n=22`: `16` Extractable + `6` Guardrail/Failure)

| Variant | Extractable 4/4 (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar (n=16) | Guardrail Safe Aadhaar (n=6) | Review Rate (n=22) | Avg Lat (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 16/16 (100.0%) | 16/16 | 16/16 | 16/16 | 16/16 | 6/6 (100.0%) | 31.8% | 0.6568 |
| `G1` | 13/16 (81.2%) | 14/16 | 14/16 | 15/16 | 13/16 | 6/6 (100.0%) | 40.9% | 0.838 |
| `G2` | 14/16 (87.5%) | 14/16 | 14/16 | 14/16 | 15/16 | 6/6 (100.0%) | 45.5% | 0.7912 |
