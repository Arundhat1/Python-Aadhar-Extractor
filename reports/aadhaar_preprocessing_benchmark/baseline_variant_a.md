# Aadhaar Preprocessing A/B Benchmark Report

- **Python:** `3.12.10` | **Platform:** `Windows-11-10.0.26300-SP0`
- **Command:** `python -m src.ocr.preprocessing_benchmark --variant A --json-name baseline_variant_a.json --md-name baseline_variant_a.md`
- **Privacy:** Zero extracted Aadhaar numbers, names, DOBs, or original real filenames are persisted in this report or JSON outputs.
- **Dataset Limitation:** The 8 anonymized real Aadhaar cards (`real_01`–`real_08`) were previously evaluated in prior experiments and serve as an engineering comparison set, **not** an independent held-out dataset.

## 1. Anonymized Real Sample (`n=8`, `real_01`–`real_08`)

| Variant | Transformation | Name Acc | DOB Acc | Gender Acc | Aadhaar Acc | 4/4 Exact | Review Rate | Avg Lat (s) | Peak RAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | Existing production preprocessing (conditional upscale, deskew, denoise, CLAHE) | 3/8 (37.5%) | 4/8 (50.0%) | 7/8 (87.5%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.4881 | 75.04 |

### 1A. Real-Sample Per-Field Precision, Recall, Coverage & Errors

| Variant | Field | Correct | Incorrect | FP | Missing | Precision | Recall | Coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A` | `name` | 3 | 3 | 3 | 2 | 50.0% | 37.5% | 75.0% |
| `A` | `dob` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |
| `A` | `gender` | 7 | 0 | 0 | 1 | 100.0% | 87.5% | 87.5% |
| `A` | `aadhaar` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |

### 1B. Per-Document Breakdown (`real_01`–`real_08`, Baseline A vs. Variants)

| Doc ID | `A` (N/D/G/A) |
|---|---|
| `real_01` | `1111` (1.1671s) |
| `real_02` | `X111` (1.3853s) |
| `real_03` | `--1-` (2.4055s) |
| `real_04` | `XX1-` (1.2596s) |
| `real_05` | `X-1X` (1.1612s) |
| `real_06` | `1111` (1.033s) |
| `real_07` | `--1-` (1.8299s) |
| `real_08` | `11-1` (1.6631s) |

_Legend: `1` = exact match, `X` = wrong non-empty prediction, `-` = abstained/missing/rejected (`name`/`dob`/`gender`/`aadhaar`)._

## 2. Synthetic Fixtures (`n=22`: `16` Extractable + `6` Guardrail/Failure)

| Variant | Extractable 4/4 (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar (n=16) | Guardrail Safe Aadhaar (n=6) | Review Rate (n=22) | Avg Lat (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 16/16 (100.0%) | 16/16 | 16/16 | 16/16 | 16/16 | 6/6 (100.0%) | 31.8% | 0.8085 |
