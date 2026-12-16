# Aadhaar Preprocessing A/B Benchmark Report

- **Python:** `3.12.10` | **Platform:** `Windows-11-10.0.26300-SP0`
- **Command:** `python -m src.ocr.preprocessing_benchmark --all --json-name benchmark_results.json --md-name benchmark_report.md`
- **Privacy:** Zero extracted Aadhaar numbers, names, DOBs, or original real filenames are persisted in this report or JSON outputs.
- **Dataset Limitation:** The 8 anonymized real Aadhaar cards (`real_01`–`real_08`) were previously evaluated in prior experiments and serve as an engineering comparison set, **not** an independent held-out dataset.

## 1. Anonymized Real Sample (`n=8`, `real_01`–`real_08`)

| Variant | Transformation | Name Acc | DOB Acc | Gender Acc | Aadhaar Acc | 4/4 Exact | Review Rate | Avg Lat (s) | Peak RAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | Existing production preprocessing (conditional upscale, deskew, denoise, CLAHE) | 3/8 (37.5%) | 4/8 (50.0%) | 7/8 (87.5%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.5632 | 77.75 |
| `B` | Resolution normalization / cubic upscaling (min side -> 900px, max scale 3.0x) | 2/8 (25.0%) | 6/8 (75.0%) | 6/8 (75.0%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.6179 | 74.42 |
| `C` | CLAHE local contrast enhancement (clipLimit=2.0, tileGridSize=8x8) | 2/8 (25.0%) | 3/8 (37.5%) | 5/8 (62.5%) | 4/8 (50.0%) | 0/8 | 100.0% | 1.3489 | 70.0 |
| `D` | Edge-preserving denoising (bilateralFilter d=5, sigma=35) | 0/8 (0.0%) | 4/8 (50.0%) | 5/8 (62.5%) | 5/8 (62.5%) | 0/8 | 100.0% | 1.1237 | 70.15 |
| `E` | Deskew correction only (Hough median angle >= 2.0 deg) | 3/8 (37.5%) | 3/8 (37.5%) | 6/8 (75.0%) | 5/8 (62.5%) | 2/8 | 87.5% | 1.1693 | 74.1 |
| `F` | Adaptive Gaussian thresholding (blockSize=31, C=11) | 1/8 (12.5%) | 3/8 (37.5%) | 5/8 (62.5%) | 3/8 (37.5%) | 1/8 | 100.0% | 1.1805 | 69.8 |
| `G1` | Combined 1: Variant B resolution (900px) + Variant A deskew & conditional denoise/CLAHE | 2/8 (25.0%) | 4/8 (50.0%) | 5/8 (62.5%) | 4/8 (50.0%) | 2/8 | 100.0% | 1.7885 | 84.44 |
| `G2` | Combined 2: Variant B resolution (900px) + Variant E deskew + gentle bilateral denoise | 2/8 (25.0%) | 5/8 (62.5%) | 6/8 (75.0%) | 4/8 (50.0%) | 1/8 | 100.0% | 1.6922 | 84.45 |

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
| `G1` | `name` | 2 | 4 | 4 | 2 | 33.3% | 25.0% | 75.0% |
| `G1` | `dob` | 4 | 2 | 2 | 2 | 66.7% | 50.0% | 75.0% |
| `G1` | `gender` | 5 | 0 | 0 | 3 | 100.0% | 62.5% | 62.5% |
| `G1` | `aadhaar` | 4 | 0 | 0 | 4 | 100.0% | 50.0% | 50.0% |
| `G2` | `name` | 2 | 4 | 4 | 2 | 33.3% | 25.0% | 75.0% |
| `G2` | `dob` | 5 | 1 | 1 | 2 | 83.3% | 62.5% | 75.0% |
| `G2` | `gender` | 6 | 0 | 0 | 2 | 100.0% | 75.0% | 75.0% |
| `G2` | `aadhaar` | 4 | 1 | 1 | 3 | 80.0% | 50.0% | 62.5% |

### 1B. Per-Document Breakdown (`real_01`–`real_08`, Baseline A vs. Variants)

| Doc ID | `A` (N/D/G/A) | `B` (N/D/G/A) | `C` (N/D/G/A) | `D` (N/D/G/A) | `E` (N/D/G/A) | `F` (N/D/G/A) | `G1` (N/D/G/A) | `G2` (N/D/G/A) |
|---|---|---|---|---|---|---|---|---|
| `real_01` | `1111` (0.8772s) | `1111` (1.1694s) | `X111` (0.882s) | `X111` (1.0849s) | `1111` (0.803s) | `1111` (0.6859s) | `1111` (0.7773s) | `1111` (1.142s) |
| `real_02` | `X111` (1.491s) | `X111` (0.7385s) | `X111` (1.197s) | `X-11` (0.8856s) | `X-11` (1.3043s) | `X11-` (1.2043s) | `X111` (1.4175s) | `X111` (0.8961s) |
| `real_03` | `--1-` (1.9388s) | `X1--` (1.9114s) | `----` (1.5786s) | `X1--` (1.5588s) | `X--X` (0.691s) | `---X` (1.2904s) | `XX--` (1.2143s) | `XX1-` (1.6595s) |
| `real_04` | `XX1-` (1.3884s) | `XX1-` (1.9212s) | `--11` (1.2959s) | `X-11` (0.776s) | `1-11` (0.9945s) | `----` (1.0306s) | `XX1-` (1.932s) | `--1-` (2.0662s) |
| `real_05` | `X-1X` (1.2973s) | `X11X` (0.8877s) | `X---` (1.5205s) | `-11X` (1.0347s) | `X11X` (0.8848s) | `X---` (1.914s) | `----` (2.7328s) | `X11X` (0.9776s) |
| `real_06` | `1111` (1.1795s) | `1111` (2.0399s) | `111-` (1.2471s) | `-1-1` (0.9728s) | `1111` (0.9836s) | `X111` (0.6702s) | `1111` (2.271s) | `11-1` (2.5267s) |
| `real_07` | `--1-` (2.4639s) | `--1-` (2.0397s) | `1-1-` (1.8344s) | `--1-` (1.4496s) | `X-1-` (2.2685s) | `X-1-` (1.7411s) | `--1-` (2.113s) | `--1-` (2.2811s) |
| `real_08` | `11-1` (1.8696s) | `X1-1` (2.2356s) | `X--1` (1.2359s) | `---1` (1.2271s) | `-X-1` (1.4246s) | `--11` (0.9073s) | `X1-1` (1.85s) | `X1-1` (1.9881s) |

_Legend: `1` = exact match, `X` = wrong non-empty prediction, `-` = abstained/missing/rejected (`name`/`dob`/`gender`/`aadhaar`)._

## 2. Synthetic Fixtures (`n=22`: `16` Extractable + `6` Guardrail/Failure)

| Variant | Extractable 4/4 (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar (n=16) | Guardrail Safe Aadhaar (n=6) | Review Rate (n=22) | Avg Lat (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 16/16 (100.0%) | 16/16 | 16/16 | 16/16 | 16/16 | 6/6 (100.0%) | 31.8% | 0.9371 |
| `B` | 12/16 (75.0%) | 13/16 | 12/16 | 13/16 | 14/16 | 6/6 (100.0%) | 54.5% | 1.1061 |
| `C` | 10/16 (62.5%) | 14/16 | 12/16 | 14/16 | 13/16 | 6/6 (100.0%) | 54.5% | 1.1584 |
| `D` | 12/16 (75.0%) | 14/16 | 12/16 | 14/16 | 16/16 | 6/6 (100.0%) | 50.0% | 0.9584 |
| `E` | 14/16 (87.5%) | 15/16 | 14/16 | 15/16 | 16/16 | 6/6 (100.0%) | 45.5% | 1.0283 |
| `F` | 10/16 (62.5%) | 11/16 | 10/16 | 15/16 | 12/16 | 6/6 (100.0%) | 72.7% | 1.1337 |
| `G1` | 13/16 (81.2%) | 14/16 | 14/16 | 15/16 | 13/16 | 6/6 (100.0%) | 40.9% | 1.2403 |
| `G2` | 14/16 (87.5%) | 14/16 | 14/16 | 14/16 | 15/16 | 6/6 (100.0%) | 45.5% | 1.2105 |
