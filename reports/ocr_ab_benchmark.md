# OCR Engine A/B Benchmark Report

- **Python:** `3.12.10` | **Platform:** `Windows-11-10.0.26300-SP0`
- **Packages:** `pytesseract==0.3.13`, `rapidocr==3.10.1`, `onnxruntime==1.32.0`, `opencv-python-headless==4.14.0.94`
- **Extraction Rules:** Unchanged across all runs (`src.preprocessing` + `src.extraction` + Verhoeff + confidence abstention).

## 1. Synthetic Suite (22 Fixtures — `16` Extractable + `6` Guardrail/Failure)

### 1A. OCR Text Quality (Pre-Extractor Raw OCR Lines)

| Engine | Avg Lines | Mean Conf (0-100) | Name Raw Hit | DOB Raw Hit | Gender Raw Hit | Aadhaar Raw Hit | Mean Char Sim (Name/DOB/Aadhaar) |
|---|---:|---:|---:|---:|---:|---:|---|
| `tesseract` | 8.59 | 90.46 | 95.5% | 95.5% | 95.5% | 90.9% | 0.955 / 0.955 / 0.935 |
| `rapidocr_ppocrv5_en` | 8.86 | 92.9 | 95.5% | 95.5% | 95.5% | 86.4% | 0.958 / 0.973 / 0.926 |
| `rapidocr_ppocrv5_devanagari` | 8.86 | 95.53 | 72.7% | 95.5% | 95.5% | 86.4% | 0.939 / 0.963 / 0.909 |

### 1B. Downstream Extraction Accuracy & Guardrails

| Engine | Extractable 4/4 Exact (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar Valid (n=16) | Guardrail Rejection (n=6) | Manual Review Rate (n=22) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tesseract` | 16/16 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 6/6 (100.0%) | 31.8% |
| `rapidocr_ppocrv5_en` | 16/16 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 6/6 (100.0%) | 27.3% |
| `rapidocr_ppocrv5_devanagari` | 15/16 (93.8%) | 93.8% | 100.0% | 100.0% | 100.0% | 6/6 (100.0%) | 27.3% |

### 1C. Speed, Load Time & Memory Footprint (Isolated Subprocesses, CPU)

| Engine | Load Time (s) | Avg Latency (s) | Median Latency (s) | P95 Latency (s) | Peak Process RAM (MiB) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `tesseract` | 0.0 | 2.4977 | 2.2243 | 3.6439 | 71.53 | 0.0 (CPU) |
| `rapidocr_ppocrv5_en` | 2.6453 | 6.3251 | 5.6425 | 9.9286 | 604.04 | 0.0 (CPU) |
| `rapidocr_ppocrv5_devanagari` | 2.4419 | 6.3486 | 5.7132 | 9.9698 | 600.99 | 0.0 (CPU) |

## 2. Anonymized Local Sample (n=8 Aggregate Metrics Only — Zero PII Logged)

| Engine | Name Exact | DOB Exact | Gender Exact | Aadhaar Exact | Mean Conf | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `tesseract` | 3/8 | 4/8 | 7/8 | 4/8 | 51.95 | 4.2196 |
| `rapidocr_ppocrv5_en` | 1/8 | 3/8 | 8/8 | 6/8 | 81.39 | 6.4145 |
| `rapidocr_ppocrv5_devanagari` | 3/8 | 6/8 | 8/8 | 6/8 | 85.39 | 6.7882 |
