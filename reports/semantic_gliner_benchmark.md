# Semantic Field Extraction Benchmark: GLiNER multi-v2.1 vs Deterministic

> **Scope notice:** All documents evaluated here are **synthetic** fixtures (`is_synthetic: true`). Zero real Aadhaar documents or real personal data were used. Strong synthetic metrics do not prove generalization to noisy real-world documents.

## 1. Environment & Model Metadata
- **Checkpoint:** `urchade/gliner_multi-v2.1` (Apache-2.0, Backbone `microsoft/mdeberta-v3-base`, CPU execution)
- **Hugging Face Cache Snapshot Size:** `1106.4 MiB` total (`1102.29 MiB` weights/config + `4.11 MiB` mdeberta-v3-base tokenizer)
- **Dataset:** `16` synthetic docs (`76` present ground-truth fields across `12` canonical slots = `192` total `(doc, field)` slots)
- **Doc types:** `{"synthetic_aadhaar": 6, "synthetic_pan": 3, "synthetic_resume": 4, "synthetic_certificate": 3}`
- **Runtime:** Python `3.12.10`, Platform `Windows-11-10.0.26300-SP0`, `gliner==0.2.30`, `torch==2.15.0+cpu`

## 2. Overall 3-Way Comparison

| Strategy | Precision | Recall | F1 | Exact Match | Canonical Acc | Missing (FN) | Incorrect | False Positives (Absent) | Absent Rejection | Load (s) | Avg Latency (ms) | Peak RAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Deterministic Baseline | 0.795 | 0.408 | 0.539 | 0.408 | 0.408 | 37 | 8 | 0 | 1.000 | 0.0 | 0.29 | 31.5 |
| B. Raw GLiNER multi-v2.1 | 0.774 | 0.632 | 0.696 | 0.632 | 0.632 | 14 | 14 | 0 | 1.000 | 8.737 | 420.02 | 2953.51 |
| C. Combined (GLiNER + Deterministic Guardrails) | 0.818 | 0.711 | 0.761 | 0.711 | 0.711 | 10 | 12 | 0 | 1.000 | 9.623 | 352.18 | 1987.85 |

- **Span Offset Invariant (`text[char_start:char_end] == original_span`):** deterministic=0 mismatches, gliner=0 mismatches, combined=0 mismatches
- **Empty OCR Failure (`synth_015`):** deterministic: matched=0, fp_absent=0, manual_review=True, gliner: matched=0, fp_absent=0, manual_review=True, combined: matched=0, fp_absent=0, manual_review=True

## 3. Per-Field Breakdown (Canonical Match / Missing / Incorrect / False Positives)

| Field | GT Present | A (Det) TP / FN / Inc / FP | A F1 | B (GLiNER) TP / FN / Inc / FP | B F1 | C (Combined) TP / FN / Inc / FP | C F1 |
|---|---:|---|---:|---|---:|---|---:|
| `person.name` | 15 | 8 / 0 / 7 / 0 | 0.533 | 6 / 3 / 6 / 0 | 0.444 | 9 / 0 / 6 / 0 | 0.600 |
| `person.address` | 4 | 0 / 4 / 0 / 0 | 0.000 | 0 / 1 / 3 / 0 | 0.000 | 0 / 1 / 3 / 0 | 0.000 |
| `person.date_of_birth` | 10 | 10 / 0 / 0 / 0 | 1.000 | 10 / 0 / 0 / 0 | 1.000 | 10 / 0 / 0 / 0 | 1.000 |
| `person.gender` | 9 | 9 / 0 / 0 / 0 | 1.000 | 9 / 0 / 0 / 0 | 1.000 | 9 / 0 / 0 / 0 | 1.000 |
| `person.phone` | 4 | 1 / 3 / 0 / 0 | 0.400 | 1 / 3 / 0 / 0 | 0.400 | 1 / 3 / 0 / 0 | 0.400 |
| `person.email` | 4 | 3 / 0 / 1 / 0 | 0.750 | 0 / 1 / 3 / 0 | 0.000 | 3 / 0 / 1 / 0 | 0.750 |
| `education.institution` | 7 | 0 / 7 / 0 / 0 | 0.000 | 6 / 0 / 1 / 0 | 0.857 | 6 / 0 / 1 / 0 | 0.857 |
| `education.department` | 7 | 0 / 7 / 0 / 0 | 0.000 | 4 / 3 / 0 / 0 | 0.727 | 4 / 3 / 0 / 0 | 0.727 |
| `education.qualification` | 7 | 0 / 7 / 0 / 0 | 0.000 | 6 / 0 / 1 / 0 | 0.857 | 6 / 0 / 1 / 0 | 0.857 |
| `employment.company` | 3 | 0 / 3 / 0 / 0 | 0.000 | 2 / 1 / 0 / 0 | 0.800 | 2 / 1 / 0 / 0 | 0.800 |
| `employment.designation` | 3 | 0 / 3 / 0 / 0 | 0.000 | 1 / 2 / 0 / 0 | 0.500 | 1 / 2 / 0 / 0 | 0.500 |
| `employment.experience` | 3 | 0 / 3 / 0 / 0 | 0.000 | 3 / 0 / 0 / 0 | 1.000 | 3 / 0 / 0 / 0 | 1.000 |

## 4. Per-Document-Type Performance

| Document Type | Strategy | GT Present | TP | Missing | Incorrect | FP (Absent) | Precision | Recall | F1 | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `synthetic_aadhaar` | A. Deterministic Baseline | 15 | 15 | 0 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| `synthetic_aadhaar` | B. Raw GLiNER multi-v2.1 | 15 | 10 | 3 | 2 | 0 | 0.833 | 0.667 | 0.741 | 0.667 |
| `synthetic_aadhaar` | C. Combined (GLiNER + Deterministic Guardrails) | 15 | 13 | 0 | 2 | 0 | 0.867 | 0.867 | 0.867 | 0.867 |
| `synthetic_certificate` | A. Deterministic Baseline | 14 | 2 | 9 | 3 | 0 | 0.400 | 0.143 | 0.211 | 0.143 |
| `synthetic_certificate` | B. Raw GLiNER multi-v2.1 | 14 | 10 | 1 | 3 | 0 | 0.769 | 0.714 | 0.741 | 0.714 |
| `synthetic_certificate` | C. Combined (GLiNER + Deterministic Guardrails) | 14 | 10 | 1 | 3 | 0 | 0.769 | 0.714 | 0.741 | 0.714 |
| `synthetic_pan` | A. Deterministic Baseline | 7 | 4 | 0 | 3 | 0 | 0.571 | 0.571 | 0.571 | 0.571 |
| `synthetic_pan` | B. Raw GLiNER multi-v2.1 | 7 | 6 | 0 | 1 | 0 | 0.857 | 0.857 | 0.857 | 0.857 |
| `synthetic_pan` | C. Combined (GLiNER + Deterministic Guardrails) | 7 | 6 | 0 | 1 | 0 | 0.857 | 0.857 | 0.857 | 0.857 |
| `synthetic_resume` | A. Deterministic Baseline | 40 | 10 | 28 | 2 | 0 | 0.833 | 0.250 | 0.385 | 0.250 |
| `synthetic_resume` | B. Raw GLiNER multi-v2.1 | 40 | 22 | 10 | 8 | 0 | 0.733 | 0.550 | 0.629 | 0.550 |
| `synthetic_resume` | C. Combined (GLiNER + Deterministic Guardrails) | 40 | 25 | 9 | 6 | 0 | 0.806 | 0.625 | 0.704 | 0.625 |

## 5. Key Error Patterns Observed

### A. Deterministic Baseline (45 error slots)
- `pan_001` `person.name` (**incorrect**): gt=`Rohan Demoplayer` pred=`Name: Rohan Demoplayer` (conf=1.0, status=valid)
- `pan_002` `person.name` (**incorrect**): gt=`Meera Fixturetest` pred=`Name: Meera Fixturetest` (conf=1.0, status=valid)
- `pan_003` `person.name` (**incorrect**): gt=`Kunal Noisyscan` pred=`Name: Kunal Noisyscan` (conf=1.0, status=valid)
- `resume_001` `person.name` (**incorrect**): gt=`Aditi Sampleperson` pred=`Email: aditisample@example.org` (conf=1.0, status=valid)
- `resume_001` `person.address` (**missing**): gt=`42 MG Road, Pune, Maharashtra 411001` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `person.phone` (**missing**): gt=`+91 9876543210` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `person.email` (**incorrect**): gt=`aditi.sample@example.org` pred=`aditisample@example.org` (conf=1.0, status=valid)
- `resume_001` `education.institution` (**missing**): gt=`Pune Institute of Demo Technology` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `education.department` (**missing**): gt=`Computer Science` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `education.qualification` (**missing**): gt=`B.Tech` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `employment.company` (**missing**): gt=`Nimbus Cloud Solutions Pvt Ltd` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `employment.designation` (**missing**): gt=`Senior Backend Engineer` pred=`None` (conf=0.0, status=not_found)
- ... and 33 more recorded in JSON.

### B. Raw GLiNER multi-v2.1 (28 error slots)
- `synth_001` `person.name` (**missing**): gt=`Aarav Testuser` pred=`None` (conf=0.2514, status=abstained_low_confidence)
- `synth_002` `person.name` (**incorrect**): gt=`Priya Demofixture` pred=`Priya` (conf=0.6641, status=unvalidated)
- `synth_005` `person.name` (**missing**): gt=`Meera Yearonly` pred=`None` (conf=0.0, status=not_found)
- `synth_006` `person.name` (**missing**): gt=`Rohan IssueDateTrap` pred=`None` (conf=0.0, status=not_found)
- `synth_008` `person.name` (**incorrect**): gt=`KARTHIK TEST RECORD` pred=`SURESH` (conf=0.4681, status=unvalidated)
- `pan_001` `person.name` (**incorrect**): gt=`Rohan Demoplayer` pred=`Suresh Demoplayer` (conf=0.7888, status=unvalidated)
- `resume_001` `person.address` (**incorrect**): gt=`42 MG Road, Pune, Maharashtra 411001` pred=`42 MG Road` (conf=0.656, status=unvalidated)
- `resume_001` `person.phone` (**missing**): gt=`+91 9876543210` pred=`None` (conf=0.4495, status=abstained_low_confidence)
- `resume_001` `person.email` (**missing**): gt=`aditi.sample@example.org` pred=`None` (conf=0.0, status=not_found)
- `resume_001` `education.department` (**missing**): gt=`Computer Science` pred=`None` (conf=0.3016, status=abstained_low_confidence)
- `resume_001` `employment.designation` (**missing**): gt=`Senior Backend Engineer` pred=`None` (conf=0.0, status=not_found)
- `resume_002` `person.name` (**incorrect**): gt=`Siddharth Placeholder` pred=`Siddharth` (conf=0.8329, status=unvalidated)
- ... and 16 more recorded in JSON.

### C. Combined (GLiNER + Deterministic Guardrails) (22 error slots)
- `synth_002` `person.name` (**incorrect**): gt=`Priya Demofixture` pred=`Priya` (conf=0.6641, status=valid)
- `synth_008` `person.name` (**incorrect**): gt=`KARTHIK TEST RECORD` pred=`SURESH` (conf=0.4681, status=valid)
- `pan_001` `person.name` (**incorrect**): gt=`Rohan Demoplayer` pred=`Suresh Demoplayer` (conf=0.7888, status=valid)
- `resume_001` `person.address` (**incorrect**): gt=`42 MG Road, Pune, Maharashtra 411001` pred=`42 MG Road` (conf=0.656, status=valid)
- `resume_001` `person.phone` (**missing**): gt=`+91 9876543210` pred=`None` (conf=0.4495, status=abstained_low_confidence)
- `resume_001` `person.email` (**incorrect**): gt=`aditi.sample@example.org` pred=`aditisample@example.org` (conf=0.0, status=valid)
- `resume_001` `education.department` (**missing**): gt=`Computer Science` pred=`None` (conf=0.3016, status=abstained_low_confidence)
- `resume_001` `employment.designation` (**missing**): gt=`Senior Backend Engineer` pred=`None` (conf=0.0, status=not_found)
- `resume_002` `person.name` (**incorrect**): gt=`Siddharth Placeholder` pred=`Siddharth` (conf=0.8329, status=valid)
- `resume_002` `person.address` (**missing**): gt=`19 Sector 14, Nagpur, Maharashtra 440010` pred=`None` (conf=0.0, status=not_found)
- `resume_002` `education.institution` (**incorrect**): gt=`Nagpur Demo University` pred=`Demo University` (conf=0.5748, status=valid)
- `resume_002` `employment.company` (**missing**): gt=`Horizon Analytics India` pred=`None` (conf=0.0, status=not_found)
- ... and 10 more recorded in JSON.
