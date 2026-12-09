# Dataset Documentation & Synthetic Test Fixtures

## Privacy & Security Policy

- **Zero real PII in version control:** Original Aadhaar card images, real names, dates of birth, and real 12-digit Aadhaar numbers must **never** be committed to Git or uploaded to external services.
- **Gitignore isolation:** Paths such as `aadhar/`, `Aadhar autofulfill.csv`, `data/private/`, `data/private_eval/`, `data/raw/`, and `output/` are explicitly excluded in [`.gitignore`](../.gitignore).
- **Synthetic-only tracked fixtures:** Only explicitly allowlisted fixtures under `data/synthetic/` are tracked for development, regression testing, and CI. Every synthetic image carries a prominent `"SYNTHETIC TEST DOCUMENT - INVALID / NOT A REAL ID"` header and `"SYNTHETIC"` / `"INVALID IDENTIFIER FOR TESTING ONLY"` markings.

---

## Synthetic Dataset Layout (`data/synthetic/`)

```text
data/
├── README.md
└── synthetic/
    ├── manifest.json       # Dataset summary, PRNG seed, and category counts
    ├── ground_truth.csv    # Expected fields and test-case metadata
    └── images/             # 22 synthetic PNG card renders (synth_001.png .. synth_022.png)
```

### Ground-Truth CSV Schema (`data/synthetic/ground_truth.csv`)

Always load `ground_truth.csv` with `dtype=str` (never default pandas numeric inference) so identifier strings preserve exact formatting and never cast to `float64`.

| Column | Description |
|---|---|
| `filename` | Image filename under `data/synthetic/images/` (`synth_001.png` .. `synth_022.png`) |
| `entity_id` | Synthetic entity identifier for group-aware train/test splitting (guards against split leakage) |
| `name` | Fictional holder name (single-word, multi-word, uppercase, guardian-line variants) |
| `dob` | Expected date string (`DD/MM/YYYY`, `DD-MM-YYYY`, or `YYYY`) |
| `aadhaar` | Dummy 12-digit test identifier (`9990...` range) or intentionally invalid string (11-digit / masked) |
| `gender` | Expected gender (`Male` or `Female`) |
| `scenario` | Specific test scenario identifier |
| `category` | High-level stress-test category |
| `expected_verhoeff_valid` | `"true"` or `"false"` indicating whether `aadhaar` passes Verhoeff checksum validation |
| `is_synthetic` | Always `"true"` |
| `notes` | Human-readable purpose of the fixture |

---

## Covered Test Categories (22 Fixtures)

| Category | Count | Fixtures (`synth_001` .. `synth_022`) | Purpose |
|---|---:|---|---|
| `clean` | 2 | `001`–`002` | Canonical `Male` and `Female` baselines |
| `gender_edge_case` | 1 | `003` | Mixed/uppercase `FEMALE / Female` separator trap (`"male"` substring bug) |
| `date_format` | 3 | `004`–`006` | Hyphenated `DD-MM-YYYY`, `Year of Birth: YYYY`, and `Issue Date` decoy alongside DOB |
| `name_edge_case` | 2 | `007`–`008` | Single-word name and uppercase name adjacent to guardian (`S/O:`) line |
| `tilted` | 3 | `009`–`011` | `+8°` tilt, `-12°` tilt, and `-6°` tilt + downscaling |
| `noisy` | 3 | `012`–`014` | Additive Gaussian noise, salt-and-pepper speckle, diagonal shadow gradient |
| `ocr_failure` | 2 | `015`–`016` | Severe Gaussian blur (`radius=6.5`) and occluded middle digits (abstention/failure handling) |
| `invalid_identifier` | 4 | `017`–`020` | Single-digit Verhoeff error, adjacent transposition error, 11-digit ID, masked `XXXX` ID |
| `duplicate_entity` | 2 | `021`–`022` | Two distinct renders sharing `ENT_SYNTH_DUPLICATE_99` for leakage-free group splits |

---

## Regenerating the Synthetic Fixtures

### Runtime & Dependencies
- **Target Python:** Python `3.12.10`
- **Generator dependencies:** `Pillow` (`>=10.0`) and `NumPy` (`>=1.26`)

### Command
From the repository root:

```powershell
python scripts/generate_synthetic_dataset.py --output-dir data/synthetic --seed 42
```

Using a specific Python 3.12.10 interpreter:

```powershell
"$env:USERPROFILE\.pyenv\pyenv-win\versions\3.12.10\python.exe" scripts/generate_synthetic_dataset.py --output-dir data/synthetic --seed 42
```

With `--seed 42`, output images, `ground_truth.csv`, and `manifest.json` are generated deterministically.
