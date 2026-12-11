# Document AI & Semantic Information Extraction — Technical Research & Feasibility Assessment

**Target Evolution:** Evolve `Python-Aadhar-Extractor` from a single-document Aadhaar pipeline into a privacy-preserving, local-first, general-purpose document information extraction service outputting unified semantic fields (`person.*`, `identity.*`, `education.*`, `employment.*`).

**Target Runtime Constraints:** Windows 11, 8 GB system RAM, NVIDIA RTX 2050 (4 GB VRAM), Intel integrated graphics, Python 3.12, FastAPI, and Docker.

---

## 1. Executive Summary

No single off-the-shelf end-to-end model simultaneously satisfies all four constraints of this project: (1) commercial-safe open-source licensing, (2) zero-shot generalization across identity cards, resumes, and multi-layout documents without per-schema fine-tuning, (3) English + Indian script support, and (4) reliable execution inside **8 GB system RAM / 4 GB VRAM** under Windows 11 + Docker.

Key findings from this assessment:

1. **LayoutLMv3** (`microsoft/unilm`) is accurate on fixed fine-tuned English benchmarks (`FUNSD`, `CORD`) but is unsuitable as a universal commercial backbone due to **CC BY-NC-SA 4.0** non-commercial encumbrance on official project/model artifacts, English-only pretraining, and mandatory task-specific fine-tuning per label schema.
2. **Donut** (`clovaai/donut`, MIT) removes the OCR dependency and fits in 4 GB VRAM, but its pretraining covers only EN/ZH/JA/KO (`SynthDoG` — no Indian scripts), requires task-specific fine-tuning for every target schema, and lacks token-level OCR bounding boxes and per-field confidence grounding (creating silent hallucination risks on IDs and dates).
3. **PP-ChatOCRv4** (`PaddleOCR 3.x`, Apache-2.0) pairs local `PP-OCRv5` / `PP-StructureV3` perception with an LLM/MLLM. While conceptually aligned, its full local VLM stack (`PP-DocBee-2B/3B/7B`) exceeds 4 GB VRAM at FP16 (`6–16 GB` VRAM), and its default workflow assumes external LLM endpoints unless explicitly rewired to a sub-2B local model.
4. **Decoupled Two-Stage Pipeline Wins on Feasibility:** Separating **Perception** (**PaddleOCR 3.x / `PP-OCRv5`**, deployable via native Paddle or lightweight **RapidOCR ONNX Runtime**, Apache-2.0) from **Semantic Mapping** (our existing deterministic regex/Verhoeff guardrails + a compact zero-shot extractor such as **GLiNER v2.1**, Apache-2.0, or **NuExtract-1.5-tiny**, 0.5B MIT) fits comfortably within **8 GB RAM / 4 GB VRAM**, supports English + Devanagari/Indic scripts, preserves token-level confidence for manual-review routing, and maps cleanly into our existing FastAPI architecture.

**Primary Recommendation:** Benchmark **`PaddleOCR 3.x (PP-OCRv5 via RapidOCR ONNX or PaddleInference)` + `Deterministic Validators (Verhoeff / PAN / Passport / Date)` + `GLiNER v2.1 (gliner_medium-v2.1 / gliner_multi-v2.1)`** first, followed by a controlled ablation replacing or augmenting `GLiNER` with **`NuExtract-1.5-tiny` (0.5B, MIT)** for multi-line/nested JSON fields (addresses, employment history).

---

## 2. Candidate Model Comparison

| Candidate | Architecture & Tasks | Pretrained Checkpoints | Languages (EN & Indic) | Fine-Tuning Needed? | Size & Memory Footprint | Local CPU / 4 GB VRAM Fit | License |
|---|---|---|---|---|---|---|---|
| **PaddleOCR 3.x (`PP-OCRv5` + `PP-StructureV3`)** | Modular 2-stage OCR (`PP-OCRv5` det + rec) + multi-model layout/table/formula parsing (`PP-StructureV3`) | `PP-OCRv5` mobile/server; `devanagari_PP-OCRv5_mobile_rec`, `ta`/`te_PP-OCRv3_mobile_rec`, `PP-DocLayout-plus`, `PP-TableMagic` | 100+ languages incl. English, Devanagari (Hindi/Marathi/Nepali), Tamil, Telugu | **No** for OCR/layout; **Yes** (or downstream extractor) for custom KIE fields | `PP-OCRv5` core ~5M params (~70 MB); Indic rec ~8 MB; full `PP-StructureV3` FP16 ~3.5–6 GB VRAM | **`PP-OCRv5`:** Excellent CPU & <1.6 GB VRAM<br>**Full `PP-StructureV3`:** Tight on 4 GB VRAM / 8 GB RAM | **Apache-2.0** |
| **PP-ChatOCRv4** | Hybrid perception (`PP-OCRv5`/`PP-StructureV3`) + vector retrieval + LLM/MLLM (`ERNIE` API or `PP-DocBee` / `PaddleOCR-VL`) | PaddleX pipeline configs; `PP-DocBee-2B/3B/7B`; `PaddleOCR-VL-0.9B` | Follows underlying OCR (`eng`, `devanagari`, etc.) + LLM languages | **No** (zero-shot prompt/key schema) | OCR ~1.2–1.6 GB + `PaddleOCR-VL-0.9B` ~2.1–3.3 GB FP16 (4–5 GB w/ context); `PP-DocBee-2B/3B` ~6–8 GB FP16 | **Cloud LLM:** Disallowed by privacy<br>**Full Local VLM:** Exceeds 4 GB VRAM / 8 GB RAM unless heavily quantized | **Apache-2.0** (code/local weights; external APIs governed by ToS) |
| **LayoutLMv3** | Unified multimodal Transformer (text + linear-projected image patches + 2D bbox; MLM/MIM/WPA) | `microsoft/layoutlmv3-base` (~110M–133M), `layoutlmv3-large` (~357M–368M) | **English-only** (IIT-CDIP); multilingual requires `LayoutXLM` | **Yes** — requires labeled bbox fine-tuning per target schema | Base ~110M–133M (~500 MB FP32); Large ~368M (~1.4 GB FP32) | Fits CPU & 4 GB VRAM easily for inference; requires external OCR | **CC BY-NC-SA 4.0** (official `unilm` artifacts; code has MIT files — **commercial risk**) |
| **Donut** | OCR-free Swin Transformer encoder + mBART autoregressive decoder (image → JSON/text) | `naver-clova-ix/donut-base`, `donut-base-finetuned-cord-v2`, `donut-base-finetuned-docvqa` | **EN, ZH, JA, KO** (`SynthDoG`); **no Indian scripts** | **Yes** — `donut-base` only reads text; every schema needs fine-tuning | ~110M–200M class (~800 MB FP32; ~1–1.5 GB VRAM at 1280×960) | Fits 4 GB VRAM; slow on CPU due to autoregressive decoding at high resolution | **MIT** |
| **RapidOCR** *(Alternative)* | ONNXRuntime / OpenVINO port of PaddleOCR (`PP-OCRv3/v4/v5`) det + cls + rec | Pre-converted ONNX models for EN, multilingual, Devanagari | English + Indic scripts supported by PaddleOCR ONNX models | **No** (OCR + bboxes + confidences only) | ~15–70 MB total on disk; ~300–600 MB RAM | **Ideal** on Windows 11 CPU & Docker (no heavy PaddlePaddle runtime) | **Apache-2.0** |
| **GLiNER v2.1** *(Alternative)* | Bidirectional encoder (DeBERTa-v3) zero-shot span NER over OCR text | `urchade/gliner_small-v2.1` (~166M), `gliner_medium-v2.1` (~209M), `gliner_multi-v2.1` (~209M), `gliner_large-v2.1` (~459M) | English (`small`/`medium`/`large`) & Multilingual (`multi-v2.1`, DeBERTa-m) | **No** (zero-shot arbitrary labels; optional fine-tuning boosts domain recall) | 166M–459M params (~0.7–1.8 GB RAM/VRAM FP32; ~350–900 MB INT8/ONNX) | **Ideal** on CPU & 4 GB VRAM; non-hallucinatory span extraction | **Apache-2.0** (v2 / v2.1+) |
| **NuExtract-1.5-tiny** *(Alternative)* | Fine-tuned `Qwen2.5-0.5B` causal LM for zero-shot text-to-JSON template extraction | `numind/NuExtract-1.5-tiny` (0.5B); larger `NuExtract-v1.5` (3.8B Phi-3.5) | English-strong + multilingual Qwen2.5 base | **No** (zero-shot JSON template) | **0.5B:** ~1–2 GB VRAM/RAM (FP16/GGUF)<br>**3.8B:** ~8–16 GB FP16 | **0.5B tiny:** Fits 4 GB VRAM & 8 GB RAM CPU (`GGUF`)<br>**3.8B:** Too heavy | **MIT** |
| **Granite-Docling / SmolDocling** *(Alternative)* | Compact VLM (~256M–258M `SmolDocling` → `Granite-Docling`) producing DocTags markup | `ds4sd/SmolDocling-256M-preview`, `ibm-granite/granite-docling-258M` (plus 2B variants) | Primarily English/Latin layout conversion | **Yes** for KIE (outputs layout/DocTags, not semantic JSON fields) | ~256M–258M (~1–2 GB VRAM); 2B variant (~5.4–7 GB FP16) | 258M fits 4 GB VRAM, but does not directly extract semantic `person.*` / `employment.*` JSON | **Apache-2.0** |
| **Qwen2-VL-2B-Instruct** *(Alternative)* | Native-resolution ViT + Qwen2 2B multimodal LLM for end-to-end visual KIE/VQA | `Qwen/Qwen2-VL-2B-Instruct` (2.2B); `NuExtract-2.0-2B` | Strong English + multilingual | **No** (promptable JSON), optional LoRA | FP16 ~5 GB VRAM; INT4/GGUF ~2–3 GB VRAM | **Borderline** on 4 GB VRAM + 8 GB RAM (high-res images spike KV cache) | **Apache-2.0** *(Note: `Qwen2.5-VL-3B-Instruct` uses Qwen Research License)* |

---

## 3. Official Repositories & Research Papers

| Project / Model | Official Repository | Primary Paper / Technical Report |
|---|---|---|
| **PaddleOCR 3.x / PP-OCRv5 / PP-StructureV3 / PP-ChatOCRv4** | `https://github.com/PaddlePaddle/PaddleOCR` | *PP-OCRv5: A Specialized 5M-Parameter Model Rivaling Billion-Parameter Vision-Language Models on OCR Tasks* (arXiv, 2025) & PaddleOCR 3.0 Technical Report |
| **LayoutLMv3** | `https://github.com/microsoft/unilm/tree/master/layoutlmv3` | Huang et al., *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking*, ACM MM 2022 (`arXiv:2204.08387`) |
| **Donut** | `https://github.com/clovaai/donut` | Kim et al., *OCR-free Document Understanding Transformer*, ECCV 2022 (`arXiv:2111.15664`) |
| **RapidOCR** | `https://github.com/RapidAI/RapidOCR` | Production ONNX/OpenVINO inference runtime for PaddleOCR models |
| **GLiNER** | `https://github.com/urchade/GLiNER` | Zaratiana et al., *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer*, NAACL 2024 (`arXiv:2311.08526`) |
| **NuExtract** | `https://huggingface.co/numind/NuExtract-1.5-tiny` | NuMind structured JSON extraction fine-tunes (`Qwen2.5-0.5B` / `Phi-3.5`) |
| **Docling / SmolDocling** | `https://github.com/docling-project/docling` | Nassar et al. / IBM Research, *Docling Technical Report* (`arXiv:2408.09869`) & `SmolDocling-256M` |
| **Qwen2-VL-2B-Instruct** | `https://github.com/QwenLM/Qwen2.5-VL` (`Qwen/Qwen2-VL-2B-Instruct`) | Wang et al., *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution* (`arXiv:2409.12191`) |

---

## 4. Model & Checkpoint Licence Analysis

License hygiene is a hard gate for a deployment-ready product:

- **Fully Commercial-Safe (Apache-2.0 / MIT):**
  - **PaddleOCR 3.x (`PP-OCRv5`, `PP-StructureV3`, `PP-ChatOCRv4` local components):** **Apache-2.0** for code and local pretrained weights. *(Caution: connecting PP-ChatOCR to hosted ERNIE or third-party APIs violates both our offline-privacy boundary and introduces external API terms.)*
  - **RapidOCR:** **Apache-2.0** code and converted PaddleOCR ONNX weights.
  - **Donut (`clovaai/donut`):** **MIT** code and checkpoints (`donut-base`, `donut-base-finetuned-cord-v2`).
  - **GLiNER v2 / v2.1 (`urchade/gliner_*-v2.1`):** **Apache-2.0**. *(Important: earlier GLiNER v0/v1 weights carried `CC-BY-NC-4.0`; pin strictly to `>=v2.1` checkpoints.)*
  - **NuExtract-1.5-tiny & NuExtract-v1.5:** **MIT**.
  - **Docling (MIT) & SmolDocling / Granite-Docling (Apache-2.0).**
  - **Qwen2-VL-2B-Instruct:** **Apache-2.0**.
- **Restricted / Legally Encumbered (Avoid for Commercial Production):**
  - **LayoutLMv3 (`microsoft/unilm/layoutlmv3`):** While some Python scripts in `unilm` carry MIT headers, Microsoft's official `layoutlmv3` documentation/repository marks the project and pretrained weights under **CC BY-NC-SA 4.0** (Non-Commercial + ShareAlike). Similarly, **LayoutXLM** is explicitly **CC BY-NC-SA 4.0**.
  - **Qwen2.5-VL-3B-Instruct:** Distributed under the **Qwen Research License Agreement** (restrictive commercial terms compared to Apache-2.0). Use `Qwen2-VL-2B-Instruct` (Apache-2.0) instead if a Qwen VLM is tested.

---

## 5. Public Benchmark Comparison (With Dataset Context)

> **Methodological Warning:** Scores across different benchmarks (`FUNSD`, `CORD`, `DocVQA`, `OmniDocBench`, `CrossNER`) measure fundamentally different tasks, metrics, and languages and **must not be compared directly against each other**.

| Model | Dataset | Task & Metric | Published Result | Crucial Context / Caveats |
|---|---|---|---|---|
| **PP-OCRv5** | **OmniDocBench** (Text Recognition) | Normalized Edit Distance (`ALL avg`, lower is better) | **0.067** | Measures OCR transcription fidelity across structured docs/tables, **not** semantic KIE. |
| **Devanagari PP-OCRv3 / v5** | PaddleOCR internal Indic validation sets | Strict line-level accuracy | `96.44%` (v3 mobile) / `84.96%` (v5 mobile, stricter eval) | Line fails if any single character/matra is wrong; real-card Devanagari stress tests show conjunct/matra degradation on noisy photos. |
| **Telugu / Tamil PP-OCRv3** | PaddleOCR internal Indic validation sets | Strict line-level accuracy | `95.88%` (Telugu) / `76.83%` (Tamil) | Lightweight ~8 MB mobile recognizers; no domain fine-tuning for ID cards. |
| **PP-StructureV3** | **OmniDocBench** | Composite parsing / Text / Formula (CDM) / Table (TEDS) | **86.73** overall (`85.79` text, `81.68` CDM, `89.48` TEDS) | Evaluates layout/table/Markdown recovery, not open-schema `person.*`/`employment.*` extraction. |
| **LayoutLMv3 (Base / Large)** | **FUNSD** | Entity labeling F1 (4 noisy English form classes) | **90.29** (Base) / **92.08** (Large) | Requires supervised fine-tuning on FUNSD train split + external OCR boxes. |
| **LayoutLMv3 (Base / Large)** | **CORD** | Receipt entity F1 | **96.56** (Base) / **97.46** (Large) | Supervised fine-tuning on CORD train split + external OCR boxes. |
| **Donut** | **CORD** (v1/v2) | End-to-end OCR-free receipt parsing accuracy / F1 | **84.1** (paper Table 1) / **~90.9** (`cord-v2` config) | Requires supervised fine-tuning on CORD; zero-shot on unseen schemas is not supported. |
| **Donut** | **DocVQA** | Extractive visual QA (`ANLS`) | **67.5** | Fine-tuned on DocVQA train set; trails modern VLMs and OCR+LLM pipelines on open-ended docs. |
| **GLiNER-L (v2/v1 paper)** | **Out-of-Domain NER** (CrossNER + MIT Movie/Restaurant) | Zero-shot entity F1 across 7 unseen domains | **60.9** avg F1 (vs. ChatGPT 47.5, UniNER-13B 55.6) | Text-only span NER; depends completely on clean reading-order OCR text upstream. |

**Key Takeaway:** High F1 on `FUNSD` (`92.08`) or `CORD` (`97.46`) only proves strong supervised memorization of a fixed schema after fine-tuning—it does **not** demonstrate zero-shot generalization to Indian ID cards, educational certificates, or multi-page resumes.

---

## 6. Hardware & Local Deployment Feasibility

**Target Machine:** Windows 11, **8 GB system RAM**, **NVIDIA RTX 2050 (4 GB VRAM)**, Intel iGPU, Python 3.12, FastAPI, Docker.

### Memory Budget Reality Check
On Windows 11, the OS alone consumes **~2.5–3.5 GB** of the 8 GB system RAM; running **Docker Desktop (WSL2 Linux VM)** reserves another **~1.5–2.5 GB RAM** by default unless capped in `.wslconfig`. That leaves only **~2.5–4.0 GB of free system RAM** (inside Docker) and **4.0 GB GPU VRAM** (host GPU passthrough) for the application!

| Pipeline / Model Stack | Disk / Image Size Impact | Peak RAM / VRAM | Feasibility on 8 GB RAM + 4 GB VRAM |
|---|---|---|---|
| **Current Baseline (Tesseract + OpenCV)** | Small (~500 MB Docker image) | ~150–300 MB RAM; 0 VRAM | **Proven feasible**; weak on complex multi-layout docs & Indic scripts. |
| **RapidOCR (`PP-OCRv5` ONNX) + GLiNER-medium-v2.1 (ONNX/INT8)** | ~150 MB OCR + ~400 MB GLiNER (~900 MB total Docker) | ~0.8–1.4 GB RAM (CPU) or ~1.0 GB VRAM | **Highly feasible** even inside Docker on 8 GB RAM; zero OOM risk. |
| **Full PaddlePaddle 3.0 + `PP-StructureV3` (all modules)** | Heavy (`paddlepaddle` wheel + models > 2.5 GB) | ~3.5–6.0 GB VRAM / >3 GB RAM | **Tight / risky** inside 8 GB RAM Docker + 4 GB VRAM if table+formula+seal models stay resident simultaneously. |
| **NuExtract-1.5-tiny (0.5B GGUF Q4/Q8 or FP16)** | ~350–650 MB quantized | ~1.0–1.8 GB VRAM or ~1.5 GB RAM | **Feasible** when paired with lightweight `RapidOCR` (if not running heavy Docker + WSL2 simultaneously, or run native Windows FastAPI). |
| **Qwen2-VL-2B-Instruct (4-bit) / PP-DocBee-2B+** | ~1.5–2.5 GB weights | ~2.5–4.0+ GB VRAM (spikes with high-res images) + 2–3 GB RAM | **High OOM risk** on 4 GB VRAM + 8 GB RAM when processing dense high-resolution pages (resumes/full-page e-Aadhaar). |

**Windows 11 + Python 3.12 Runtime Note:** `paddlepaddle==3.0.0` supports Python 3.12 on Windows, **but** shipping full PaddlePaddle inside a Docker container alongside `opencv-python-headless` and FastAPI bloats image size and startup memory. Using **`RapidOCR` (`rapidocr-onnxruntime`)** runs the exact `PP-OCRv4`/`PP-OCRv5` weights via ONNX Runtime with minimal RAM, clean Windows/Linux wheels, and fast cold starts.

---

## 7. Dataset Suitability Analysis

| Dataset | Size & Languages | License | What It Actually Tests | Relevance to Target Product |
|---|---|---|---|---|
| **FUNSD** | 199 scanned noisy forms (149 train / 50 test), English | **Non-commercial / research only** | 4-class structural form labeling (`header`, `question`, `answer`, `other`) & linking | **Low–Moderate.** Tests noisy scan layout grouping, not identity/education/employment semantics; license bars commercial training. |
| **CORD** | ~1,000 annotated receipts (of 11k+), Indonesian/English | **CC BY 4.0** | Dense line-item & total key-value parsing on POS receipts | **Low.** Useful only as a sanity benchmark for tabular/line-item extraction, unrelated to IDs/resumes. |
| **SROIE** | 1,000 scanned receipts (~626 train / 347 test), English | **CC BY 4.0** | 4-field receipt extraction (`company`, `date`, `address`, `total`) | **Low–Moderate.** Good proxy for clean `address`/`date` extraction on noisy scans, narrow domain. |
| **XFUND** | 1,440 forms (199 per language across 7 languages: ZH, JA, ES, FR, IT, DE, PT) | **CC BY-NC-SA 4.0** | Multilingual form QA/linking | **Low.** **Zero Indian languages** and non-commercial license. |
| **MIDV-500 / MIDV-2020** | MIDV-500: 500 video clips (50 ID types); MIDV-2020: 1,000 unique synthetic/mock IDs (`72,409` images), multilingual | **CC BY-SA 2.5** | Identity card detection, perspective/blur/lighting distortion, synthetic OCR field extraction | **High.** Directly tests camera skew, glare, blur, and ID card layouts without real PII (`MIDV-2020` uses randomized synthetic text & faces). |
| **DocILE** | Semi-structured business docs (public UCSF/inspection PDFs) | **MIT** (code/benchmark) | Key Information Localization & Line Item Recognition | **Moderate.** Good benchmark for general multi-layout document localization (`address`, dates, entity names). |
| **Kleister (NDA / Charity)** | Long multi-page legal/financial PDFs, English | **Unspecified / Academic** | Long-document KIE (`party`, `date`, `address`) across pages | **Moderate.** Relevant once we test multi-page PDFs (resumes, academic transcripts), though license is unspecified. |
| **DocVQA** | 50,000+ questions over 12,767 document images, English | **MIT / Apache-2.0** (mirrors) | Extractive reading comprehension over diverse document layouts | **Moderate–High.** Useful benchmark for testing open-ended field queries across varied document types. |
| **Mozhi (IIIT Hyderabad / NLTM)** | Large-scale printed word/line OCR across 10+ Indian languages (Hindi, Marathi, Tamil, Telugu, Bengali, etc.) | **CC BY 4.0** | Pure Indic script OCR recognition accuracy | **High (for OCR stage).** Best commercial-safe benchmark to validate Devanagari/Indic OCR quality before KIE. |
| **Resume NER (DataTurks / `yashpwr/resume-ner-training-data`)** | 220 original resumes (expanded ~22.8k synthetic/repackaged), English | Original DataTurks **unknown/NC**; HF repackages vary | Resume entities (`Name`, `College`, `Degree`, `Companies`, `Designation`, `Years of Experience`, `Email`, `Phone`) | **High (task alignment) / Medium (provenance).** Schema maps almost 1:1 to `person.*`, `education.*`, `employment.*`, but verify dataset provenance before commercial model training; safe for internal evaluation or build clean synthetic resumes. |

**Gap Identified:** No single public commercial-safe dataset combines **Indian identity documents (Aadhaar, PAN, Indian Passport, DL) + Indian resumes + educational certificates**. Therefore, extending our existing synthetic generator (`scripts/generate_synthetic_dataset.py`) to produce synthetic PAN/Passport/Resume/Certificate fixtures alongside `MIDV-2020` and `Mozhi` gives the cleanest, leak-free evaluation coverage.

---

## 8. Recommended Universal Semantic Extraction Architecture

To preserve our working FastAPI + OpenCV + Verhoeff + confidence/abstention investments while generalizing across arbitrary document types, adopt a **three-layer modular pipeline** mapping every document into a single canonical JSON envelope:

### Canonical Target Schema
```json
{
  "document_type": "identity_aadhaar | identity_pan | identity_passport | resume | education_certificate | unknown",
  "status": "success | partial | abstained | invalid_image",
  "needs_manual_review": false,
  "review_reasons": [],
  "fields": {
    "person": { "name": null, "date_of_birth": null, "gender": null, "address": null, "phone": null, "email": null },
    "identity": { "aadhaar_number": null, "pan_number": null, "passport_number": null, "driving_license_number": null },
    "education": { "institution": null, "department": null, "qualification": null },
    "employment": { "company": null, "designation": null, "experience": null }
  },
  "field_metadata": {
    "<dotted.field>": { "confidence": 0.0, "status": "extracted|abstained|rejected_checksum|not_found", "checksum_valid": null, "source": "deterministic|semantic_ner|slm" }
  }
}
```

### Three-Layer Pipeline Design
1. **Layer 1 — Preprocessing & OCR Engine (`OCREngine` abstraction, preserving `src/preprocessing/`):**
   - Keep existing OpenCV loading, EXIF normalization, blur/sharpness assessment, and skew correction.
   - Add **`PaddleOCR / RapidOCR (PP-OCRv5 ONNX)`** as a pluggable `OCREngine` implementation alongside our existing `TesseractEngine`, exposing the **same `(OcrLine, OcrToken)` interface** with bounding boxes, reading-order sorting, and per-token confidence scores.
   - Optionally use lightweight document-type classification (keyword/layout rules first, e.g., `INCOME TAX` / PAN regex vs `UIDAI` / 12-digit vs `Curriculum Vitae` / `Experience`) so only relevant schema fields are required for completeness checks.
2. **Layer 2 — Hybrid Field Extraction (Deterministic First + Zero-Shot Semantic Fallback):**
   - **High-precision structured fields (Deterministic Validators):** Extract `identity.aadhaar_number` (Verhoeff), `identity.pan_number` (`[A-Z]{5}[0-9]{4}[A-Z]`), `identity.passport_number`, `identity.driving_license_number`, `person.email`, `person.phone`, `person.date_of_birth`, and `person.gender` via deterministic regex + context anchors + checksum validation. **Never trust a generative/NER guess over a failed checksum.**
   - **Open-schema semantic fields (`person.name`, `person.address`, `education.*`, `employment.*`):** Run a lightweight zero-shot extractor (**`GLiNER v2.1`** first; optionally **`NuExtract-1.5-tiny`** for multi-line address or structured resume blocks) over the reading-order OCR lines.
3. **Layer 3 — Calibration, Guardrails & Existing FastAPI Surface:**
   - Keep **OCR confidence**, **semantic extractor score**, and **checksum validity (`verhoeff_valid`)** strictly separate in `field_metadata`.
   - Route any document with low sharpness, low OCR/semantic confidence, or checksum failure to `needs_manual_review=true` in the existing FastAPI `/extract` response and HTML upload UI.

---

## 9. Recommended Initial Pipeline to Benchmark First

### **Benchmark First: `RapidOCR (PP-OCRv5 ONNX)` + `Deterministic Validators` + `GLiNER v2.1 (gliner_medium-v2.1)`**

*(With our current `Tesseract + Deterministic` pipeline kept as the V1 baseline on the exact same test harness, and `NuExtract-1.5-tiny` 0.5B GGUF reserved as the V3 ablation if GLiNER struggles on multi-line addresses or nested resume sections.)*

### Why This Exact Pipeline First
1. **Hardware Fit:** Runs comfortably in **< 1.5 GB RAM** on CPU (or < 1.2 GB VRAM on the RTX 2050), leaving plenty of margin inside **8 GB RAM + Windows 11 + Docker**.
2. **Commercial & Privacy Safety:** Both `RapidOCR` (`PP-OCRv5` ONNX) and `GLiNER v2.1` are **Apache-2.0**, 100% offline, and require zero external API calls.
3. **Zero Fine-Tuning Cold Start:** Extracts `person.name`, `person.address`, `education.*`, and `employment.*` zero-shot while reusing our proven Verhoeff, DOB, and gender guardrails for `identity.*` fields.
4. **Non-Hallucinatory Grounding:** Unlike Donut or generative SLMs, `GLiNER` predicts exact character spans over the OCR output, allowing every extracted field to inherit its exact underlying OCR token confidence and bounding box for manual review.
5. **Direct Indic Upgrade Over Tesseract:** Replacing/augmenting Tesseract (`eng`-only locally) with `PP-OCRv5` (and its Devanagari/Indic recognition models) directly addresses the Hindi-to-ASCII OCR garbage observed on real Aadhaar cards in our earlier audit.

### Concrete Step-by-Step Benchmark Plan (No Code Changes Yet)
1. **A/B OCR Perception Only:** Benchmark `RapidOCR (PP-OCRv5)` vs. current `Tesseract` on our 22 synthetic Aadhaar fixtures + a local anonymized real-card sample + `Mozhi` Indic subset (measuring field exact-match, abstention rate, latency, and peak RAM).
2. **Add Semantic Layer (`GLiNER v2.1`):** Benchmark `PP-OCRv5 + Deterministic + GLiNER-medium-v2.1` on synthetic multi-document fixtures (Aadhaar, PAN, synthetic resumes, educational certificates) + `MIDV-2020` subset for `person.*`, `identity.*`, `education.*`, `employment.*`.
3. **Targeted Ablation (`NuExtract-1.5-tiny` 0.5B):** Only if `GLiNER v2.1` underperforms on multi-line `person.address` or paired `employment.company` / `employment.designation` attribution, benchmark `NuExtract-1.5-tiny` (quantized) on those specific sections and compare latency/RAM/accuracy.

---

## 10. Risks, Limitations & Unresolved Questions

1. **Multi-Page & Multi-Column Resumes:** `GLiNER` is a flat span-NER model; on two-column resumes or multi-job employment histories, reading-order errors from OCR can scramble which `employment.designation` belongs to which `employment.company`. Layout-aware column sorting (e.g., `PP-DocLayout-plus` or Docling's reading-order heuristic) or a 0.5B JSON extractor (`NuExtract-1.5-tiny`) may be required for nested arrays.
2. **Devanagari / Bilingual Card Accuracy:** Even `PP-OCRv5` / `PP-OCRv3` Indic models show noticeable error rates (`~85%` line accuracy on strict `devanagari_PP-OCRv5_mobile_rec` benchmarks) under blur, low resolution, or mixed English-Hindi lines. Bilingual `eng` + `devanagari` routing needs empirical benchmarking on real noisy cards rather than trusting clean validation numbers.
3. **Docker + Windows 8 GB RAM Ceiling:** Running Docker Desktop (WSL2) on an 8 GB host can leave `< 3 GB` RAM for containers. If future pipelines load a 0.5B–2B transformer alongside OCR, native Windows execution or strict `.wslconfig` memory caps + ONNX INT8 quantization will be necessary.
4. **Confidence Calibration Across Stages:** Tesseract word confidences (`0–100`), PaddleOCR line scores (`0–1`), and GLiNER span probabilities (`0–1`) are on incompatible probability scales. Manual-review thresholds must be calibrated empirically per engine rather than reusing Tesseract's `40.0` / `70.0` cutoffs.
5. **Unresolved Product Decisions Needed Before Phase 2 Implementation:**
   - Should the canonical output return **flat single values** per field (`employment.company: str`) or **lists of structured records** (multiple `education` / `employment` entries on resumes)?
   - Are **Dockerized CPU-only deployments** (where `RapidOCR` + `GLiNER` ONNX shine) the primary target, or can production assume an NVIDIA GPU?
   - What **language scope** is mandatory at launch (English + Hindi/Devanagari only, or South/other regional Indian scripts)?

---

## 11. Verified RapidOCR 3.x + PP-OCRv5 ONNX Technical Details (Implementation Pre-Check)

Inspected directly from installed `rapidocr==3.10.1` (`onnxruntime==1.32.0`) and `rapidocr/default_models.yaml`:

1. **Package & Version:** `rapidocr>=3.0.0` (`3.10.1` verified on Windows 11 Python `3.12.10` CPU) with `onnxruntime>=1.18.0` (`1.32.0`). Both packages and all PP-OCRv5 ONNX checkpoints carry **Apache-2.0** licenses.
2. **Explicit PP-OCRv5 Configuration Required:** By default, `rapidocr 3.10.1` (`config.yaml`) selects **PP-OCRv6** (`ch` small). To force **PP-OCRv5**, parameters must explicitly set `OCRVersion.PPOCRV5`, `EngineType.ONNXRUNTIME`, `Det.lang_type=LangDet.MULTI` (note: `PP-OCRv5` detection routes only `[ch, multi]`, not `en`), and `Rec.lang_type=LangRec.EN` or `LangRec.DEVANAGARI`.
3. **Verified ONNX Checkpoints & Sizes:**
   - **Detection (`Det`):** `ch_PP-OCRv5_det_mobile.onnx` (**4.60 MB**, SHA256-verified); server variant `ch_PP-OCRv5_det_server.onnx` also routed.
   - **Orientation Classification (`Cls`):** `ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx` (**0.97 MB**).
   - **English Recognition (`Rec`, `LangRec.EN`):** `en_PP-OCRv5_rec_mobile.onnx` (**7.51 MB**).
   - **Devanagari Recognition (`Rec`, `LangRec.DEVANAGARI`):** `devanagari_PP-OCRv5_rec_mobile.onnx` (**7.57 MB**) — covers Hindi, Marathi, Sanskrit, Nepali, Konkani, Bhojpuri, Maithili, Magahi, Angika, Bihari, Haryanvi, plus Latin/ASCII digits.
   - **Additional Indian Scripts in `PP-OCRv5`:** `ta_PP-OCRv5_rec_mobile.onnx` (Tamil) and `te_PP-OCRv5_rec_mobile.onnx` (Telugu).
4. **Crop Re-OCR Behavior:** On padded single-line digit crops, running `use_det=False` (`rec_only`) squashes padded margins into the 320px recognizer width and drops accuracy; running `use_det=True` (`det+rec`) preserves accurate digit detection across padded crops.
5. **CPU / Offline / Docker Feasibility:** After initial ModelScope download (~`13.08 MB` for EN pipeline, +`7.57 MB` for Devanagari), all inference runs 100% offline on CPU via `onnxruntime` without PaddlePaddle framework overhead.

