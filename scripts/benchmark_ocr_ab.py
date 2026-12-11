"""Reproducible A/B benchmark comparing Tesseract OCR vs. RapidOCR (PP-OCRv5 ONNX).

Runs each OCR engine in an isolated worker subprocess so peak process RAM (RSS)
and model load times are measured cleanly per engine. Keeps OCR text quality
strictly separate from downstream field extraction accuracy, and never logs or
persists any extracted personal information.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from ctypes import wintypes
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import DEFAULT_CONFIG
from src.ocr.experimental_rapidocr import RapidOcrAdapter, RapidOcrConfig
from src.ocr.experimental_runner import run_with_ocr_engine
from src.ocr.interface import OcrEngine, TesseractOcrAdapter

LOCAL_SAMPLE_FILES = (
    "a001.jpg",
    "a004.jpg",
    "a010.jpg",
    "a023.jpg",
    "a034.jpg",
    "a045.jpg",
    "a086.jpg",
    "a137.jpg",
)


def get_peak_rss_mb() -> float:
    """Return peak process memory (working set / RSS) in MiB."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        proc = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
        return 0.0

    import resource  # pragma: no cover - non-Windows fallback

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(usage / divisor, 2)


def _normalize_for_match(field: str, value: str) -> str:
    val = (value or "").strip().lower()
    if field == "dob":
        return val.replace("-", "/")
    if field == "aadhaar":
        return re.sub(r"[\s-]+", "", val)
    return re.sub(r"\s+", " ", val)


def _best_ocr_similarity(ocr_texts: list[str], target: str, field: str) -> tuple[bool, float]:
    """Measure whether raw OCR text captured the target string (separate from field extractors)."""
    if not target or not ocr_texts:
        return False, 0.0

    norm_target = _normalize_for_match(field, target)
    joined = " ".join(ocr_texts)
    norm_joined = _normalize_for_match(field, joined)
    if norm_target and norm_target in norm_joined:
        return True, 1.0

    if field == "aadhaar":
        digits_joined = re.sub(r"\D", "", joined)
        digits_target = re.sub(r"\D", "", target)
        if digits_target and digits_target in digits_joined:
            return True, 1.0

    best = 0.0
    for line in ocr_texts:
        norm_line = _normalize_for_match(field, line)
        if not norm_line:
            continue
        if norm_target in norm_line:
            return True, 1.0
        ratio = SequenceMatcher(None, norm_target, norm_line).ratio()
        if ratio > best:
            best = ratio
        # Also slide window if line has extra labels (e.g., "DOB: 14/05/1992").
        if len(norm_line) > len(norm_target) and len(norm_target) >= 4:
            for start in range(0, len(norm_line) - len(norm_target) + 1):
                sub = norm_line[start : start + len(norm_target)]
                r2 = SequenceMatcher(None, norm_target, sub).ratio()
                if r2 > best:
                    best = r2
    return best >= 0.999, round(best, 4)


def _build_engine(engine_key: str) -> OcrEngine:
    if engine_key == "tesseract":
        return TesseractOcrAdapter(DEFAULT_CONFIG)
    if engine_key == "rapidocr_ppocrv5_en":
        return RapidOcrAdapter(RapidOcrConfig(rec_lang="en"))
    if engine_key == "rapidocr_ppocrv5_devanagari":
        return RapidOcrAdapter(RapidOcrConfig(rec_lang="devanagari"))
    raise ValueError(f"Unknown engine_key: {engine_key}")


def _evaluate_dataset(
    engine: OcrEngine,
    rows: list[dict[str, str]],
    images_dir: Path,
    include_per_doc_ids: bool,
) -> dict[str, Any]:
    latencies: list[float] = []
    line_counts: list[int] = []
    line_confs: list[float] = []
    raw_confs: list[float] = []

    fields = ("name", "dob", "gender", "aadhaar")
    ocr_hits = {f: 0 for f in fields}
    ocr_sims: dict[str, list[float]] = {f: [] for f in fields}
    ocr_denominators = {f: 0 for f in fields}

    exact_all = {f: 0 for f in fields}
    exact_extractable = {f: 0 for f in fields}
    extractable_docs = 0
    extractable_doc_4of4 = 0
    guardrail_docs = 0
    guardrail_aadhaar_safe = 0

    status_counts = {
        f: {"extracted": 0, "abstained": 0, "not_found": 0, "rejected_checksum": 0}
        for f in fields
    }
    doc_status_counts: dict[str, int] = {}
    manual_review_count = 0
    per_doc_non_pii: list[dict[str, Any]] = []

    for row in rows:
        img_path = images_dir / row["filename"]
        t0 = time.perf_counter()
        out = run_with_ocr_engine(img_path, engine=engine, config=DEFAULT_CONFIG)
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        res = out.extraction
        doc_status_counts[res.status] = doc_status_counts.get(res.status, 0) + 1
        if res.needs_manual_review:
            manual_review_count += 1

        ocr_texts = [ln.text for ln in out.ocr_lines]
        line_counts.append(len(out.ocr_lines))
        line_confs.extend(ln.mean_conf for ln in out.ocr_lines)
        raw_confs.extend(getattr(engine, "last_raw_confidences", []) or [])

        category = row.get("category", "real")
        is_extractable = category not in ("ocr_failure", "invalid_identifier")
        if is_extractable:
            extractable_docs += 1
        else:
            guardrail_docs += 1

        all_4_ok = True
        doc_field_summary: dict[str, Any] = {}

        for f in fields:
            gt_val = row.get(f, "")
            fld = res.fields[f]
            st_key = fld.status if fld.status in status_counts[f] else "abstained"
            status_counts[f][st_key] += 1

            if gt_val and gt_val not in ("-", "xxxxxxxx3513"):
                ocr_denominators[f] += 1
                hit, sim = _best_ocr_similarity(ocr_texts, gt_val, f)
                if hit:
                    ocr_hits[f] += 1
                ocr_sims[f].append(sim)

            got_norm = _normalize_for_match(f, fld.value or "")
            exp_norm = _normalize_for_match(f, gt_val)
            matched = bool(fld.value) and (got_norm == exp_norm)
            if matched:
                exact_all[f] += 1
                if is_extractable:
                    exact_extractable[f] += 1
            elif is_extractable:
                all_4_ok = False

            doc_field_summary[f] = {
                "status": fld.status,
                "confidence": fld.confidence,
                "matched": matched,
                "verhoeff_valid": fld.verhoeff_valid,
            }

        if is_extractable and all_4_ok:
            extractable_doc_4of4 += 1
        if not is_extractable and res.fields["aadhaar"].value is None:
            guardrail_aadhaar_safe += 1

        if include_per_doc_ids:
            per_doc_non_pii.append(
                {
                    "filename": row["filename"],
                    "category": category,
                    "scenario": row.get("scenario", ""),
                    "doc_status": res.status,
                    "needs_manual_review": res.needs_manual_review,
                    "latency_sec": round(elapsed, 4),
                    "ocr_lines": len(out.ocr_lines),
                    "fields": doc_field_summary,
                }
            )

    n_docs = len(rows)
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1)))) if sorted_lat else 0

    summary: dict[str, Any] = {
        "documents": n_docs,
        "extractable_documents": extractable_docs,
        "guardrail_documents": guardrail_docs,
        "ocr_quality": {
            "avg_lines_detected": round(statistics.mean(line_counts), 2) if line_counts else 0.0,
            "mean_line_conf_0_100": round(statistics.mean(line_confs), 2) if line_confs else 0.0,
            "mean_raw_conf": round(statistics.mean(raw_confs), 4) if raw_confs else 0.0,
            "raw_literal_hit_rate": {
                f: round(ocr_hits[f] / ocr_denominators[f], 4) if ocr_denominators[f] else 0.0
                for f in fields
            },
            "mean_char_similarity": {
                f: round(statistics.mean(ocr_sims[f]), 4) if ocr_sims[f] else 0.0
                for f in fields
            },
        },
        "downstream_extraction": {
            "exact_match_counts_all": exact_all,
            "exact_match_rate_all": {
                f: round(exact_all[f] / n_docs, 4) if n_docs else 0.0 for f in fields
            },
            "exact_match_counts_extractable": exact_extractable,
            "exact_match_rate_extractable": {
                f: round(exact_extractable[f] / extractable_docs, 4) if extractable_docs else 0.0
                for f in fields
            },
            "extractable_doc_4of4_exact": extractable_doc_4of4,
            "extractable_doc_4of4_rate": (
                round(extractable_doc_4of4 / extractable_docs, 4) if extractable_docs else 0.0
            ),
            "guardrail_safe_aadhaar_rejection_count": guardrail_aadhaar_safe,
            "guardrail_safe_aadhaar_rejection_rate": (
                round(guardrail_aadhaar_safe / guardrail_docs, 4) if guardrail_docs else 0.0
            ),
        },
        "abstention_and_review": {
            "doc_status_counts": doc_status_counts,
            "field_status_counts": status_counts,
            "needs_manual_review_count": manual_review_count,
            "needs_manual_review_rate": round(manual_review_count / n_docs, 4) if n_docs else 0.0,
        },
        "performance": {
            "total_inference_sec": round(sum(latencies), 3),
            "avg_latency_sec": round(statistics.mean(latencies), 4) if latencies else 0.0,
            "median_latency_sec": round(statistics.median(latencies), 4) if latencies else 0.0,
            "p95_latency_sec": round(sorted_lat[p95_idx], 4) if sorted_lat else 0.0,
        },
    }
    if include_per_doc_ids:
        summary["per_document"] = per_doc_non_pii
    return summary


def run_worker(engine_key: str, include_local_sample: bool) -> dict[str, Any]:
    engine = _build_engine(engine_key)
    load_sec = engine.load()

    with open("data/synthetic/ground_truth.csv", "r", encoding="utf-8") as f:
        synth_rows = list(csv.DictReader(f))

    synth_metrics = _evaluate_dataset(
        engine=engine,
        rows=synth_rows,
        images_dir=Path("data/synthetic/images"),
        include_per_doc_ids=True,
    )

    local_metrics: dict[str, Any] | None = None
    if include_local_sample and Path("Aadhar autofulfill.csv").exists() and Path("aadhar").exists():
        gt_map: dict[str, dict[str, str]] = {}
        with open("Aadhar autofulfill.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gt_map[r["filename"]] = r
        sample_rows = [gt_map[fn] for fn in LOCAL_SAMPLE_FILES if fn in gt_map and (Path("aadhar") / fn).exists()]
        if sample_rows:
            local_metrics = _evaluate_dataset(
                engine=engine,
                rows=sample_rows,
                images_dir=Path("aadhar"),
                include_per_doc_ids=False,  # Never store real filenames/PII in outputs.
            )

    meta = engine.model_metadata() if hasattr(engine, "model_metadata") else {"backend": "tesseract_cli"}
    return {
        "engine_key": engine_key,
        "engine_name": engine.name,
        "confidence_scale": engine.confidence_scale,
        "metadata": meta,
        "model_load_time_sec": round(load_sec, 4),
        "peak_process_ram_mb": get_peak_rss_mb(),
        "peak_vram_mb": 0.0,
        "gpu_tested": False,
        "synthetic_22": synth_metrics,
        "local_sample_8_aggregate": local_metrics,
    }


def _pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# OCR Engine A/B Benchmark Report",
        "",
        f"- **Python:** `{report['environment']['python']}` | **Platform:** `{report['environment']['platform']}`",
        f"- **Packages:** `pytesseract=={report['environment']['versions'].get('pytesseract')}`, "
        f"`rapidocr=={report['environment']['versions'].get('rapidocr')}`, "
        f"`onnxruntime=={report['environment']['versions'].get('onnxruntime')}`, "
        f"`opencv-python-headless=={report['environment']['versions'].get('opencv_python_headless')}`",
        "- **Extraction Rules:** Unchanged across all runs (`src.preprocessing` + `src.extraction` + Verhoeff + confidence abstention).",
        "",
        "## 1. Synthetic Suite (22 Fixtures — `16` Extractable + `6` Guardrail/Failure)",
        "",
        "### 1A. OCR Text Quality (Pre-Extractor Raw OCR Lines)",
        "",
        "| Engine | Avg Lines | Mean Conf (0-100) | Name Raw Hit | DOB Raw Hit | Gender Raw Hit | Aadhaar Raw Hit | Mean Char Sim (Name/DOB/Aadhaar) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for eng in report["engines"]:
        oq = eng["synthetic_22"]["ocr_quality"]
        hr = oq["raw_literal_hit_rate"]
        cs = oq["mean_char_similarity"]
        lines.append(
            f"| `{eng['engine_key']}` | {oq['avg_lines_detected']} | {oq['mean_line_conf_0_100']} | "
            f"{_pct(hr['name'])} | {_pct(hr['dob'])} | {_pct(hr['gender'])} | {_pct(hr['aadhaar'])} | "
            f"{cs['name']:.3f} / {cs['dob']:.3f} / {cs['aadhaar']:.3f} |"
        )

    lines.extend([
        "",
        "### 1B. Downstream Extraction Accuracy & Guardrails",
        "",
        "| Engine | Extractable 4/4 Exact (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar Valid (n=16) | Guardrail Rejection (n=6) | Manual Review Rate (n=22) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for eng in report["engines"]:
        de = eng["synthetic_22"]["downstream_extraction"]
        er = de["exact_match_rate_extractable"]
        ar = eng["synthetic_22"]["abstention_and_review"]
        lines.append(
            f"| `{eng['engine_key']}` | {de['extractable_doc_4of4_exact']}/16 ({_pct(de['extractable_doc_4of4_rate'])}) | "
            f"{_pct(er['name'])} | {_pct(er['dob'])} | {_pct(er['gender'])} | {_pct(er['aadhaar'])} | "
            f"{de['guardrail_safe_aadhaar_rejection_count']}/6 ({_pct(de['guardrail_safe_aadhaar_rejection_rate'])}) | "
            f"{_pct(ar['needs_manual_review_rate'])} |"
        )

    lines.extend([
        "",
        "### 1C. Speed, Load Time & Memory Footprint (Isolated Subprocesses, CPU)",
        "",
        "| Engine | Load Time (s) | Avg Latency (s) | Median Latency (s) | P95 Latency (s) | Peak Process RAM (MiB) | Peak VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for eng in report["engines"]:
        pf = eng["synthetic_22"]["performance"]
        lines.append(
            f"| `{eng['engine_key']}` | {eng['model_load_time_sec']} | {pf['avg_latency_sec']} | "
            f"{pf['median_latency_sec']} | {pf['p95_latency_sec']} | {eng['peak_process_ram_mb']} | "
            f"{eng['peak_vram_mb']} (CPU) |"
        )

    if any(e.get("local_sample_8_aggregate") for e in report["engines"]):
        lines.extend([
            "",
            "## 2. Anonymized Local Sample (n=8 Aggregate Metrics Only — Zero PII Logged)",
            "",
            "| Engine | Name Exact | DOB Exact | Gender Exact | Aadhaar Exact | Mean Conf | Avg Latency (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for eng in report["engines"]:
            loc = eng.get("local_sample_8_aggregate")
            if not loc:
                continue
            ec = loc["downstream_extraction"]["exact_match_counts_all"]
            n_loc = loc["documents"]
            lines.append(
                f"| `{eng['engine_key']}` | {ec['name']}/{n_loc} | {ec['dob']}/{n_loc} | "
                f"{ec['gender']}/{n_loc} | {ec['aadhaar']}/{n_loc} | "
                f"{loc['ocr_quality']['mean_line_conf_0_100']} | {loc['performance']['avg_latency_sec']} |"
            )

    lines.append("")
    return "\n".join(lines)


def _package_versions() -> dict[str, str]:
    import importlib.metadata

    out: dict[str, str] = {}
    for pkg, key in [
        ("pytesseract", "pytesseract"),
        ("rapidocr", "rapidocr"),
        ("onnxruntime", "onnxruntime"),
        ("opencv-python-headless", "opencv_python_headless"),
        ("Pillow", "pillow"),
        ("numpy", "numpy"),
    ]:
        try:
            out[key] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[key] = "not_installed"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated A/B OCR benchmark.")
    parser.add_argument("--worker", type=str, default=None, help="Internal worker mode for single engine.")
    parser.add_argument("--include-local-sample", action="store_true", help="Include anonymized 8-card local sample aggregate.")
    parser.add_argument("--json-out", type=Path, default=Path("reports/ocr_ab_benchmark.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/ocr_ab_benchmark.md"))
    args = parser.parse_args()

    if args.worker:
        payload = run_worker(args.worker, include_local_sample=args.include_local_sample)
        print(json.dumps(payload))
        return

    engine_keys = ["tesseract", "rapidocr_ppocrv5_en", "rapidocr_ppocrv5_devanagari"]
    engine_results: list[dict[str, Any]] = []
    for key in engine_keys:
        cmd = [sys.executable, str(Path(__file__)), "--worker", key]
        if args.include_local_sample:
            cmd.append("--include-local-sample")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker {key} failed (exit={proc.returncode}):\n{proc.stderr or proc.stdout}"
            )
        last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
        engine_results.append(json.loads(last_line))

    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": _package_versions(),
        },
        "engines": engine_results,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.md_out.write_text(render_markdown_report(report), encoding="utf-8")
    print(f"Benchmark complete -> {args.json_out} and {args.md_out}")


if __name__ == "__main__":
    main()
