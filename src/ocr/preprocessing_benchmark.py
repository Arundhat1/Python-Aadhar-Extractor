"""Reproducible A/B benchmark runner for Aadhaar preprocessing variants (A through F + optional combined).

Runs each preprocessing variant in an isolated worker subprocess to capture
clean per-variant latency and peak memory without carry-over. Never logs or
persists extracted names, DOBs, Aadhaar numbers, or original real filenames.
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
import tracemalloc
from ctypes import wintypes
from pathlib import Path
from typing import Any

from src.config import DEFAULT_CONFIG
from src.pipeline import extract_from_path_with_variant
from src.preprocessing.variants import VARIANT_DESCRIPTIONS, available_variants

REAL_SAMPLE_FILES: tuple[tuple[str, str], ...] = (
    ("real_01", "a001.jpg"),
    ("real_02", "a004.jpg"),
    ("real_03", "a010.jpg"),
    ("real_04", "a023.jpg"),
    ("real_05", "a034.jpg"),
    ("real_06", "a045.jpg"),
    ("real_07", "a086.jpg"),
    ("real_08", "a137.jpg"),
)

FIELDS: tuple[str, ...] = ("name", "dob", "gender", "aadhaar")
DEFAULT_OUT_DIR = Path("reports/aadhaar_preprocessing_benchmark")


def get_peak_rss_mb() -> float:
    """Return peak process working set (RSS) in MiB."""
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

    import resource  # pragma: no cover

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(usage / divisor, 2)


def _normalize_value(field: str, value: str) -> str:
    val = (value or "").strip().lower()
    if field == "dob":
        return val.replace("-", "/")
    if field == "aadhaar":
        return re.sub(r"[\s-]+", "", val)
    return re.sub(r"\s+", " ", val)


def _load_synthetic_records() -> list[dict[str, Any]]:
    gt_path = Path("data/synthetic/ground_truth.csv")
    img_dir = Path("data/synthetic/images")
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing synthetic ground truth: {gt_path}")
    records: list[dict[str, Any]] = []
    with gt_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            img_p = img_dir / fn
            if not img_p.exists():
                raise FileNotFoundError(f"Missing synthetic fixture image: {img_p}")
            category = row.get("category", "clean")
            is_extractable = category not in ("ocr_failure", "invalid_identifier")
            records.append(
                {
                    "doc_id": Path(fn).stem,
                    "path": img_p,
                    "category": category,
                    "scenario": row.get("scenario", ""),
                    "is_extractable": is_extractable,
                    "targets": {fld: row.get(fld, "") for fld in FIELDS},
                }
            )
    return records


def _load_real_records() -> list[dict[str, Any]]:
    csv_path = Path("Aadhar autofulfill.csv")
    img_dir = Path("aadhar")
    missing: list[str] = []
    if not csv_path.exists():
        missing.append(str(csv_path))
    if not img_dir.exists():
        missing.append(str(img_dir))
    if missing:
        raise FileNotFoundError(f"Missing required real benchmark inputs: {', '.join(missing)}")

    gt_map: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt_map[row["filename"]] = row

    records: list[dict[str, Any]] = []
    for anon_id, filename in REAL_SAMPLE_FILES:
        img_p = img_dir / filename
        if not img_p.exists():
            missing.append(str(img_p))
        if filename not in gt_map:
            missing.append(f"CSV row for {anon_id}")
        if img_p.exists() and filename in gt_map:
            row = gt_map[filename]
            records.append(
                {
                    "doc_id": anon_id,
                    "path": img_p,
                    "category": "real_anonymized",
                    "scenario": "existing_8_card_sample",
                    "is_extractable": True,
                    "targets": {fld: row.get(fld, "") for fld in FIELDS},
                }
            )
    if missing:
        raise FileNotFoundError(f"Missing required real benchmark inputs: {', '.join(missing)}")
    return records


def _summarize_subset(doc_entries: list[dict[str, Any]]) -> dict[str, Any]:
    n_docs = len(doc_entries)
    per_field: dict[str, dict[str, Any]] = {}

    for fld in FIELDS:
        correct = 0
        incorrect = 0
        unextractable_fp = 0
        missing = 0
        target_count = 0
        status_counts = {"extracted": 0, "abstained": 0, "not_found": 0, "rejected_checksum": 0}

        for doc in doc_entries:
            fd = doc["fields"][fld]
            st = fd["status"] if fd["status"] in status_counts else "abstained"
            status_counts[st] += 1

            has_target = doc["is_extractable"] and bool(fd["has_target"])
            if has_target:
                target_count += 1
                if fd["matched"]:
                    correct += 1
                elif fd["prediction_present"]:
                    incorrect += 1
                else:
                    missing += 1
            else:
                if fd["prediction_present"]:
                    unextractable_fp += 1
                else:
                    missing += 1

        predicted = correct + incorrect + unextractable_fp
        false_positives = incorrect + unextractable_fp
        exact_acc = (correct / target_count) if target_count else None
        precision = (correct / predicted) if predicted > 0 else (1.0 if target_count == 0 else 0.0)
        recall = (correct / target_count) if target_count else None
        coverage = (predicted / n_docs) if n_docs else 0.0

        per_field[fld] = {
            "target_count": target_count,
            "predicted": predicted,
            "correct": correct,
            "incorrect": incorrect,
            "false_positives": false_positives,
            "missing": missing,
            "exact_accuracy": round(exact_acc, 4) if exact_acc is not None else None,
            "precision": round(precision, 4),
            "recall": round(recall, 4) if recall is not None else None,
            "coverage": round(coverage, 4),
            "status_counts": status_counts,
        }

    extractable_docs = [d for d in doc_entries if d["is_extractable"]]
    guardrail_docs = [d for d in doc_entries if not d["is_extractable"]]
    all_4_exact = sum(
        1 for d in extractable_docs if all(d["fields"][f]["matched"] for f in FIELDS)
    )
    guardrail_safe_aadhaar = sum(
        1 for d in guardrail_docs if not d["fields"]["aadhaar"]["prediction_present"]
    )
    manual_review_count = sum(1 for d in doc_entries if d["needs_manual_review"])
    total_field_slots = n_docs * len(FIELDS)
    abstained_slots = sum(
        1
        for d in doc_entries
        for f in FIELDS
        if d["fields"][f]["status"] in ("abstained", "not_found", "rejected_checksum")
    )

    latencies = [d["latency_sec"] for d in doc_entries]
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1)))) if sorted_lat else 0

    return {
        "documents": n_docs,
        "extractable_documents": len(extractable_docs),
        "guardrail_documents": len(guardrail_docs),
        "all_4_exact_count": all_4_exact,
        "all_4_exact_rate": round(all_4_exact / len(extractable_docs), 4) if extractable_docs else None,
        "guardrail_safe_aadhaar_count": guardrail_safe_aadhaar,
        "guardrail_safe_aadhaar_rate": (
            round(guardrail_safe_aadhaar / len(guardrail_docs), 4) if guardrail_docs else None
        ),
        "manual_review_count": manual_review_count,
        "manual_review_rate": round(manual_review_count / n_docs, 4) if n_docs else 0.0,
        "field_abstention_rate": round(abstained_slots / total_field_slots, 4) if total_field_slots else 0.0,
        "fields": per_field,
        "performance": {
            "total_latency_sec": round(sum(latencies), 4),
            "avg_latency_sec": round(statistics.mean(latencies), 4) if latencies else 0.0,
            "median_latency_sec": round(statistics.median(latencies), 4) if latencies else 0.0,
            "p95_latency_sec": round(sorted_lat[p95_idx], 4) if sorted_lat else 0.0,
        },
        "per_document": doc_entries,
    }


def _evaluate_records(variant: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    doc_entries: list[dict[str, Any]] = []
    for rec in records:
        t0 = time.perf_counter()
        res = extract_from_path_with_variant(rec["path"], variant=variant, config=DEFAULT_CONFIG)
        elapsed = round(time.perf_counter() - t0, 4)

        field_summary: dict[str, Any] = {}
        for fld in FIELDS:
            gt_val = rec["targets"][fld]
            got = res.fields[fld]
            pred_present = (got.status == "extracted") and bool(got.value)
            exp_norm = _normalize_value(fld, gt_val)
            got_norm = _normalize_value(fld, got.value or "")
            matched = rec["is_extractable"] and pred_present and bool(exp_norm) and (got_norm == exp_norm)
            field_summary[fld] = {
                "has_target": bool(exp_norm),
                "status": got.status,
                "prediction_present": pred_present,
                "matched": matched,
                "confidence": got.confidence,
                "verhoeff_valid": got.verhoeff_valid,
                "reason": got.reason,
            }

        q = res.quality
        doc_entries.append(
            {
                "doc_id": rec["doc_id"],
                "category": rec["category"],
                "scenario": rec["scenario"],
                "is_extractable": rec["is_extractable"],
                "doc_status": res.status,
                "needs_manual_review": res.needs_manual_review,
                "review_reason_codes": [
                    r.split("(")[0] for r in (res.review_reasons or [])
                ],
                "latency_sec": elapsed,
                "quality": (
                    {
                        "width": q.width,
                        "height": q.height,
                        "laplacian_variance": q.laplacian_variance,
                        "mean_brightness": q.mean_brightness,
                        "contrast_std": q.contrast_std,
                        "skew_angle_deg": q.skew_angle_deg,
                    }
                    if q is not None
                    else None
                ),
                "fields": field_summary,
            }
        )
    return doc_entries


def run_worker(variant: str, include_real: bool = True, include_synthetic: bool = True) -> dict[str, Any]:
    tracemalloc.start()
    real_records = _load_real_records() if include_real else []
    synth_records = _load_synthetic_records() if include_synthetic else []

    real_entries = _evaluate_records(variant, real_records) if real_records else []
    synth_entries = _evaluate_records(variant, synth_records) if synth_records else []
    _, peak_trace_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    synth_extractable = [d for d in synth_entries if d["is_extractable"]]
    synth_guardrail = [d for d in synth_entries if not d["is_extractable"]]

    return {
        "variant": variant,
        "description": VARIANT_DESCRIPTIONS.get(variant, variant),
        "peak_process_ram_mb": get_peak_rss_mb(),
        "peak_tracemalloc_mb": round(peak_trace_bytes / (1024 * 1024), 2),
        "real_8": _summarize_subset(real_entries) if real_entries else None,
        "synthetic_all_22": _summarize_subset(synth_entries) if synth_entries else None,
        "synthetic_extractable_16": _summarize_subset(synth_extractable) if synth_extractable else None,
        "synthetic_guardrail_6": _summarize_subset(synth_guardrail) if synth_guardrail else None,
    }


def _pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def render_markdown_report(report: dict[str, Any]) -> str:
    variants_data: list[dict[str, Any]] = report["variants"]
    base = next((v for v in variants_data if v["variant"] == "A"), variants_data[0])

    lines: list[str] = [
        "# Aadhaar Preprocessing A/B Benchmark Report",
        "",
        f"- **Python:** `{report['environment']['python']}` | **Platform:** `{report['environment']['platform']}`",
        f"- **Command:** `{report['environment']['command']}`",
        "- **Privacy:** Zero extracted Aadhaar numbers, names, DOBs, or original real filenames are persisted in this report or JSON outputs.",
        "- **Dataset Limitation:** The 8 anonymized real Aadhaar cards (`real_01`–`real_08`) were previously evaluated in prior experiments and serve as an engineering comparison set, **not** an independent held-out dataset.",
        "",
    ]

    if any(v.get("real_8") for v in variants_data):
        lines.extend([
            "## 1. Anonymized Real Sample (`n=8`, `real_01`–`real_08`)",
            "",
            "| Variant | Transformation | Name Acc | DOB Acc | Gender Acc | Aadhaar Acc | 4/4 Exact | Review Rate | Avg Lat (s) | Peak RAM (MiB) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for v in variants_data:
            r8 = v["real_8"]
            flds = r8["fields"]
            lines.append(
                f"| `{v['variant']}` | {v['description']} | "
                f"{flds['name']['correct']}/8 ({_pct(flds['name']['exact_accuracy'])}) | "
                f"{flds['dob']['correct']}/8 ({_pct(flds['dob']['exact_accuracy'])}) | "
                f"{flds['gender']['correct']}/8 ({_pct(flds['gender']['exact_accuracy'])}) | "
                f"{flds['aadhaar']['correct']}/8 ({_pct(flds['aadhaar']['exact_accuracy'])}) | "
                f"{r8['all_4_exact_count']}/8 | {_pct(r8['manual_review_rate'])} | "
                f"{r8['performance']['avg_latency_sec']} | {v['peak_process_ram_mb']} |"
            )

        lines.extend([
            "",
            "### 1A. Real-Sample Per-Field Precision, Recall, Coverage & Errors",
            "",
            "| Variant | Field | Correct | Incorrect | FP | Missing | Precision | Recall | Coverage |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for v in variants_data:
            for fld in FIELDS:
                fm = v["real_8"]["fields"][fld]
                lines.append(
                    f"| `{v['variant']}` | `{fld}` | {fm['correct']} | {fm['incorrect']} | "
                    f"{fm['false_positives']} | {fm['missing']} | {_pct(fm['precision'])} | "
                    f"{_pct(fm['recall'])} | {_pct(fm['coverage'])} |"
                )

        lines.extend([
            "",
            "### 1B. Per-Document Breakdown (`real_01`–`real_08`, Baseline A vs. Variants)",
            "",
            "| Doc ID | " + " | ".join(f"`{v['variant']}` (N/D/G/A)" for v in variants_data) + " |",
            "|---|" + "|".join(["---"] * len(variants_data)) + "|",
        ])
        doc_ids = [d["doc_id"] for d in base["real_8"]["per_document"]]
        for idx, did in enumerate(doc_ids):
            cells: list[str] = []
            for v in variants_data:
                doc_entry = v["real_8"]["per_document"][idx]
                marks = "".join(
                    "1" if doc_entry["fields"][f]["matched"] else ("X" if doc_entry["fields"][f]["prediction_present"] else "-")
                    for f in FIELDS
                )
                cells.append(f"`{marks}` ({doc_entry['latency_sec']}s)")
            lines.append(f"| `{did}` | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("_Legend: `1` = exact match, `X` = wrong non-empty prediction, `-` = abstained/missing/rejected (`name`/`dob`/`gender`/`aadhaar`)._")

    if any(v.get("synthetic_extractable_16") for v in variants_data):
        lines.extend([
            "",
            "## 2. Synthetic Fixtures (`n=22`: `16` Extractable + `6` Guardrail/Failure)",
            "",
            "| Variant | Extractable 4/4 (n=16) | Name (n=16) | DOB (n=16) | Gender (n=16) | Aadhaar (n=16) | Guardrail Safe Aadhaar (n=6) | Review Rate (n=22) | Avg Lat (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for v in variants_data:
            s16 = v["synthetic_extractable_16"]
            s6 = v["synthetic_guardrail_6"]
            s22 = v["synthetic_all_22"]
            f16 = s16["fields"]
            lines.append(
                f"| `{v['variant']}` | {s16['all_4_exact_count']}/16 ({_pct(s16['all_4_exact_rate'])}) | "
                f"{f16['name']['correct']}/16 | {f16['dob']['correct']}/16 | "
                f"{f16['gender']['correct']}/16 | {f16['aadhaar']['correct']}/16 | "
                f"{s6['guardrail_safe_aadhaar_count']}/6 ({_pct(s6['guardrail_safe_aadhaar_rate'])}) | "
                f"{_pct(s22['manual_review_rate'])} | {s22['performance']['avg_latency_sec']} |"
            )

    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Aadhaar preprocessing variants cleanly.")
    parser.add_argument("--all", action="store_true", help="Run all registered preprocessing variants.")
    parser.add_argument("--variant", type=str, help="Run a single variant key (e.g. A, B, C).")
    parser.add_argument("--variants", nargs="+", help="Run an explicit list of variants.")
    parser.add_argument("--worker", action="store_true", help="Internal isolated worker mode.")
    parser.add_argument("--real-only", action="store_true", help="Evaluate real sample only.")
    parser.add_argument("--synthetic-only", action="store_true", help="Evaluate synthetic fixtures only.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--json-name", type=str, default="benchmark_results.json")
    parser.add_argument("--md-name", type=str, default="benchmark_report.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    include_real = not args.synthetic_only
    include_synth = not args.real_only

    if args.worker:
        if not args.variant:
            raise SystemExit("--worker requires --variant")
        res = run_worker(args.variant.upper(), include_real=include_real, include_synthetic=include_synth)
        print(json.dumps(res))
        return 0

    avail = available_variants()
    if args.all:
        selected = list(avail)
    elif args.variants:
        selected = [v.strip().upper() for v in args.variants]
    elif args.variant:
        selected = [args.variant.strip().upper()]
    else:
        selected = list(avail)

    for v in selected:
        if v not in avail:
            raise SystemExit(f"Unknown variant '{v}'. Registered: {avail}")

    repo_root = Path(__file__).resolve().parent.parent.parent
    variant_results: list[dict[str, Any]] = []
    for v in selected:
        cmd = [sys.executable, "-m", "src.ocr.preprocessing_benchmark", "--worker", "--variant", v]
        if args.real_only:
            cmd.append("--real-only")
        if args.synthetic_only:
            cmd.append("--synthetic-only")
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=True)
        variant_results.append(json.loads(proc.stdout))

    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "command": f"python -m src.ocr.preprocessing_benchmark {' '.join(argv or sys.argv[1:])}".strip(),
        },
        "variants": variant_results,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / args.json_name
    md_path = args.out_dir / args.md_name
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"Wrote {json_path.as_posix()} and {md_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
