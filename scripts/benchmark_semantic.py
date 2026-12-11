"""Reproducible 3-way semantic extraction benchmark on synthetic multi-document fixtures.

Compares on identical OCR text input:
  A. Existing deterministic extractors (+ email/phone regex baseline)
  B. Raw GLiNER multilingual v2.1 (urchade/gliner_multi-v2.1)
  C. Combined GLiNER + deterministic validation guardrails

Each strategy runs in an isolated subprocess (CPU) so model load time and peak
process RSS are measured cleanly without cross-contamination.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.semantic.experimental_combined import (
    CombinedSemanticExtractor,
    DeterministicSemanticBaseline,
)
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor
from src.semantic.schema import CANONICAL_FIELDS

DEFAULT_GT_PATH = Path("data/synthetic/multidoc/ground_truth.json")
DEFAULT_JSON_OUT = Path("reports/semantic_gliner_benchmark.json")
DEFAULT_MD_OUT = Path("reports/semantic_gliner_benchmark.md")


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


def _snapshot_size_mb(repo_id: str) -> tuple[str, bool, float]:
    hub_dir = Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub"
    model_dir = hub_dir / f"models--{repo_id.replace('/', '--')}"
    snaps_dir = model_dir / "snapshots"
    if not snaps_dir.exists():
        return str(model_dir), False, 0.0
    total_bytes = sum(
        f.stat().st_size
        for f in snaps_dir.rglob("*")
        if f.is_file() and not f.is_symlink()
    )
    return str(snaps_dir), True, round(total_bytes / (1024 * 1024), 2)


def measure_hf_cache_mb(repo_id: str = "urchade/gliner_multi-v2.1") -> dict[str, Any]:
    """Measure local Hugging Face active snapshot footprint in MiB without network calls."""
    model_dir, model_cached, model_mb = _snapshot_size_mb(repo_id)
    tok_dir, tok_cached, tok_mb = _snapshot_size_mb("microsoft/mdeberta-v3-base")
    return {
        "cache_dir": model_dir,
        "cached": model_cached,
        "model_snapshot_mb": model_mb,
        "tokenizer_cache_dir": tok_dir,
        "tokenizer_cached": tok_cached,
        "tokenizer_snapshot_mb": tok_mb,
        "size_mb": round(model_mb + tok_mb, 2),
    }


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _exact_match(pred: str, gt: str) -> bool:
    return bool(pred and gt and _norm_ws(pred) == _norm_ws(gt))


def _canonical_match(field: str, pred: str, gt: str) -> bool:
    if _exact_match(pred, gt):
        return True
    p = _norm_ws(pred)
    g = _norm_ws(gt)
    if not p or not g:
        return False
    if field == "person.date_of_birth":
        return p.replace("-", "/") == g.replace("-", "/")
    if field == "person.phone":
        return re.sub(r"[\s\-]+", "", p) == re.sub(r"[\s\-]+", "", g)
    return False


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _compute_bucket_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in records if r["outcome"] == "tp")
    exact_tp = sum(1 for r in records if r["exact_match"])
    missing = sum(1 for r in records if r["outcome"] == "missing")
    incorrect = sum(1 for r in records if r["outcome"] == "incorrect")
    fp_absent = sum(1 for r in records if r["outcome"] == "fp_absent")
    tn_absent = sum(1 for r in records if r["outcome"] == "tn_absent")
    abstained = sum(1 for r in records if r["validation_status"] == "abstained")
    manual_review = sum(1 for r in records if r["manual_review_required"])

    gt_present = tp + missing + incorrect
    gt_absent = fp_absent + tn_absent
    predicted_non_empty = tp + incorrect + fp_absent

    precision = _safe_div(tp, predicted_non_empty)
    recall = _safe_div(tp, gt_present)
    f1 = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "gt_present": gt_present,
        "gt_absent": gt_absent,
        "predicted_non_empty": predicted_non_empty,
        "tp": tp,
        "exact_match_count": exact_tp,
        "missing_fn": missing,
        "incorrect_extraction": incorrect,
        "false_positive_absent": fp_absent,
        "true_negative_absent": tn_absent,
        "abstained_count": abstained,
        "manual_review_count": manual_review,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match_accuracy": _safe_div(exact_tp, gt_present),
        "canonical_accuracy": _safe_div(tp, gt_present),
        "absent_rejection_rate": _safe_div(tn_absent, gt_absent),
    }


def run_worker(strategy: str, gt_path: Path, local_only: bool = True) -> dict[str, Any]:
    """Execute one extraction strategy in isolation over ground_truth.json."""
    docs = json.loads(gt_path.read_text(encoding="utf-8"))
    load_sec = 0.0

    if strategy == "deterministic":
        extractor: Any = DeterministicSemanticBaseline()
        strategy_label = "A. Deterministic Baseline"
    elif strategy == "gliner":
        extractor = GlinerSemanticExtractor(
            GlinerConfig(device="cpu", local_files_only=local_only)
        )
        load_sec = extractor.load()
        strategy_label = "B. Raw GLiNER multi-v2.1"
    elif strategy == "combined":
        gliner = GlinerSemanticExtractor(
            GlinerConfig(device="cpu", local_files_only=local_only)
        )
        load_sec = gliner.load()
        extractor = CombinedSemanticExtractor(gliner)
        strategy_label = "C. Combined (GLiNER + Deterministic Guardrails)"
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    latencies_ms: list[float] = []
    pair_records: list[dict[str, Any]] = []
    per_doc_summaries: list[dict[str, Any]] = []
    offset_mismatches = 0

    for doc in docs:
        ocr_text = str(doc.get("ocr_text", ""))
        ocr_conf = float(doc.get("ocr_confidence", 0.0))
        gt: dict[str, str] = doc.get("ground_truth", {}) or {}

        t0 = time.perf_counter()
        result = extractor.extract(ocr_text, ocr_confidence=ocr_conf)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(latency_ms)

        doc_tp = 0
        doc_gt = len([v for v in gt.values() if v])
        doc_fp_absent = 0

        for field in CANONICAL_FIELDS:
            res = result.fields[field]
            gt_val = gt.get(field)
            pred_val = res.value

            # Verify span offset integrity whenever span offsets are populated
            if res.original_span is not None and res.char_start is not None and res.char_end is not None:
                if ocr_text[res.char_start:res.char_end] != res.original_span:
                    offset_mismatches += 1

            if gt_val:
                is_exact = bool(pred_val and _exact_match(pred_val, gt_val))
                is_canon = bool(pred_val and _canonical_match(field, pred_val, gt_val))
                if not pred_val:
                    outcome = "missing"
                elif is_canon:
                    outcome = "tp"
                    doc_tp += 1
                else:
                    outcome = "incorrect"
            else:
                is_exact = False
                if pred_val:
                    outcome = "fp_absent"
                    doc_fp_absent += 1
                else:
                    outcome = "tn_absent"

            pair_records.append(
                {
                    "doc_id": doc["doc_id"],
                    "doc_type": doc["doc_type"],
                    "field": field,
                    "gt_present": bool(gt_val),
                    "gt_val": gt_val,
                    "pred_val": pred_val,
                    "outcome": outcome,
                    "exact_match": is_exact,
                    "extractor_confidence": res.extractor_confidence,
                    "validation_status": res.validation_status,
                    "manual_review_required": res.manual_review_required,
                    "reason": res.reason,
                }
            )

        per_doc_summaries.append(
            {
                "doc_id": doc["doc_id"],
                "doc_type": doc["doc_type"],
                "scenario": doc.get("scenario", ""),
                "latency_ms": latency_ms,
                "gt_fields": doc_gt,
                "matched_fields": doc_tp,
                "fp_on_absent": doc_fp_absent,
                "manual_review_required": result.manual_review_required,
            }
        )

    peak_rss_mb = get_peak_rss_mb()

    per_field = {
        field: _compute_bucket_stats([r for r in pair_records if r["field"] == field])
        for field in CANONICAL_FIELDS
    }
    doc_types = sorted({str(d["doc_type"]) for d in docs})
    per_doc_type = {
        dt: _compute_bucket_stats([r for r in pair_records if r["doc_type"] == dt])
        for dt in doc_types
    }
    overall = _compute_bucket_stats(pair_records)
    empty_doc_summary = next(
        (d for d in per_doc_summaries if d["doc_id"] == "synth_015"), None
    )

    mismatches = [
        {
            "doc_id": r["doc_id"],
            "doc_type": r["doc_type"],
            "field": r["field"],
            "outcome": r["outcome"],
            "gt_val": r["gt_val"],
            "pred_val": r["pred_val"],
            "confidence": r["extractor_confidence"],
            "status": r["validation_status"],
            "reason": r["reason"],
        }
        for r in pair_records
        if r["outcome"] in ("missing", "incorrect", "fp_absent")
    ]

    return {
        "strategy": strategy,
        "label": strategy_label,
        "load_sec": round(load_sec, 3),
        "peak_rss_mb": peak_rss_mb,
        "avg_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "median_latency_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(_percentile(latencies_ms, 0.95), 2) if latencies_ms else 0.0,
        "total_inference_sec": round(sum(latencies_ms) / 1000.0, 3),
        "offset_mismatches": offset_mismatches,
        "empty_doc_behavior": empty_doc_summary,
        "overall": overall,
        "per_field": per_field,
        "per_doc_type": per_doc_type,
        "per_doc": per_doc_summaries,
        "error_cases": mismatches,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    strategies = report["strategies"]
    cache = report["model_cache"]
    env = report["environment"]
    dataset = report["dataset"]

    lines: list[str] = [
        "# Semantic Field Extraction Benchmark: GLiNER multi-v2.1 vs Deterministic",
        "",
        "> **Scope notice:** All documents evaluated here are **synthetic** fixtures (`is_synthetic: true`). "
        "Zero real Aadhaar documents or real personal data were used. Strong synthetic metrics do not prove generalization to noisy real-world documents.",
        "",
        "## 1. Environment & Model Metadata",
        f"- **Checkpoint:** `{report['checkpoint']}` (Apache-2.0, Backbone `microsoft/mdeberta-v3-base`, CPU execution)",
        f"- **Hugging Face Cache Snapshot Size:** `{cache['size_mb']} MiB` total "
        f"(`{cache['model_snapshot_mb']} MiB` weights/config + `{cache['tokenizer_snapshot_mb']} MiB` mdeberta-v3-base tokenizer)",
        f"- **Dataset:** `{dataset['doc_count']}` synthetic docs (`{dataset['gt_present_total']}` present ground-truth fields across `{len(CANONICAL_FIELDS)}` canonical slots = `{dataset['total_slots']}` total `(doc, field)` slots)",
        f"- **Doc types:** `{json.dumps(dataset['doc_types'])}`",
        f"- **Runtime:** Python `{env['python']}`, Platform `{env['platform']}`, `gliner=={env['gliner_version']}`, `torch=={env['torch_version']}`",
        "",
        "## 2. Overall 3-Way Comparison",
        "",
        "| Strategy | Precision | Recall | F1 | Exact Match | Canonical Acc | Missing (FN) | Incorrect | False Positives (Absent) | Absent Rejection | Load (s) | Avg Latency (ms) | Peak RAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key in ("deterministic", "gliner", "combined"):
        s = strategies[key]
        o = s["overall"]
        lines.append(
            f"| {s['label']} | {o['precision']:.3f} | {o['recall']:.3f} | {o['f1']:.3f} | "
            f"{o['exact_match_accuracy']:.3f} | {o['canonical_accuracy']:.3f} | "
            f"{o['missing_fn']} | {o['incorrect_extraction']} | {o['false_positive_absent']} | "
            f"{o['absent_rejection_rate']:.3f} | {s['load_sec']} | {s['avg_latency_ms']} | {s['peak_rss_mb']} |"
        )

    lines.extend(
        [
            "",
            f"- **Span Offset Invariant (`text[char_start:char_end] == original_span`):** "
            + ", ".join(
                f"{k}={strategies[k]['offset_mismatches']} mismatches"
                for k in ("deterministic", "gliner", "combined")
            ),
            "- **Empty OCR Failure (`synth_015`):** "
            + ", ".join(
                f"{k}: matched={strategies[k]['empty_doc_behavior']['matched_fields']}, "
                f"fp_absent={strategies[k]['empty_doc_behavior']['fp_on_absent']}, "
                f"manual_review={strategies[k]['empty_doc_behavior']['manual_review_required']}"
                for k in ("deterministic", "gliner", "combined")
                if strategies[k].get("empty_doc_behavior")
            ),
            "",
            "## 3. Per-Field Breakdown (Canonical Match / Missing / Incorrect / False Positives)",
            "",
            "| Field | GT Present | A (Det) TP / FN / Inc / FP | A F1 | B (GLiNER) TP / FN / Inc / FP | B F1 | C (Combined) TP / FN / Inc / FP | C F1 |",
            "|---|---:|---|---:|---|---:|---|---:|",
        ]
    )

    for field in CANONICAL_FIELDS:
        a = strategies["deterministic"]["per_field"][field]
        b = strategies["gliner"]["per_field"][field]
        c = strategies["combined"]["per_field"][field]
        lines.append(
            f"| `{field}` | {a['gt_present']} | "
            f"{a['tp']} / {a['missing_fn']} / {a['incorrect_extraction']} / {a['false_positive_absent']} | {a['f1']:.3f} | "
            f"{b['tp']} / {b['missing_fn']} / {b['incorrect_extraction']} / {b['false_positive_absent']} | {b['f1']:.3f} | "
            f"{c['tp']} / {c['missing_fn']} / {c['incorrect_extraction']} / {c['false_positive_absent']} | {c['f1']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Per-Document-Type Performance",
            "",
            "| Document Type | Strategy | GT Present | TP | Missing | Incorrect | FP (Absent) | Precision | Recall | F1 | Exact Match |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    doc_types = sorted(strategies["deterministic"]["per_doc_type"].keys())
    for dt in doc_types:
        for key in ("deterministic", "gliner", "combined"):
            d = strategies[key]["per_doc_type"][dt]
            lines.append(
                f"| `{dt}` | {strategies[key]['label']} | {d['gt_present']} | {d['tp']} | "
                f"{d['missing_fn']} | {d['incorrect_extraction']} | {d['false_positive_absent']} | "
                f"{d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['exact_match_accuracy']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Key Error Patterns Observed",
            "",
        ]
    )
    for key in ("deterministic", "gliner", "combined"):
        errs = strategies[key]["error_cases"]
        lines.append(f"### {strategies[key]['label']} ({len(errs)} error slots)")
        if not errs:
            lines.append("- None")
        else:
            for e in errs[:12]:
                lines.append(
                    f"- `{e['doc_id']}` `{e['field']}` (**{e['outcome']}**): "
                    f"gt=`{e['gt_val']}` pred=`{e['pred_val']}` "
                    f"(conf={e['confidence']}, status={e['status']})"
                )
            if len(errs) > 12:
                lines.append(f"- ... and {len(errs) - 12} more recorded in JSON.")
        lines.append("")

    return "\n".join(lines)


def _run_subprocess(strategy: str, gt_path: Path, allow_download: bool) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        worker_out = Path(tmp.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            strategy,
            "--gt-path",
            str(gt_path),
            "--worker-out",
            str(worker_out),
        ]
        if allow_download:
            cmd.append("--allow-download")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker {strategy} failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        return json.loads(worker_out.read_text(encoding="utf-8"))
    finally:
        worker_out.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark GLiNER multi-v2.1 vs deterministic.")
    parser.add_argument("--worker", choices=["deterministic", "gliner", "combined"], default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--gt-path", type=Path, default=DEFAULT_GT_PATH)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    if args.worker:
        result = run_worker(args.worker, args.gt_path, local_only=not args.allow_download)
        payload = json.dumps(result)
        if args.worker_out:
            args.worker_out.write_text(payload, encoding="utf-8")
        else:
            print(payload)
        return

    import gliner  # type: ignore
    import torch  # type: ignore

    docs = json.loads(args.gt_path.read_text(encoding="utf-8"))
    doc_type_counts: dict[str, int] = {}
    gt_present_total = 0
    for d in docs:
        dt = str(d["doc_type"])
        doc_type_counts[dt] = doc_type_counts.get(dt, 0) + 1
        gt_present_total += len([v for v in (d.get("ground_truth") or {}).values() if v])

    strategies = {}
    for key in ("deterministic", "gliner", "combined"):
        strategies[key] = _run_subprocess(key, args.gt_path, allow_download=args.allow_download)

    report = {
        "checkpoint": "urchade/gliner_multi-v2.1",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "gliner_version": getattr(gliner, "__version__", "unknown"),
            "torch_version": torch.__version__,
        },
        "model_cache": measure_hf_cache_mb("urchade/gliner_multi-v2.1"),
        "dataset": {
            "path": str(args.gt_path),
            "doc_count": len(docs),
            "doc_types": doc_type_counts,
            "gt_present_total": gt_present_total,
            "total_slots": len(docs) * len(CANONICAL_FIELDS),
        },
        "strategies": strategies,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.md_out.write_text(_render_markdown(report), encoding="utf-8")
    print(f"Saved JSON report to {args.json_out}")
    print(f"Saved Markdown report to {args.md_out}")


if __name__ == "__main__":
    main()
