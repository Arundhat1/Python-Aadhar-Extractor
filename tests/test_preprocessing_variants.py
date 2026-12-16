"""Tests for independent Aadhaar preprocessing variants, determinism, immutability, OCR integration, and PII-free benchmarking."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG
from src.ocr.preprocessing_benchmark import render_markdown_report, run_worker
from src.pipeline import extract_from_path, extract_from_path_with_variant
from src.preprocessing.image_processing import ImageValidationError, load_image_from_path
from src.preprocessing.variants import available_variants, preprocess_with_variant


def test_all_variants_registered_and_deterministic_without_mutating_input() -> None:
    expected = ("A", "B", "C", "D", "E", "F", "G1", "G2")
    avail = available_variants()
    for key in expected:
        assert key in avail

    bgr = load_image_from_path(Path("data/synthetic/images/synth_009.png"))
    snapshot = bgr.copy()
    bgr.setflags(write=False)

    for variant in avail:
        out1, m1 = preprocess_with_variant(bgr, variant=variant, config=DEFAULT_CONFIG)
        out2, m2 = preprocess_with_variant(bgr, variant=variant, config=DEFAULT_CONFIG)
        assert out1.ndim == 2 and out1.dtype == np.uint8
        assert np.array_equal(out1, out2), f"Variant {variant} is non-deterministic"
        assert m1 == m2
        assert np.array_equal(bgr, snapshot), f"Variant {variant} mutated input image"


def test_variants_reject_invalid_and_empty_images_safely() -> None:
    empty = np.array([], dtype=np.uint8)
    tiny = np.zeros((20, 20, 3), dtype=np.uint8)
    blank = np.full((150, 200, 3), 240, dtype=np.uint8)

    for variant in available_variants():
        with pytest.raises(ImageValidationError):
            preprocess_with_variant(None, variant=variant)  # type: ignore[arg-type]
        with pytest.raises(ImageValidationError):
            preprocess_with_variant(empty, variant=variant)
        with pytest.raises(ImageValidationError):
            preprocess_with_variant(tiny, variant=variant)
        with pytest.raises(ImageValidationError):
            preprocess_with_variant(blank, variant=variant)

    bad_path_res = extract_from_path_with_variant("data/synthetic/images/does_not_exist.png", variant="B")
    assert bad_path_res.status == "invalid_image"
    assert bad_path_res.needs_manual_review is True


def test_variants_integrate_with_ocr_and_preserve_verhoeff_rejections() -> None:
    clean_img = Path("data/synthetic/images/synth_001.png")
    for variant in ("A", "B", "C", "D", "E", "F"):
        res = extract_from_path_with_variant(clean_img, variant=variant)
        assert res.status in ("success", "partial", "abstained")
        assert set(res.fields.keys()) == {"name", "dob", "gender", "aadhaar"}

    # Production default (A) must keep exact clean extraction and invalid-checksum rejection.
    prod_clean = extract_from_path(clean_img)
    assert prod_clean.status == "success"
    assert prod_clean.fields["aadhaar"].value == "999000000011"
    assert prod_clean.fields["aadhaar"].verhoeff_valid is True

    invalid_img = Path("data/synthetic/images/synth_017.png")
    for variant in ("A", "B", "D", "E"):
        inv_res = extract_from_path_with_variant(invalid_img, variant=variant)
        assert inv_res.fields["aadhaar"].value is None
        assert inv_res.needs_manual_review is True

    # Ensure variant B produces a valid upscaled output on small image without clipping aspect ratio.
    small = np.random.default_rng(7).integers(20, 230, size=(240, 420, 3), dtype=np.uint8)
    out_b, m_b = preprocess_with_variant(small, variant="B")
    assert m_b.height > 240 and m_b.width > 420
    assert out_b.shape[:2] == (m_b.height, m_b.width)


def test_benchmark_worker_output_contains_no_pii_on_synthetic_run() -> None:
    worker_out = run_worker("A", include_real=False, include_synthetic=True)
    report = {
        "environment": {"python": "3.12", "platform": "test", "command": "test"},
        "variants": [worker_out],
    }
    md = render_markdown_report(report)
    serialized = repr(worker_out) + "\n" + md

    with open("data/synthetic/ground_truth.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["name"]:
                assert row["name"] not in serialized
            if row["aadhaar"] and row["aadhaar"].isdigit():
                assert row["aadhaar"] not in serialized
