"""Experimental engine-agnostic extraction runner for A/B OCR benchmarking.

Applies the exact same preprocessing, field extractors, Verhoeff validation,
and abstention rules as ``src.pipeline`` while allowing interchangeable ``OcrEngine``
backends without altering the production pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import AppConfig, DEFAULT_CONFIG
from src.extraction.aadhaar import (
    AadhaarCandidate,
    _GROUPED_12_RE,
    _VID_HINT_RE,
    _crop_bbox,
    _evaluate_candidate,
)
from src.extraction.dob import extract_dob
from src.extraction.gender import extract_gender
from src.extraction.name import extract_name
from src.extraction.types import FieldExtraction
from src.ocr.interface import OcrEngine
from src.ocr.tesseract_engine import OcrLine
from src.pipeline import ExtractionResult, _empty_fields
from src.preprocessing.image_processing import (
    ImageValidationError,
    load_image_from_path,
    preprocess_for_digits,
    preprocess_for_full_ocr,
)

import re


def _extract_aadhaar_with_engine(
    preprocessed_gray: np.ndarray,
    lines: list[OcrLine],
    engine: OcrEngine,
    config: AppConfig,
) -> FieldExtraction:
    """Identical Aadhaar candidate discovery & Verhoeff ranking using injected OcrEngine."""
    candidates: list[AadhaarCandidate] = []

    for idx, line in enumerate(lines):
        if _VID_HINT_RE.search(line.text):
            continue

        line_digits_only = re.sub(r"\D", "", line.text)
        m_grouped = _GROUPED_12_RE.search(line.text)
        if not m_grouped and len(line_digits_only) < 11:
            continue

        direct_raw = m_grouped.group(1) if m_grouped else line_digits_only
        direct_cand = _evaluate_candidate(re.sub(r"\D", "", direct_raw), line.mean_conf, idx)
        if direct_cand is not None:
            candidates.append(direct_cand)

        crop = _crop_bbox(preprocessed_gray, line.bbox)
        if crop.size > 0:
            digit_img = preprocess_for_digits(crop)
            crop_digits, crop_conf = engine.run_digit_ocr(digit_img, psm=7)
            eff_conf = crop_conf if crop_conf > 0.0 else line.mean_conf
            crop_cand = _evaluate_candidate(crop_digits, eff_conf, idx)
            if crop_cand is not None:
                candidates.append(crop_cand)

    if not any(c.verhoeff_valid for c in candidates):
        h, w = preprocessed_gray.shape[:2]
        bottom_crop = preprocessed_gray[int(h * 0.55) : h, 0:w]
        if bottom_crop.size > 0:
            digit_img = preprocess_for_digits(bottom_crop)
            for psm in (6, 11):
                fb_digits, fb_conf = engine.run_digit_ocr(digit_img, psm=psm)
                fb_cand = _evaluate_candidate(fb_digits, fb_conf, None)
                if fb_cand is not None:
                    candidates.append(fb_cand)
                    if fb_cand.verhoeff_valid:
                        break

    if not candidates:
        return FieldExtraction(
            value=None,
            confidence=0.0,
            status="not_found",
            reason="no_aadhaar_candidate",
            verhoeff_valid=None,
        )

    best = max(candidates, key=lambda c: (c.verhoeff_valid, len(c.digits) == 12, c.confidence))

    if best.confidence < config.min_aadhaar_confidence:
        return FieldExtraction(
            value=None,
            confidence=best.confidence,
            status="abstained",
            reason="low_ocr_confidence",
            line_index=best.line_index,
            verhoeff_valid=best.verhoeff_valid,
        )

    if not best.verhoeff_valid and not config.allow_unverified_aadhaar:
        return FieldExtraction(
            value=None,
            confidence=best.confidence,
            status="rejected_checksum",
            reason=best.reason,
            line_index=best.line_index,
            verhoeff_valid=False,
        )

    return FieldExtraction(
        value=best.digits,
        confidence=best.confidence,
        status="extracted",
        reason=best.reason,
        line_index=best.line_index,
        verhoeff_valid=best.verhoeff_valid,
    )


@dataclass(frozen=True)
class ExperimentalRunOutput:
    """Pairs ExtractionResult with raw OCR lines (kept in-memory only for OCR scoring)."""

    extraction: ExtractionResult
    ocr_lines: list[OcrLine]


def run_with_ocr_engine(
    image_path: str | Path,
    engine: OcrEngine,
    config: AppConfig = DEFAULT_CONFIG,
) -> ExperimentalRunOutput:
    """Run identical preprocessing & extraction rules using an interchangeable OcrEngine."""
    try:
        bgr_img = load_image_from_path(image_path, config=config)
    except ImageValidationError as exc:
        return ExperimentalRunOutput(
            extraction=ExtractionResult(
                status="invalid_image",
                fields=_empty_fields("abstained", "invalid_image"),
                quality=None,
                warnings=[],
                needs_manual_review=True,
                review_reasons=["invalid_image"],
                error=str(exc),
            ),
            ocr_lines=[],
        )

    gray_ocr, quality = preprocess_for_full_ocr(bgr_img, config=config)
    warnings: list[str] = []
    if quality.is_low_sharpness:
        warnings.append(
            f"low_image_sharpness (laplacian_variance={quality.laplacian_variance})"
        )

    lines, _ = engine.run_full_ocr(gray_ocr, psm=3)
    if not lines:
        lines, _ = engine.run_full_ocr(gray_ocr, psm=6)

    if not lines:
        return ExperimentalRunOutput(
            extraction=ExtractionResult(
                status="abstained",
                fields=_empty_fields("not_found", "no_ocr_text"),
                quality=quality,
                warnings=warnings + ["no_ocr_text_detected"],
                needs_manual_review=True,
                review_reasons=["no_ocr_text_detected"],
            ),
            ocr_lines=[],
        )

    dob_res = extract_dob(lines, min_confidence=config.min_field_confidence)
    gender_res = extract_gender(
        lines,
        dob_line_index=dob_res.line_index,
        min_confidence=config.min_field_confidence,
    )
    name_res = extract_name(
        lines,
        dob_line_index=dob_res.line_index,
        min_confidence=config.min_field_confidence,
    )
    aadhaar_res = _extract_aadhaar_with_engine(gray_ocr, lines, engine=engine, config=config)

    if engine.name == "tesseract" and any(r.value is None for r in (name_res, dob_res, gender_res)):
        alt_lines, _ = engine.run_full_ocr(gray_ocr, psm=11)
        if alt_lines:
            alt_dob = extract_dob(alt_lines, min_confidence=config.min_field_confidence)
            if dob_res.value is None and alt_dob.value is not None:
                dob_res = alt_dob
            alt_dob_idx = alt_dob.line_index
            if gender_res.value is None:
                alt_gender = extract_gender(
                    alt_lines,
                    dob_line_index=alt_dob_idx,
                    min_confidence=config.min_field_confidence,
                )
                if alt_gender.value is not None:
                    gender_res = alt_gender
            if name_res.value is None:
                alt_name = extract_name(
                    alt_lines,
                    dob_line_index=alt_dob_idx,
                    min_confidence=config.min_field_confidence,
                )
                if alt_name.value is not None:
                    name_res = alt_name

    fields = {
        "name": name_res,
        "dob": dob_res,
        "gender": gender_res,
        "aadhaar": aadhaar_res,
    }

    extracted_count = sum(1 for f in fields.values() if f.status == "extracted")
    if extracted_count == len(fields):
        doc_status = "success"
    elif extracted_count > 0:
        doc_status = "partial"
    else:
        doc_status = "abstained"

    review_reasons: list[str] = []
    if quality.is_low_sharpness:
        review_reasons.append("low_image_sharpness")
    for fname, fval in fields.items():
        if fval.status != "extracted":
            review_reasons.append(f"{fname}:{fval.status}")
        elif fval.confidence < 70.0:
            review_reasons.append(f"{fname}:low_confidence({fval.confidence})")
    if fields["aadhaar"].verhoeff_valid is False:
        review_reasons.append("aadhaar:verhoeff_invalid")

    return ExperimentalRunOutput(
        extraction=ExtractionResult(
            status=doc_status,
            fields=fields,
            quality=quality,
            warnings=warnings,
            needs_manual_review=bool(review_reasons),
            review_reasons=review_reasons,
        ),
        ocr_lines=lines,
    )
