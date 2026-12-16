"""End-to-end deterministic Aadhaar extraction pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from src.config import AppConfig, DEFAULT_CONFIG
from src.extraction.aadhaar import extract_aadhaar
from src.extraction.dob import extract_dob
from src.extraction.gender import extract_gender
from src.extraction.name import extract_name
from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine, run_full_ocr
from src.preprocessing.image_processing import (
    ImageQualityMetrics,
    ImageValidationError,
    load_image_from_bytes,
    load_image_from_path,
    preprocess_for_full_ocr,
)
from src.preprocessing.variants import preprocess_with_variant


@dataclass(frozen=True)
class ExtractionResult:
    """Structured pipeline response for a single document."""

    status: str  # success | partial | abstained | invalid_image
    fields: dict[str, FieldExtraction]
    quality: ImageQualityMetrics | None
    warnings: list[str]
    needs_manual_review: bool = False
    review_reasons: list[str] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "needs_manual_review": self.needs_manual_review,
            "review_reasons": list(self.review_reasons or []),
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "quality": asdict(self.quality) if self.quality is not None else None,
            "warnings": list(self.warnings),
            "error": self.error,
        }


def _empty_fields(status: str, reason: str) -> dict[str, FieldExtraction]:
    return {
        "name": FieldExtraction(value=None, confidence=0.0, status=status, reason=reason),
        "dob": FieldExtraction(value=None, confidence=0.0, status=status, reason=reason),
        "gender": FieldExtraction(value=None, confidence=0.0, status=status, reason=reason),
        "aadhaar": FieldExtraction(
            value=None, confidence=0.0, status=status, reason=reason, verhoeff_valid=None
        ),
    }


def _extract_from_bgr(
    bgr_img,
    config: AppConfig,
    preprocessor: Callable[..., tuple] | None = None,
) -> ExtractionResult:
    prep_fn = preprocessor or preprocess_for_full_ocr
    gray_ocr, quality = prep_fn(bgr_img, config=config)
    warnings: list[str] = []
    if quality.is_low_sharpness:
        warnings.append(
            f"low_image_sharpness (laplacian_variance={quality.laplacian_variance})"
        )

    lines: list[OcrLine]
    lines, _ = run_full_ocr(gray_ocr, config=config, psm=3)
    if not lines:
        lines, _ = run_full_ocr(gray_ocr, config=config, psm=6)

    if not lines:
        return ExtractionResult(
            status="abstained",
            fields=_empty_fields("not_found", "no_ocr_text"),
            quality=quality,
            warnings=warnings + ["no_ocr_text_detected"],
            needs_manual_review=True,
            review_reasons=["no_ocr_text_detected"],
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
    aadhaar_res = extract_aadhaar(gray_ocr, lines, config=config)

    # If any demographic field is missing under psm=3, retry with sparse-text psm=11.
    if any(r.value is None for r in (name_res, dob_res, gender_res)):
        alt_lines, _ = run_full_ocr(gray_ocr, config=config, psm=11)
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

    return ExtractionResult(
        status=doc_status,
        fields=fields,
        quality=quality,
        warnings=warnings,
        needs_manual_review=bool(review_reasons),
        review_reasons=review_reasons,
    )


def extract_from_path(
    image_path: str | Path,
    config: AppConfig = DEFAULT_CONFIG,
) -> ExtractionResult:
    """Run the full extraction pipeline on an image file path."""
    try:
        bgr = load_image_from_path(image_path, config=config)
    except ImageValidationError as exc:
        return ExtractionResult(
            status="invalid_image",
            fields=_empty_fields("abstained", "invalid_image"),
            quality=None,
            warnings=[],
            needs_manual_review=True,
            review_reasons=["invalid_image"],
            error=str(exc),
        )
    return _extract_from_bgr(bgr, config=config)


def extract_from_path_with_variant(
    image_path: str | Path,
    variant: str = "A",
    config: AppConfig = DEFAULT_CONFIG,
) -> ExtractionResult:
    """Run the full Aadhaar pipeline on an image path using a specific preprocessing variant."""
    try:
        bgr = load_image_from_path(image_path, config=config)
    except ImageValidationError as exc:
        return ExtractionResult(
            status="invalid_image",
            fields=_empty_fields("abstained", "invalid_image"),
            quality=None,
            warnings=[],
            needs_manual_review=True,
            review_reasons=["invalid_image"],
            error=str(exc),
        )
    try:
        return _extract_from_bgr(
            bgr,
            config=config,
            preprocessor=lambda img, config=config: preprocess_with_variant(img, variant=variant, config=config),
        )
    except ImageValidationError as exc:
        return ExtractionResult(
            status="invalid_image",
            fields=_empty_fields("abstained", "invalid_image"),
            quality=None,
            warnings=[],
            needs_manual_review=True,
            review_reasons=["invalid_image"],
            error=str(exc),
        )


def extract_from_bytes(
    image_bytes: bytes,
    config: AppConfig = DEFAULT_CONFIG,
) -> ExtractionResult:
    """Run the full extraction pipeline on raw uploaded image bytes."""
    try:
        bgr = load_image_from_bytes(image_bytes, config=config)
    except ImageValidationError as exc:
        return ExtractionResult(
            status="invalid_image",
            fields=_empty_fields("abstained", "invalid_image"),
            quality=None,
            warnings=[],
            needs_manual_review=True,
            review_reasons=["invalid_image"],
            error=str(exc),
        )
    return _extract_from_bgr(bgr, config=config)
