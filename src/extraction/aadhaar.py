"""Aadhaar number extraction with digit-crop re-OCR and Verhoeff checksum validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from src.config import AppConfig, DEFAULT_CONFIG
from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine, run_digit_ocr
from src.preprocessing.image_processing import preprocess_for_digits
from src.validation.verhoeff import validate_aadhaar

_GROUPED_12_RE = re.compile(r"(?<!\d)(\d{4}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
_VID_HINT_RE = re.compile(r"\bvid\b|\d{4}\s?\d{4}\s?\d{4}\s?\d{4}", re.IGNORECASE)


@dataclass(frozen=True)
class AadhaarCandidate:
    digits: str
    confidence: float
    verhoeff_valid: bool
    reason: str
    line_index: int | None


def _evaluate_candidate(
    raw_digits: str,
    conf: float,
    line_index: int | None,
) -> AadhaarCandidate | None:
    # Prefer exact 12-digit segments embedded inside slightly noisy digit streams.
    matches = re.findall(r"\d{12}", raw_digits)
    if not matches:
        clean = re.sub(r"\D", "", raw_digits)
        if len(clean) == 12:
            matches = [clean]
        elif len(clean) == 11:
            return AadhaarCandidate(
                digits=clean,
                confidence=conf,
                verhoeff_valid=False,
                reason="invalid_length_11",
                line_index=line_index,
            )
        else:
            return None

    best_invalid: AadhaarCandidate | None = None
    for m in matches:
        is_valid, norm, reason = validate_aadhaar(m)
        cand = AadhaarCandidate(
            digits=norm,
            confidence=conf,
            verhoeff_valid=is_valid,
            reason=reason,
            line_index=line_index,
        )
        if is_valid:
            return cand
        best_invalid = cand
    return best_invalid


def _crop_bbox(img: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    pad_x = max(8, int((x2 - x1) * 0.15))
    pad_y = max(8, int((y2 - y1) * 0.35))
    sx = max(0, x1 - pad_x)
    sy = max(0, y1 - pad_y)
    ex = min(w, x2 + pad_x)
    ey = min(h, y2 + pad_y)
    return img[sy:ey, sx:ex]


def _collect_line_text_candidates(lines: list[OcrLine]) -> list[tuple[int, str, AadhaarCandidate]]:
    """Collect text-line Aadhaar candidates without image cropping, respecting VID exclusions."""
    found: list[tuple[int, str, AadhaarCandidate]] = []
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
            found.append((idx, line.text, direct_cand))
    return found


def _select_best_aadhaar_candidate(
    candidates: list[AadhaarCandidate],
    config: AppConfig,
    *,
    skip_confidence_check: bool = False,
) -> FieldExtraction:
    if not candidates:
        return FieldExtraction(
            value=None,
            confidence=0.0,
            status="not_found",
            reason="no_aadhaar_candidate",
            verhoeff_valid=None,
        )

    best = max(candidates, key=lambda c: (c.verhoeff_valid, len(c.digits) == 12, c.confidence))

    if not skip_confidence_check and best.confidence < config.min_aadhaar_confidence:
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


def extract_aadhaar_from_lines(
    lines: list[OcrLine],
    config: AppConfig = DEFAULT_CONFIG,
) -> FieldExtraction:
    """Extract and Verhoeff-validate Aadhaar from embedded text lines without image crop OCR."""
    candidates = [cand for _, _, cand in _collect_line_text_candidates(lines)]
    return _select_best_aadhaar_candidate(
        candidates,
        config=config,
        skip_confidence_check=True,
    )


def extract_aadhaar(
    preprocessed_gray: np.ndarray,
    lines: list[OcrLine],
    config: AppConfig = DEFAULT_CONFIG,
) -> FieldExtraction:
    """Extract and Verhoeff-validate a 12-digit Aadhaar identifier."""
    candidates: list[AadhaarCandidate] = []

    for idx, line in enumerate(lines):
        if _VID_HINT_RE.search(line.text):
            continue

        line_digits_only = re.sub(r"\D", "", line.text)
        m_grouped = _GROUPED_12_RE.search(line.text)
        if not m_grouped and len(line_digits_only) < 11:
            continue

        # Score direct full-OCR text candidate first.
        direct_raw = m_grouped.group(1) if m_grouped else line_digits_only
        direct_cand = _evaluate_candidate(re.sub(r"\D", "", direct_raw), line.mean_conf, idx)
        if direct_cand is not None:
            candidates.append(direct_cand)

        # Re-OCR padded line crop with digit-specific preprocessing & whitelist.
        crop = _crop_bbox(preprocessed_gray, line.bbox)
        if crop.size > 0:
            digit_img = preprocess_for_digits(crop)
            crop_digits, crop_conf = run_digit_ocr(digit_img, config=config, psm=7)
            eff_conf = crop_conf if crop_conf > 0.0 else line.mean_conf
            crop_cand = _evaluate_candidate(crop_digits, eff_conf, idx)
            if crop_cand is not None:
                candidates.append(crop_cand)

    # Bottom-half multi-line fallback if no Verhoeff-valid candidate found yet.
    if not any(c.verhoeff_valid for c in candidates):
        h, w = preprocessed_gray.shape[:2]
        bottom_crop = preprocessed_gray[int(h * 0.55) : h, 0:w]
        if bottom_crop.size > 0:
            digit_img = preprocess_for_digits(bottom_crop)
            for psm in (6, 11):
                fb_digits, fb_conf = run_digit_ocr(digit_img, config=config, psm=psm)
                fb_cand = _evaluate_candidate(fb_digits, fb_conf, None)
                if fb_cand is not None:
                    candidates.append(fb_cand)
                    if fb_cand.verhoeff_valid:
                        break

    return _select_best_aadhaar_candidate(candidates, config=config)
