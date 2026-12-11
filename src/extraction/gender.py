"""Gender extraction with safe token ordering ('female' before 'male') and no length hacks."""

from __future__ import annotations

import re

from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine

_FEMALE_RE = re.compile(r"\bfemale\b", re.IGNORECASE)
_MALE_RE = re.compile(r"\bmale\b", re.IGNORECASE)
_TRANS_RE = re.compile(r"\btransgender\b", re.IGNORECASE)
_GENDER_LABEL_SHORT_RE = re.compile(r"\bgender\s*[:\-]?\s*([MF])\b", re.IGNORECASE)


def _match_gender_token(text: str) -> str | None:
    """Match 'Female' strictly before 'Male' with word boundaries."""
    if _FEMALE_RE.search(text):
        return "Female"
    if _MALE_RE.search(text):
        return "Male"
    if _TRANS_RE.search(text):
        return "Transgender"
    short_m = _GENDER_LABEL_SHORT_RE.search(text)
    if short_m:
        return "Female" if short_m.group(1).upper() == "F" else "Male"
    return None


def extract_gender(
    lines: list[OcrLine],
    dob_line_index: int | None = None,
    min_confidence: float = 40.0,
) -> FieldExtraction:
    """Extract normalized gender near DOB first, then fall back to all lines."""
    search_indices: list[int] = []
    if dob_line_index is not None:
        start = max(0, dob_line_index)
        end = min(len(lines), dob_line_index + 3)
        search_indices.extend(range(start, end))
    search_indices.extend(i for i in range(len(lines)) if i not in search_indices)

    for idx in search_indices:
        line = lines[idx]
        matched = _match_gender_token(line.text)
        if not matched:
            continue
        if line.mean_conf < min_confidence:
            return FieldExtraction(
                value=None,
                confidence=line.mean_conf,
                status="abstained",
                reason="low_ocr_confidence",
                line_index=idx,
            )
        return FieldExtraction(
            value=matched,
            confidence=line.mean_conf,
            status="extracted",
            line_index=idx,
        )

    return FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_gender_match")
