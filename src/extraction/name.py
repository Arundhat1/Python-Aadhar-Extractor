"""Cardholder name extraction with header, relation, and OCR-noise filtering."""

from __future__ import annotations

import re

from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine

_IGNORE_SUBSTRINGS = (
    "government of india",
    "govt of india",
    "govemment of india",
    "goverment of india",
    "unique identification",
    "authority of india",
    "aadhaar",
    "synthetic",
    "demo authority",
    "test document",
    "not a real id",
    "sample fixture",
    "invalid identifier",
    "mock qr",
    "date of birth",
    "year of birth",
    "issue date",
    "download date",
    "help@",
    "www.",
)

_RELATION_RE = re.compile(
    r"\b(?:s/o|d/o|w/o|c/o|father|mother|husband|wife)\b",
    re.IGNORECASE,
)
_TRAILING_METADATA_RE = re.compile(
    r"\b(?:issue\s*date|download\s*date|print\s*date|generated|dob|d\.o\.b|yob)\b.*$",
    re.IGNORECASE,
)
_GENDER_RE = re.compile(r"\b(?:female|male|transgender)\b", re.IGNORECASE)
_DOB_HINT_RE = re.compile(r"\b(?:dob|d\.o\.b|yob)\b", re.IGNORECASE)


def _clean_name_text(raw: str) -> str:
    stripped_meta = _TRAILING_METADATA_RE.split(raw.strip())[0]
    stripped_bullet = re.sub(r"^(?:[A-Za-z]\)|[^A-Za-z]+)", "", stripped_meta.strip())
    cleaned = re.sub(r"[^A-Za-z.]+$", "", stripped_bullet).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_valid_name_candidate(text: str) -> bool:
    if not text or len(text) < 3:
        return False
    low = text.lower()
    if any(sub in low for sub in _IGNORE_SUBSTRINGS):
        return False
    if _RELATION_RE.search(text):
        return False
    if _GENDER_RE.search(text) or _DOB_HINT_RE.search(text):
        return False
    if re.search(r"\d", text):
        return False

    letters = sum(ch.isalpha() for ch in text)
    non_space = sum(not ch.isspace() for ch in text)
    if non_space == 0 or (letters / non_space) < 0.8:
        return False

    words = text.split()
    if len(words) > 5:
        return False
    # Reject single short noise fragments (< 4 chars) while allowing single-word names.
    if len(words) == 1 and len(words[0]) < 4:
        return False
    return True


def extract_name(
    lines: list[OcrLine],
    dob_line_index: int | None = None,
    min_confidence: float = 40.0,
) -> FieldExtraction:
    """Extract holder name prioritizing lines immediately above DOB, then scanning upward."""
    ordered_indices: list[int] = []
    if dob_line_index is not None and dob_line_index > 0:
        ordered_indices.extend(range(dob_line_index - 1, -1, -1))
    ordered_indices.extend(i for i in range(len(lines)) if i not in ordered_indices)

    for idx in ordered_indices:
        line = lines[idx]
        # Never fabricate a holder name from the left-hand noise of a DOB line.
        if _DOB_HINT_RE.search(line.text) and re.search(r"\d", line.text):
            continue
        candidate = _clean_name_text(line.text)
        if not _is_valid_name_candidate(candidate):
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
            value=candidate,
            confidence=line.mean_conf,
            status="extracted",
            line_index=idx,
        )

    return FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_name_match")
