"""Date of birth extraction with issue-date filtering and multi-format support."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine

_FULL_DATE_RE = re.compile(r"\b(\d{2})\s*([/-])\s*(\d{2})\s*\2\s*(\d[\d\s]{2,5}\d)\b")
_YEAR_ANCHOR_RE = re.compile(
    r"(?:year\s*of\s*birth|yob|birth\s*year|dob)\s*[:\-]?\s*(\d{4})\b",
    re.IGNORECASE,
)
_DOB_ANCHOR_RE = re.compile(r"\b(?:dob|d\.o\.b|date\s*of\s*birth|birth)\b", re.IGNORECASE)
_NON_DOB_ANCHOR_RE = re.compile(
    r"\b(?:issue|download|print|generated|enrol?ment|valid)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DobCandidate:
    value: str
    confidence: float
    line_index: int
    score: int


def _is_plausible_full_date(day: int, month: int, year: int) -> bool:
    current_year = dt.date.today().year
    if not (1900 <= year <= current_year):
        return False
    try:
        dt.date(year, month, day)
        return True
    except ValueError:
        return False


def _is_plausible_year(year: int) -> bool:
    return 1900 <= year <= dt.date.today().year


def extract_dob(
    lines: list[OcrLine],
    min_confidence: float = 40.0,
) -> FieldExtraction:
    """Extract DOB (DD/MM/YYYY, DD-MM-YYYY, or YYYY) while avoiding Issue/Download dates."""
    candidates: list[DobCandidate] = []

    for idx, line in enumerate(lines):
        text = line.text
        is_non_dob = bool(_NON_DOB_ANCHOR_RE.search(text))
        has_dob_anchor = bool(_DOB_ANCHOR_RE.search(text))

        full_match = _FULL_DATE_RE.search(text)
        if full_match:
            d, sep, m, y_raw = full_match.groups()
            y = re.sub(r"\s+", "", y_raw)
            if len(y) == 4 and _is_plausible_full_date(int(d), int(m), int(y)):
                score = 30 if has_dob_anchor else (0 if is_non_dob else 20)
                if not is_non_dob or has_dob_anchor:
                    candidates.append(
                        DobCandidate(
                            value=f"{d}{sep}{m}{sep}{y}",
                            confidence=line.mean_conf,
                            line_index=idx,
                            score=score,
                        )
                    )
                continue

        year_match = _YEAR_ANCHOR_RE.search(text)
        if year_match and not is_non_dob:
            year_str = year_match.group(1)
            if _is_plausible_year(int(year_str)):
                candidates.append(
                    DobCandidate(
                        value=year_str,
                        confidence=line.mean_conf,
                        line_index=idx,
                        score=15,
                    )
                )

    if not candidates:
        return FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_dob_match")

    best = max(candidates, key=lambda c: (c.score, c.confidence, -c.line_index))
    if best.confidence < min_confidence:
        return FieldExtraction(
            value=None,
            confidence=best.confidence,
            status="abstained",
            reason="low_ocr_confidence",
            line_index=best.line_index,
        )

    return FieldExtraction(
        value=best.value,
        confidence=best.confidence,
        status="extracted",
        line_index=best.line_index,
    )
