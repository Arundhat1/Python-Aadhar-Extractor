"""Deterministic spatial extraction for Indian PAN card OCR lines."""

from __future__ import annotations

import re

from src.extraction.dob import _FULL_DATE_RE, extract_dob
from src.extraction.gender import extract_gender
from src.extraction.name import _clean_name_text, _is_valid_name_candidate, extract_name
from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine

PAN_FORMAT_RE = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
PAN_SPACED_RE = re.compile(r"\b([A-Z]{5}\s*[0-9]{4}\s*[A-Z])\b")
PAN_LINE_ANCHOR_RE = re.compile(
    r"\b(?:permanent\s+account\s+number|p\.?\s*a\.?\s*n\.?)\b",
    re.IGNORECASE,
)
_NAME_ANCHOR_RE = re.compile(
    r"^\s*(?:cardholder\s+|applicant\s+|holder\s+|candidate\s+)?name\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_NAME_LABEL_ONLY_RE = re.compile(
    r"^\s*(?:(?:cardholder|applicant|holder|candidate)(?:'?s)?\s+)?name\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_FATHER_ANCHOR_RE = re.compile(
    r"^\s*father(?:'?s)?\s*name\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_FATHER_LABEL_ONLY_RE = re.compile(
    r"^\s*father(?:'?s)?\s*name\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_DOB_LABEL_ONLY_RE = re.compile(
    r"^\s*(?:date\s*of\s*birth|d\.?\s*o\.?\s*b\.?)\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_PAN_HEADER_WORDS = (
    "permanent account number",
    "income tax",
    "tax department",
    "pan card",
    "govt of india",
    "govt. of india",
    "government of india",
)


def _is_pan_label_only(text: str) -> bool:
    t = text.strip()
    return bool(
        _NAME_LABEL_ONLY_RE.match(t)
        or _FATHER_LABEL_ONLY_RE.match(t)
        or _DOB_LABEL_ONLY_RE.match(t)
        or re.fullmatch(r"(?:permanent\s+account\s+number(?:\s+card)?|p\.?\s*a\.?\s*n\.?)\s*[:\-]?", t, re.IGNORECASE)
    )


def _is_valid_pan_name(cleaned: str) -> bool:
    if not _is_valid_name_candidate(cleaned):
        return False
    low = cleaned.lower()
    if any(word in low for word in _PAN_HEADER_WORDS):
        return False
    return not _is_pan_label_only(cleaned)


def _find_spatial_value_line(
    label_idx: int,
    lines: list[OcrLine],
    excluded_indices: set[int] | None = None,
) -> int | None:
    """Find the spatially closest value line directly below or right of a PAN label."""
    lbl = lines[label_idx]
    lx1, ly1, lx2, ly2 = lbl.bbox
    if lx2 <= lx1 or ly2 <= ly1:
        return None
    lbl_h = max(12, ly2 - ly1)
    lbl_yc = (ly1 + ly2) / 2.0
    valid_right_edges = [ln.bbox[2] for ln in lines if ln.bbox[2] > ln.bbox[0] and ln.bbox[3] > ln.bbox[1]]
    page_w = max(valid_right_edges, default=800)
    excluded = excluded_indices or set()

    best_idx: int | None = None
    best_dist = float("inf")

    for idx, cand in enumerate(lines):
        if idx == label_idx or idx in excluded:
            continue
        if _is_pan_label_only(cand.text):
            continue
        cx1, cy1, cx2, cy2 = cand.bbox
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        cand_yc = (cy1 + cy2) / 2.0

        # Case 1: Directly below label and horizontally aligned
        v_gap = cy1 - ly2
        if cy1 >= ly1 and v_gap <= max(75, lbl_h * 3.5):
            h_overlap = min(lx2, cx2) - max(lx1, cx1)
            x_align = abs(cx1 - lx1)
            if h_overlap > 0 or x_align <= max(90, page_w * 0.25):
                dist = max(0, v_gap) + 0.1 * x_align
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
                continue

        # Case 2: Same visual row, immediately to the right of the label
        if abs(cand_yc - lbl_yc) <= max(16, lbl_h * 0.85) and cx1 >= lx2 - 10:
            h_gap = cx1 - lx2
            if h_gap <= max(180, page_w * 0.35):
                dist = h_gap + abs(cand_yc - lbl_yc)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

    return best_idx


def _extract_pan_candidate_from_line(text: str) -> str | None:
    upper = re.sub(r"\s+", " ", text.upper()).strip()
    exact = PAN_FORMAT_RE.search(upper)
    if exact:
        return exact.group(1)
    spaced = PAN_SPACED_RE.search(upper)
    if spaced:
        compact = re.sub(r"\s+", "", spaced.group(1))
        if PAN_FORMAT_RE.fullmatch(compact):
            return compact
    return None


def extract_pan_number(
    lines: list[OcrLine],
    min_confidence: float = 45.0,
) -> FieldExtraction:
    """Extract and validate a 10-character PAN identifier ([A-Z]{5}[0-9]{4}[A-Z])."""
    anchored_invalid: tuple[str, float, int] | None = None

    for idx, line in enumerate(lines):
        pan_val = _extract_pan_candidate_from_line(line.text)
        if pan_val:
            if line.mean_conf < min_confidence:
                return FieldExtraction(
                    value=None,
                    confidence=line.mean_conf,
                    status="abstained",
                    reason="low_ocr_confidence",
                    line_index=idx,
                )
            return FieldExtraction(
                value=pan_val,
                confidence=line.mean_conf,
                status="extracted",
                reason="pan_format_valid",
                line_index=idx,
            )

        if PAN_LINE_ANCHOR_RE.search(line.text):
            normalized = re.sub(r"\s+", " ", line.text.upper()).strip()
            after_sep = re.split(r"[:\-]", normalized, maxsplit=1)[-1]
            compact = re.sub(r"[^A-Z0-9]", "", after_sep)
            if 8 <= len(compact) <= 12 and any(ch.isdigit() for ch in compact):
                anchored_invalid = (compact, line.mean_conf, idx)
            else:
                val_idx = _find_spatial_value_line(idx, lines)
                if val_idx is not None:
                    v_line = lines[val_idx]
                    v_pan = _extract_pan_candidate_from_line(v_line.text)
                    if v_pan:
                        if v_line.mean_conf < min_confidence:
                            return FieldExtraction(
                                value=None,
                                confidence=v_line.mean_conf,
                                status="abstained",
                                reason="low_ocr_confidence",
                                line_index=val_idx,
                            )
                        return FieldExtraction(
                            value=v_pan,
                            confidence=v_line.mean_conf,
                            status="extracted",
                            reason="pan_format_valid",
                            line_index=val_idx,
                        )
                    v_compact = re.sub(r"[^A-Z0-9]", "", v_line.text.upper())
                    if 8 <= len(v_compact) <= 12 and any(ch.isdigit() for ch in v_compact):
                        anchored_invalid = (v_compact, v_line.mean_conf, val_idx)

    if anchored_invalid is not None:
        _, conf, idx = anchored_invalid
        return FieldExtraction(
            value=None,
            confidence=conf,
            status="rejected_format",
            reason="invalid_pan_format",
            line_index=idx,
        )

    return FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_pan_number")


def extract_pan_fathers_name(
    lines: list[OcrLine],
    min_confidence: float = 40.0,
) -> FieldExtraction:
    """Extract Father's Name using same-line or next-line/right spatial label association."""
    for idx, line in enumerate(lines):
        stripped = line.text.strip()
        match = _FATHER_ANCHOR_RE.match(stripped)
        if match:
            cleaned = _clean_name_text(match.group(1))
            if _is_valid_pan_name(cleaned):
                if line.mean_conf < min_confidence:
                    return FieldExtraction(
                        value=None,
                        confidence=line.mean_conf,
                        status="abstained",
                        reason="low_ocr_confidence",
                        line_index=idx,
                    )
                return FieldExtraction(
                    value=cleaned,
                    confidence=line.mean_conf,
                    status="extracted",
                    reason="anchored_fathers_name",
                    line_index=idx,
                )

        if _FATHER_LABEL_ONLY_RE.match(stripped):
            val_idx = _find_spatial_value_line(idx, lines)
            if val_idx is not None:
                v_line = lines[val_idx]
                cleaned = _clean_name_text(v_line.text)
                if _is_valid_pan_name(cleaned):
                    if v_line.mean_conf < min_confidence:
                        return FieldExtraction(
                            value=None,
                            confidence=v_line.mean_conf,
                            status="abstained",
                            reason="low_ocr_confidence",
                            line_index=val_idx,
                        )
                    return FieldExtraction(
                        value=cleaned,
                        confidence=v_line.mean_conf,
                        status="extracted",
                        reason="spatial_fathers_name",
                        line_index=val_idx,
                    )
    return FieldExtraction(value=None, confidence=0.0, status="not_found", reason="not_present")


def extract_pan_name(
    lines: list[OcrLine],
    dob_line_index: int | None = None,
    fathers_line_index: int | None = None,
    min_confidence: float = 40.0,
) -> FieldExtraction:
    """Extract PAN cardholder name via same-line anchor, spatial next-line, or safe fallback."""
    excluded = {fathers_line_index} if fathers_line_index is not None else set()

    # 1. Same-line explicit Name: Value
    for idx, line in enumerate(lines):
        if idx in excluded or _FATHER_ANCHOR_RE.search(line.text) or _FATHER_LABEL_ONLY_RE.match(line.text.strip()):
            continue
        match = _NAME_ANCHOR_RE.match(line.text.strip())
        if not match:
            continue
        cleaned = _clean_name_text(match.group(1))
        if not _is_valid_pan_name(cleaned):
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
            value=cleaned,
            confidence=line.mean_conf,
            status="extracted",
            reason="anchored_name",
            line_index=idx,
        )

    # 2. Stacked / right-adjacent Name label -> value
    for idx, line in enumerate(lines):
        if idx in excluded:
            continue
        stripped = line.text.strip()
        if _FATHER_LABEL_ONLY_RE.match(stripped) or _FATHER_ANCHOR_RE.search(stripped):
            continue
        if _NAME_LABEL_ONLY_RE.match(stripped):
            val_idx = _find_spatial_value_line(idx, lines, excluded_indices=excluded)
            if val_idx is not None:
                v_line = lines[val_idx]
                cleaned = _clean_name_text(v_line.text)
                if _is_valid_pan_name(cleaned):
                    if v_line.mean_conf < min_confidence:
                        return FieldExtraction(
                            value=None,
                            confidence=v_line.mean_conf,
                            status="abstained",
                            reason="low_ocr_confidence",
                            line_index=val_idx,
                        )
                    return FieldExtraction(
                        value=cleaned,
                        confidence=v_line.mean_conf,
                        status="extracted",
                        reason="spatial_name",
                        line_index=val_idx,
                    )

    # 3. Safe fallback excluding PAN headers, Father's Name, and label-only lines with remapped DOB index.
    filtered: list[OcrLine] = []
    mapped_dob_idx: int | None = None
    for idx, line in enumerate(lines):
        low = line.text.lower()
        is_excluded = (
            idx in excluded
            or any(word in low for word in _PAN_HEADER_WORDS)
            or bool(_FATHER_ANCHOR_RE.search(line.text))
            or _is_pan_label_only(line.text)
            or bool(_extract_pan_candidate_from_line(line.text))
        )
        if idx == dob_line_index:
            mapped_dob_idx = len(filtered)
        if not is_excluded or idx == dob_line_index:
            filtered.append(line)

    if mapped_dob_idx is not None and mapped_dob_idx >= len(filtered):
        mapped_dob_idx = None

    return extract_name(filtered, dob_line_index=mapped_dob_idx, min_confidence=min_confidence)


def extract_pan_dob(
    lines: list[OcrLine],
    min_confidence: float = 40.0,
) -> FieldExtraction:
    """Extract DOB, associating stacked 'Date of Birth' labels with their spatial value line."""
    augmented: list[OcrLine] = list(lines)
    for idx, line in enumerate(lines):
        if _DOB_LABEL_ONLY_RE.match(line.text.strip()):
            val_idx = _find_spatial_value_line(idx, lines)
            if val_idx is not None and _FULL_DATE_RE.search(lines[val_idx].text):
                v = lines[val_idx]
                augmented[val_idx] = OcrLine(
                    text=f"DOB: {v.text}",
                    mean_conf=v.mean_conf,
                    bbox=v.bbox,
                    tokens=v.tokens,
                    block_num=v.block_num,
                    par_num=v.par_num,
                    line_num=v.line_num,
                )
    return extract_dob(augmented, min_confidence=min_confidence)


def extract_pan_fields(
    lines: list[OcrLine],
    min_field_confidence: float = 40.0,
    min_pan_confidence: float = 45.0,
) -> dict[str, FieldExtraction]:
    """Run deterministic spatial extraction across standard PAN fields."""
    dob_res = extract_pan_dob(lines, min_confidence=min_field_confidence)
    gender_res = extract_gender(
        lines, dob_line_index=dob_res.line_index, min_confidence=min_field_confidence
    )
    fathers_name_res = extract_pan_fathers_name(lines, min_confidence=min_field_confidence)
    name_res = extract_pan_name(
        lines,
        dob_line_index=dob_res.line_index,
        fathers_line_index=fathers_name_res.line_index,
        min_confidence=min_field_confidence,
    )
    pan_res = extract_pan_number(lines, min_confidence=min_pan_confidence)

    return {
        "pan_number": pan_res,
        "name": name_res,
        "fathers_name": fathers_name_res,
        "dob": dob_res,
        "gender": gender_res,
    }
