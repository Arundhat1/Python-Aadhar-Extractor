"""Strategy A (Deterministic baseline) and Strategy C (GLiNER + Deterministic guardrails)."""

from __future__ import annotations

import datetime as dt
import re
import time
from dataclasses import dataclass

from src.extraction.dob import _DOB_ANCHOR_RE, _FULL_DATE_RE, _NON_DOB_ANCHOR_RE, extract_dob
from src.extraction.gender import _match_gender_token, extract_gender
from src.extraction.name import _clean_name_text, _is_valid_name_candidate, extract_name
from src.ocr.tesseract_engine import OcrLine, OcrToken
from src.semantic.experimental_gliner import GlinerSemanticExtractor
from src.semantic.schema import (
    CANONICAL_FIELDS,
    SemanticExtractionOutput,
    SemanticFieldResult,
    SemanticSpan,
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)|(?<!\d)\+?\d{1,3}[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
_PIN_OR_ADDR_HINT_RE = re.compile(r"\b\d{6}\b|,|road|street|nagar|lane|sector|apt|flat|colony|india", re.IGNORECASE)
_YEAR_4_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_EXPERIENCE_RE = re.compile(r"\b\d+(?:\.\d+)?\+?\s*(?:years?|yrs?|months?|mos?)\b", re.IGNORECASE)


def text_to_ocr_lines(text: str, default_conf: float = 85.0) -> list[OcrLine]:
    """Convert raw OCR text lines into OcrLine objects for deterministic extractors."""
    lines: list[OcrLine] = []
    if not isinstance(text, str) or not text.strip():
        return lines
    for idx, raw_line in enumerate(text.splitlines()):
        clean = re.sub(r"\s+", " ", raw_line).strip()
        if not clean:
            continue
        toks = tuple(
            OcrToken(
                text=w,
                conf=default_conf,
                left=w_i * 50,
                top=idx * 30,
                width=45,
                height=20,
                block_num=idx + 1,
                par_num=1,
                line_num=1,
                word_num=w_i + 1,
            )
            for w_i, w in enumerate(clean.split(" "))
        )
        lines.append(
            OcrLine(
                text=clean,
                mean_conf=default_conf,
                bbox=(0, idx * 30, 500, idx * 30 + 20),
                tokens=toks,
                block_num=idx + 1,
                par_num=1,
                line_num=1,
            )
        )
    return lines


def _find_first_span(text: str, value: str) -> tuple[int | None, int | None]:
    if not value:
        return None, None
    idx = text.find(value)
    if idx >= 0:
        return idx, idx + len(value)
    low_idx = text.lower().find(value.lower())
    if low_idx >= 0:
        return low_idx, low_idx + len(value)
    return None, None


class DeterministicSemanticBaseline:
    """Strategy A: Existing deterministic extractors + regex for phone/email."""

    name: str = "deterministic_baseline"

    def extract(
        self,
        text: str,
        ocr_confidence: float | None = None,
        active_fields: tuple[str, ...] = CANONICAL_FIELDS,
    ) -> SemanticExtractionOutput:
        t0 = time.perf_counter()
        lines = text_to_ocr_lines(text, default_conf=ocr_confidence if ocr_confidence is not None else 85.0)
        results: dict[str, SemanticFieldResult] = {}
        review_reasons: list[str] = []

        if not lines:
            for fld in active_fields:
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=None,
                    char_start=None,
                    char_end=None,
                    extractor_confidence=0.0,
                    validation_status="not_found",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason="empty_ocr_text",
                )
            return SemanticExtractionOutput(
                extractor_name=self.name,
                fields=results,
                manual_review_required=True,
                review_reasons=["empty_ocr_text"],
                latency_sec=round(time.perf_counter() - t0, 4),
            )

        dob_det = extract_dob(lines, min_confidence=40.0)
        gender_det = extract_gender(lines, dob_line_index=dob_det.line_index, min_confidence=40.0)
        name_det = extract_name(lines, dob_line_index=dob_det.line_index, min_confidence=40.0)

        det_map: dict[str, str | None] = {
            "person.name": name_det.value,
            "person.date_of_birth": dob_det.value,
            "person.gender": gender_det.value,
        }
        email_m = _EMAIL_RE.search(text)
        det_map["person.email"] = email_m.group(0) if email_m else None

        phone_val: str | None = None
        for pm in _PHONE_RE.finditer(text):
            digits = re.sub(r"\D", "", pm.group(0))
            if len(digits) in (10, 11, 12, 13) and len(digits) != 12:
                phone_val = pm.group(0).strip()
                break
        det_map["person.phone"] = phone_val

        for fld in active_fields:
            val = det_map.get(fld)
            if val is None:
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=None,
                    char_start=None,
                    char_end=None,
                    extractor_confidence=0.0,
                    validation_status="not_found",
                    manual_review_required=False,
                    ocr_confidence=ocr_confidence,
                    reason="no_deterministic_rule_or_match",
                )
                continue

            cs, ce = _find_first_span(text, val)
            span_txt = text[cs:ce] if (cs is not None and ce is not None) else val
            results[fld] = SemanticFieldResult(
                canonical_field=fld,
                value=val,
                original_span=span_txt,
                char_start=cs,
                char_end=ce,
                extractor_confidence=1.0,
                validation_status="valid",
                manual_review_required=False,
                ocr_confidence=ocr_confidence,
            )

        return SemanticExtractionOutput(
            extractor_name=self.name,
            fields=results,
            manual_review_required=bool(review_reasons),
            review_reasons=review_reasons,
            latency_sec=round(time.perf_counter() - t0, 4),
        )


def _validate_dob_span(span: SemanticSpan, full_text: str) -> tuple[bool, str]:
    ctx_start = max(0, span.char_start - 30)
    ctx_end = min(len(full_text), span.char_end + 10)
    ctx = full_text[ctx_start:ctx_end]
    if _NON_DOB_ANCHOR_RE.search(ctx) and not _DOB_ANCHOR_RE.search(ctx):
        return False, "issue_or_download_date_context"

    m = _FULL_DATE_RE.search(span.original_span)
    if m:
        d, _, mo, y_raw = m.groups()
        y = re.sub(r"\s+", "", y_raw)
        if len(y) == 4:
            try:
                year_i = int(y)
                if 1900 <= year_i <= dt.date.today().year:
                    dt.date(year_i, int(mo), int(d))
                    return True, "valid"
            except ValueError:
                return False, "invalid_calendar_date"
    ym = _YEAR_4_RE.fullmatch(span.original_span.strip())
    if ym and 1900 <= int(ym.group(1)) <= dt.date.today().year:
        if _DOB_ANCHOR_RE.search(ctx):
            return True, "valid_year_only"
    return False, "invalid_date_format"


def _validate_candidate(
    field: str, span: SemanticSpan, full_text: str
) -> tuple[bool, str, str | None]:
    """Return (is_valid, status_reason, optional_normalized_value)."""
    raw = span.original_span.strip()
    if field == "person.name":
        cleaned = _clean_name_text(raw)
        if not _is_valid_name_candidate(cleaned):
            return False, "invalid_name_or_header_noise", None
        return True, "valid", cleaned

    if field == "person.date_of_birth":
        ok, reason = _validate_dob_span(span, full_text)
        return ok, reason, raw if ok else None

    if field == "person.gender":
        norm = _match_gender_token(raw)
        if norm is None:
            return False, "invalid_gender_token", None
        return True, "valid", norm

    if field == "person.email":
        m = _EMAIL_RE.search(raw)
        if not m:
            return False, "invalid_email_format", None
        return True, "valid", m.group(0)

    if field == "person.phone":
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 10 or len(digits) > 13 or len(digits) == 12:
            return False, "invalid_phone_length_or_id_collision", None
        return True, "valid", raw

    if field == "person.address":
        if len(raw) < 6 or _EMAIL_RE.fullmatch(raw):
            return False, "invalid_address_span", None
        return True, "valid", raw

    if field == "employment.experience":
        if not _EXPERIENCE_RE.search(raw) and not re.search(r"\d", raw):
            return False, "missing_duration_signal", None
        return True, "valid", raw

    # Other open-schema semantic fields: basic anti-noise sanity checks
    if len(raw) < 2 or _EMAIL_RE.fullmatch(raw) or _FULL_DATE_RE.fullmatch(raw):
        return False, "implausible_semantic_span", None
    return True, "valid", raw


class CombinedSemanticExtractor:
    """Strategy C: GLiNER candidates verified by deterministic rules & format validators."""

    name: str = "combined_gliner_deterministic"

    def __init__(self, gliner_extractor: GlinerSemanticExtractor) -> None:
        self.gliner = gliner_extractor
        self.deterministic = DeterministicSemanticBaseline()

    def extract(
        self,
        text: str,
        ocr_confidence: float | None = None,
        active_fields: tuple[str, ...] = CANONICAL_FIELDS,
    ) -> SemanticExtractionOutput:
        t0 = time.perf_counter()
        if not isinstance(text, str) or not text.strip():
            det_empty = self.deterministic.extract(text, ocr_confidence=ocr_confidence, active_fields=active_fields)
            return SemanticExtractionOutput(
                extractor_name=self.name,
                fields=det_empty.fields,
                manual_review_required=True,
                review_reasons=["empty_ocr_text"],
                latency_sec=round(time.perf_counter() - t0, 4),
            )

        gliner_out = self.gliner.extract(text, ocr_confidence=ocr_confidence, active_fields=active_fields)
        det_out = self.deterministic.extract(text, ocr_confidence=ocr_confidence, active_fields=active_fields)

        results: dict[str, SemanticFieldResult] = {}
        review_reasons: list[str] = []

        for fld in active_fields:
            g_res = gliner_out.fields[fld]
            d_res = det_out.fields[fld]

            # Deterministic override for strict regex/checksum-friendly formats if GLiNER missed or failed validation
            accepted_cand: SemanticSpan | None = None
            accepted_val: str | None = None
            rejected_reason = ""

            for cand in g_res.candidates:
                if cand.confidence < self.gliner.config.accept_threshold:
                    continue
                ok, reason, norm_val = _validate_candidate(fld, cand, text)
                if ok and norm_val is not None:
                    accepted_cand = cand
                    accepted_val = norm_val
                    break
                rejected_reason = reason

            if accepted_cand is not None:
                # For DOB & Gender, deterministic line-anchored extractors take precedence if they conflict on ID cards
                if fld in ("person.date_of_birth", "person.gender") and d_res.value is not None:
                    if d_res.value.lower() != (accepted_val or "").lower():
                        review_reasons.append(f"{fld}:gliner_det_conflict_resolved_to_det")
                        results[fld] = SemanticFieldResult(
                            canonical_field=fld,
                            value=d_res.value,
                            original_span=d_res.original_span,
                            char_start=d_res.char_start,
                            char_end=d_res.char_end,
                            extractor_confidence=accepted_cand.confidence,
                            validation_status="valid",
                            manual_review_required=True,
                            ocr_confidence=ocr_confidence,
                            reason="deterministic_override_on_conflict",
                            candidates=g_res.candidates,
                        )
                        continue

                low_conf = accepted_cand.confidence < self.gliner.config.high_confidence_threshold
                if low_conf:
                    review_reasons.append(f"{fld}:low_confidence({accepted_cand.confidence:.2f})")
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=accepted_val,
                    original_span=accepted_cand.original_span,
                    char_start=accepted_cand.char_start,
                    char_end=accepted_cand.char_end,
                    extractor_confidence=accepted_cand.confidence,
                    validation_status="valid",
                    manual_review_required=low_conf,
                    ocr_confidence=ocr_confidence,
                    reason="validated",
                    candidates=g_res.candidates,
                )
                continue

            # No valid GLiNER candidate: fall back to deterministic for supported strict fields
            if d_res.value is not None and fld in (
                "person.name",
                "person.date_of_birth",
                "person.gender",
                "person.email",
                "person.phone",
            ):
                reason = f"deterministic_fallback({rejected_reason or g_res.reason})"
                review_reasons.append(f"{fld}:fallback_to_deterministic")
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=d_res.value,
                    original_span=d_res.original_span,
                    char_start=d_res.char_start,
                    char_end=d_res.char_end,
                    extractor_confidence=0.0,
                    validation_status="valid",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason=reason,
                    candidates=g_res.candidates,
                )
                continue

            if rejected_reason:
                review_reasons.append(f"{fld}:rejected({rejected_reason})")
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=g_res.original_span,
                    char_start=g_res.char_start,
                    char_end=g_res.char_end,
                    extractor_confidence=g_res.extractor_confidence,
                    validation_status="invalid_format",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason=rejected_reason,
                    candidates=g_res.candidates,
                )
            else:
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=g_res.original_span,
                    char_start=g_res.char_start,
                    char_end=g_res.char_end,
                    extractor_confidence=g_res.extractor_confidence,
                    validation_status=g_res.validation_status,
                    manual_review_required=g_res.manual_review_required,
                    ocr_confidence=ocr_confidence,
                    reason=g_res.reason,
                    candidates=g_res.candidates,
                )

        return SemanticExtractionOutput(
            extractor_name=self.name,
            fields=results,
            manual_review_required=bool(review_reasons),
            review_reasons=review_reasons,
            latency_sec=round(time.perf_counter() - t0, 4),
        )
