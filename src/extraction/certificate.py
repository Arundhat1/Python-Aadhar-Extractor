"""Deterministic field extraction and date/signatory guardrails for certificates."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from src.extraction.name import _clean_name_text, _is_valid_name_candidate
from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine

_NUMERIC_DATE_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})\b"
)
_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_TEXT_DATE_RE = re.compile(
    r"\b(?:(\d{1,2})\s+(jan|january|feb|february|mar|march|apr|april|may|jun|june|"
    r"jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)"
    r"[,\s]+((?:19|20)\d{2})"
    r"|(jan|january|feb|february|mar|march|apr|april|may|jun|june|"
    r"jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)"
    r"\s+(\d{1,2}),?\s+((?:19|20)\d{2}))\b",
    re.IGNORECASE,
)

_DOB_CONTEXT_RE = re.compile(
    r"\b(?:date\s*of\s*birth|d\.o\.b\.?|dob|born\s+on)\b",
    re.IGNORECASE,
)
_CERT_DATE_CONTEXT_RE = re.compile(
    r"\b(?:date\s+of\s+(?:issue|completion|passing|award)|issued?\s+(?:on|date)|"
    r"completed\s+on|awarded\s+on|certified\s+on|certificate\s+date|"
    r"conferred\s+on|dated?)\b",
    re.IGNORECASE,
)
_EXPIRY_DATE_CONTEXT_RE = re.compile(
    r"\b(?:valid\s+(?:until|till|upto|up\s+to|through)|expir(?:es|y))\b",
    re.IGNORECASE,
)

_SIGNATORY_MARKER_RE = re.compile(
    r"\b(?:authorized\s+signatory|signatory|signed\s+by|registrar|vice[\s\-]+chancellor|"
    r"controller\s+of\s+examinations|principal|dean|head\s+of\s+department|"
    r"signature|director)\b",
    re.IGNORECASE,
)
_NON_RECIPIENT_HINT_RE = re.compile(
    r"\b(?:certificate|diploma|degree|university|institute|college|polytechnic|academy|"
    r"school|department|board|council|authority|marksheet|statement\s+of\s+marks|"
    r"provisional|completion|achievement|synthetic|fixture|invalid|test\s+data)\b",
    re.IGNORECASE,
)

_CERT_NUMBER_RE = re.compile(
    r"(?:certificate|cert\.?|serial|credential)\s*(?:no\.?|number|id)\s*[:#\-]?\s*"
    r"([A-Z0-9][A-Z0-9/\-]{3,28})",
    re.IGNORECASE,
)
_CERT_NUMBER_LABEL_ONLY_RE = re.compile(
    r"^\s*(?:certificate|cert\.?|serial|credential)\s*(?:no\.?|number|id)\s*[:#\-]?\s*$",
    re.IGNORECASE,
)
_SERIAL_TOKEN_RE = re.compile(r"^[A-Z0-9][A-Z0-9/\-]{3,28}$")

_RECIPIENT_LABELED_RE = re.compile(
    r"^\s*(?:recipient(?:\s+name)?|student(?:\s+name)?|candidate(?:\s+name)?|"
    r"learner(?:\s+name)?|awardee(?:\s+name)?|name(?:\s+of\s+(?:student|candidate|recipient))?)"
    r"\s*[:\-]\s*(.*)$",
    re.IGNORECASE,
)
_RECIPIENT_PHRASE_RE = re.compile(
    r"(?:this\s+is\s+to\s+certify\s+that|hereby\s+certif(?:y|ied)\s+that|"
    r"(?:is\s+)?awarded\s+to|conferred\s+upon|presented\s+to)\s*[:\-]?\s*(.*)$",
    re.IGNORECASE,
)
_RECIPIENT_STOP_RE = re.compile(
    r"(?:,|\s+\b(?:has\s+(?:successfully\s+)?completed|successfully\s+completed|"
    r"completed\s+(?:the|all)|for\s+(?:completing|passing|successfully)|"
    r"bearing|roll\s*no|enrollment|reg(?:istration)?\.?\s*no|s/o|d/o|son\s+of|daughter\s+of)\b)",
    re.IGNORECASE,
)

_EDUCATIONAL_INST_RE = re.compile(
    r"\b(?:university|institute(?:\s+of\s+[A-Za-z &]+)?|college|polytechnic|academy|school)\b",
    re.IGNORECASE,
)
_TRAINING_ORG_RE = re.compile(
    r"\b(?:labs?|systems?|solutions?|academy|foundation|council|board|learning|tech|training|education)\b",
    re.IGNORECASE,
)

_DEGREE_PHRASE_RE = re.compile(
    r"\b(Doctor\s+of\s+Philosophy|Ph\.?D\.?|Master\s+of\s+[A-Za-z &]+|"
    r"Bachelor\s+of\s+[A-Za-z &]+|M[.\-\s]*Tech|B[.\-\s]*Tech|M[.\-\s]*E\.?|"
    r"B[.\-\s]*E\.?|M[.\-\s]*Sc\.?|B[.\-\s]*Sc\.?|MCA|BCA|MBA|Diploma(?:\s+in\s+[A-Za-z &]+)?|"
    r"Post\s+Graduate\s+Diploma(?:\s+in\s+[A-Za-z &]+)?|"
    r"Professional\s+Certificate(?:\s+in\s+[A-Za-z0-9 &\-]+)?|"
    r"Certificate\s+in\s+[A-Za-z0-9 &\-]+)\b",
    re.IGNORECASE,
)
_DEPT_IN_TAIL_RE = re.compile(
    r"\bin\s+([A-Za-z][A-Za-z &\-]{2,55}?)"
    r"(?=\s*(?:\(|,|from\b|at\b|on\b|issued\b|with\b|under\b|$))",
    re.IGNORECASE,
)
_EXPLICIT_DEPT_RE = re.compile(
    r"^\s*(?:department(?:\s+of)?|branch|field\s+of\s+study|discipline|specialization|stream)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_EXPLICIT_QUAL_RE = re.compile(
    r"^\s*(?:qualification|degree|diploma|program(?:me)?|course(?:\s+name)?|credential)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_EXPLICIT_INST_RE = re.compile(
    r"^\s*(?:institution|university|college|institute|school)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_ISSUED_BY_RE = re.compile(
    r"^\s*(?:issued\s+by|issuing\s+(?:organization|organisation|authority|body)|"
    r"offered\s+by|awarded\s+by|provider)\s*[:\-]?\s*(.+)$",
    re.IGNORECASE,
)
_SIGNATORY_LINE_RE = re.compile(
    r"^\s*(?:authorized\s+signatory|signed\s+by|signatory)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)
_ROLE_TITLE_RE = re.compile(
    r"\b(Controller\s+of\s+Examinations|Registrar|Vice[\s\-]+Chancellor|Dean|Director|Principal)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CertificateExtractionResult:
    """Structured extraction result for a certificate document."""

    fields: dict[str, FieldExtraction]
    review_reasons: list[str] = field(default_factory=list)
    conflicting_candidates: dict[str, list[dict[str, object]]] = field(default_factory=dict)


def _normalize_date_token(raw: str) -> str | None:
    """Validate and preserve semantic calendar date format."""
    m_num = _NUMERIC_DATE_RE.search(raw)
    if m_num:
        token = m_num.group(1)
        if "-" in token and len(token.split("-")[0]) == 4:
            y, m, d = (int(p) for p in token.split("-"))
            try:
                dt.date(y, m, d)
                return f"{d:02d}/{m:02d}/{y:04d}"
            except ValueError:
                return None
        sep = "/" if "/" in token else "-"
        d_s, m_s, y_s = token.split(sep)
        try:
            d, m, y = int(d_s), int(m_s), int(y_s)
            if 1900 <= y <= dt.date.today().year + 2:
                dt.date(y, m, d)
                return f"{d:02d}{sep}{m:02d}{sep}{y:04d}"
        except ValueError:
            return None

    m_txt = _TEXT_DATE_RE.search(raw)
    if m_txt:
        if m_txt.group(1) and m_txt.group(2) and m_txt.group(3):
            day = int(m_txt.group(1))
            month = _MONTH_MAP[m_txt.group(2).lower()]
            year = int(m_txt.group(3))
        else:
            month = _MONTH_MAP[m_txt.group(4).lower()]
            day = int(m_txt.group(5))
            year = int(m_txt.group(6))
        try:
            if 1900 <= year <= dt.date.today().year + 2:
                dt.date(year, month, day)
                return f"{day:02d}/{month:02d}/{year:04d}"
        except ValueError:
            return None
    return None


def _all_dates_in_line(text: str) -> list[str]:
    found: list[str] = []
    for pat in (_NUMERIC_DATE_RE, _TEXT_DATE_RE):
        for m in pat.finditer(text):
            norm = _normalize_date_token(m.group(0))
            if norm and norm not in found:
                found.append(norm)
    return found


def _is_valid_recipient(candidate: str, line_text: str) -> bool:
    if not candidate or _SIGNATORY_MARKER_RE.search(line_text) or _NON_RECIPIENT_HINT_RE.search(candidate):
        return False
    if any(ch.isdigit() for ch in candidate):
        return False
    return _is_valid_name_candidate(candidate)


def _extract_recipient(
    lines: list[OcrLine],
) -> tuple[FieldExtraction, list[dict[str, object]], list[str]]:
    candidates: list[tuple[int, str, float, str]] = []  # (priority, val, conf, reason)
    reasons: list[str] = []

    for idx, line in enumerate(lines):
        text = line.text.strip()
        prev_sig = idx > 0 and bool(_SIGNATORY_MARKER_RE.search(lines[idx - 1].text))
        if _SIGNATORY_MARKER_RE.search(text) or prev_sig:
            continue

        # 1) Explicit recipient label ("Recipient: ..." / "Name: ...")
        m_lbl = _RECIPIENT_LABELED_RE.match(text)
        if m_lbl:
            raw_val = m_lbl.group(1).strip()
            if not raw_val and idx + 1 < len(lines):
                nxt = lines[idx + 1]
                if not _SIGNATORY_MARKER_RE.search(nxt.text):
                    raw_val = nxt.text.strip()
                    conf = nxt.mean_conf
                else:
                    conf = line.mean_conf
            else:
                conf = line.mean_conf
            raw_val = _RECIPIENT_STOP_RE.split(raw_val, maxsplit=1)[0].strip()
            cleaned = _clean_name_text(raw_val)
            if _is_valid_recipient(cleaned, text):
                candidates.append((2, cleaned, conf, "recipient_label"))
                continue

        # 2) Phrase anchor ("This is to certify that <Name>" / "Awarded to <Name>")
        m_phr = _RECIPIENT_PHRASE_RE.search(text)
        if m_phr:
            raw_tail = m_phr.group(1).strip()
            conf = line.mean_conf
            if not raw_tail and idx + 1 < len(lines):
                nxt = lines[idx + 1]
                if not _SIGNATORY_MARKER_RE.search(nxt.text):
                    raw_tail = nxt.text.strip()
                    conf = nxt.mean_conf
            raw_tail = _RECIPIENT_STOP_RE.split(raw_tail, maxsplit=1)[0].strip()
            cleaned = _clean_name_text(raw_tail)
            if _is_valid_recipient(cleaned, text):
                candidates.append((1, cleaned, conf, "recipient_phrase"))

    if not candidates:
        return (
            FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_recipient_match"),
            [],
            reasons,
        )

    # Deduplicate preserving order while spotting genuine conflicting recipient names
    unique: list[tuple[int, str, float, str]] = []
    seen_low: set[str] = set()
    for prio, val, conf, rsn in sorted(candidates, key=lambda x: (-x[0], -x[2])):
        if val.lower() not in seen_low:
            seen_low.add(val.lower())
            unique.append((prio, val, conf, rsn))

    best_prio, best_val, best_conf, best_reason = unique[0]
    conflicts: list[dict[str, object]] = []
    if len(unique) > 1:
        reasons.append("certificate:ambiguous_recipient_name")
        for _, alt_val, _, alt_rsn in unique[1:]:
            conflicts.append({"value": alt_val, "reason": alt_rsn})
        return (
            FieldExtraction(
                value=best_val,
                confidence=best_conf,
                status="abstained",
                reason="ambiguous_recipient_name",
            ),
            conflicts,
            reasons,
        )

    return (
        FieldExtraction(value=best_val, confidence=best_conf, status="extracted", reason=best_reason),
        conflicts,
        reasons,
    )


def _extract_dates(
    lines: list[OcrLine],
) -> tuple[FieldExtraction, FieldExtraction, dict[str, list[dict[str, object]]], list[str]]:
    """Extract certificate.date and person.date_of_birth with strict semantic isolation."""
    dob_cands: list[tuple[str, float, int]] = []
    cert_date_cands: list[tuple[int, str, float, int, str]] = []  # (prio, val, conf, idx, reason)
    unlabelled_cands: list[tuple[str, float, int]] = []
    reasons: list[str] = []
    conflicts: dict[str, list[dict[str, object]]] = {}

    for idx, line in enumerate(lines):
        text = line.text
        dates = _all_dates_in_line(text)
        if not dates:
            continue

        has_dob = bool(_DOB_CONTEXT_RE.search(text))
        has_cert_date = bool(_CERT_DATE_CONTEXT_RE.search(text))
        has_expiry = bool(_EXPIRY_DATE_CONTEXT_RE.search(text))

        # Support multiple labeled dates on the same line by splitting at label clauses when both appear.
        if has_dob and (has_cert_date or has_expiry):
            # Split around label boundaries so each date retains its own anchor clause
            parts = re.split(
                r"(?=\b(?:date\s*of\s*birth|d\.o\.b\.?|dob|date\s+of\s+(?:issue|completion|award)|issued?\s+on|completed\s+on|awarded\s+on|valid\s+(?:until|till))\b)",
                text,
                flags=re.IGNORECASE,
            )
            for part in parts:
                part_dates = _all_dates_in_line(part)
                if not part_dates:
                    continue
                if _DOB_CONTEXT_RE.search(part):
                    dob_cands.append((part_dates[0], line.mean_conf, idx))
                elif _CERT_DATE_CONTEXT_RE.search(part) and not _EXPIRY_DATE_CONTEXT_RE.search(part):
                    prio = 3 if re.search(r"issue|award", part, re.IGNORECASE) else 2
                    cert_date_cands.append((prio, part_dates[0], line.mean_conf, idx, "certificate_date_label"))
            continue

        if has_dob:
            dob_cands.append((dates[0], line.mean_conf, idx))
        elif has_cert_date:
            low_t = text.lower()
            prio = 3 if ("issue" in low_t or "award" in low_t) else (2 if "complet" in low_t else 1)
            cert_date_cands.append((prio, dates[0], line.mean_conf, idx, "certificate_date_label"))
        elif not has_expiry:
            unlabelled_cands.append((dates[0], line.mean_conf, idx))

    # Build person.date_of_birth STRICTLY from explicit DOB labels
    unique_dob: list[tuple[str, float]] = []
    seen_dob: set[str] = set()
    for val, conf, _ in dob_cands:
        if val not in seen_dob:
            seen_dob.add(val)
            unique_dob.append((val, conf))

    if not unique_dob:
        dob_res = FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_explicit_dob_label")
    elif len(unique_dob) > 1:
        reasons.append("person.date_of_birth:ambiguous_dob_dates")
        conflicts["person.date_of_birth"] = [{"value": v, "reason": "dob_label"} for v, _ in unique_dob[1:]]
        dob_res = FieldExtraction(
            value=None,
            confidence=unique_dob[0][1],
            status="abstained",
            reason="ambiguous_dob_dates",
        )
    else:
        dob_res = FieldExtraction(
            value=unique_dob[0][0],
            confidence=unique_dob[0][1],
            status="extracted",
            reason="explicit_dob_label",
        )

    # Build certificate.date strictly from certificate date anchors; flag unlabelled/conflicting dates
    unique_cert: list[tuple[int, str, float, str]] = []
    seen_cert: set[str] = set()
    for prio, val, conf, _, rsn in sorted(cert_date_cands, key=lambda x: (-x[0], -x[2])):
        if val not in seen_cert:
            seen_cert.add(val)
            unique_cert.append((prio, val, conf, rsn))

    if len(unique_cert) == 1:
        _, val, conf, rsn = unique_cert[0]
        cert_date_res = FieldExtraction(value=val, confidence=conf, status="extracted", reason=rsn)
    elif len(unique_cert) > 1:
        _, best_val, best_conf, best_rsn = unique_cert[0]
        # Distinct completion & issue dates (both labeled) retain the issue date as primary and require review
        reasons.append("certificate.date:multiple_labeled_dates")
        conflicts["certificate.date"] = [
            {"value": v, "reason": r} for _, v, _, r in unique_cert[1:]
        ]
        cert_date_res = FieldExtraction(
            value=best_val,
            confidence=best_conf,
            status="abstained",
            reason="multiple_labeled_dates",
        )
    elif unlabelled_cands:
        # Never treat unlabelled dates as DOB; mark certificate date uncertain/review rather than guessing silently.
        unique_unlab: list[tuple[str, float]] = []
        seen_u: set[str] = set()
        for val, conf, _ in unlabelled_cands:
            if val not in seen_u:
                seen_u.add(val)
                unique_unlab.append((val, conf))
        reasons.append("certificate.date:unlabelled_date_requires_review")
        if len(unique_unlab) > 1:
            conflicts["certificate.date"] = [
                {"value": v, "reason": "unlabelled_date"} for v, _ in unique_unlab[1:]
            ]
        cert_date_res = FieldExtraction(
            value=None if len(unique_unlab) > 1 else unique_unlab[0][0],
            confidence=unique_unlab[0][1],
            status="abstained",
            reason="unlabelled_date_requires_review",
        )
    else:
        cert_date_res = FieldExtraction(
            value=None,
            confidence=0.0,
            status="not_found",
            reason="no_certificate_date_match",
        )

    return cert_date_res, dob_res, conflicts, reasons


def _extract_certificate_number(lines: list[OcrLine]) -> FieldExtraction:
    for idx, line in enumerate(lines):
        text = line.text.strip()
        m = _CERT_NUMBER_RE.search(text)
        if m:
            tok = m.group(1).strip(".,;:")
            if any(ch.isdigit() for ch in tok):
                return FieldExtraction(
                    value=tok,
                    confidence=line.mean_conf,
                    status="extracted",
                    reason="certificate_number_label",
                )
        if _CERT_NUMBER_LABEL_ONLY_RE.match(text) and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            nxt_tok = nxt.text.strip().split()[0] if nxt.text.strip() else ""
            if _SERIAL_TOKEN_RE.match(nxt_tok) and any(ch.isdigit() for ch in nxt_tok):
                return FieldExtraction(
                    value=nxt_tok,
                    confidence=nxt.mean_conf,
                    status="extracted",
                    reason="certificate_number_next_line",
                )
    return FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_certificate_number")


def _extract_education_and_issuer(
    lines: list[OcrLine],
) -> tuple[FieldExtraction, FieldExtraction, FieldExtraction, FieldExtraction]:
    institution: FieldExtraction | None = None
    qualification: FieldExtraction | None = None
    department: FieldExtraction | None = None
    issuer: FieldExtraction | None = None

    qual_cand: tuple[int, FieldExtraction] | None = None  # (priority: 2=explicit label, 1=phrase)

    for idx, line in enumerate(lines):
        text = line.text.strip()
        if not text:
            continue

        # Issuing organization / signatory (kept distinct from education.institution)
        if issuer is None:
            m_iss = _ISSUED_BY_RE.match(text)
            if m_iss:
                val = m_iss.group(1).strip(" .,-:")
                if val and not _DOB_CONTEXT_RE.search(val):
                    issuer = FieldExtraction(
                        value=val,
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="issued_by_label",
                    )
            else:
                m_sig = _SIGNATORY_LINE_RE.match(text)
                if m_sig:
                    val = m_sig.group(1).strip(" .,-:")
                    if val:
                        issuer = FieldExtraction(
                            value=val,
                            confidence=line.mean_conf,
                            status="extracted",
                            reason="signatory_label",
                        )
                elif _ROLE_TITLE_RE.search(text) and len(text) <= 80:
                    issuer = FieldExtraction(
                        value=text,
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="signatory_role_title",
                    )

        # Educational institution (academic keywords or explicit Institution label)
        if institution is None:
            m_inst = _EXPLICIT_INST_RE.match(text)
            if m_inst:
                val = m_inst.group(1).strip(" .,-:")
                if val:
                    institution = FieldExtraction(
                        value=val,
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="institution_label",
                    )
            elif (
                _EDUCATIONAL_INST_RE.search(text)
                and not _ISSUED_BY_RE.match(text)
                and not _SIGNATORY_MARKER_RE.search(text)
                and not _RECIPIENT_PHRASE_RE.search(text)
                and not re.search(r"certificate\s+of\b", text, re.IGNORECASE)
                and len(text) <= 100
            ):
                institution = FieldExtraction(
                    value=text.strip(" .,-:"),
                    confidence=line.mean_conf,
                    status="extracted",
                    reason="educational_institution_line",
                )

        # Department / field of study
        if department is None:
            m_dept = _EXPLICIT_DEPT_RE.match(text)
            if m_dept:
                val = m_dept.group(1).strip(" .,-:")
                if val:
                    department = FieldExtraction(
                        value=val,
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="department_label",
                    )

        # Qualification / Degree / Diploma / Certification (explicit labels outrank banner/phrase hits)
        m_qual = _EXPLICIT_QUAL_RE.match(text)
        if m_qual:
            raw_q = m_qual.group(1).strip(" .,-:")
            is_cert_course = bool(re.match(r"^(?:professional\s+)?certificate\s+in\b", raw_q, re.IGNORECASE))
            m_sub_dept = _DEPT_IN_TAIL_RE.search(raw_q)
            if m_sub_dept and not is_cert_course:
                q_head = raw_q[: m_sub_dept.start()].strip(" .,-:")
                qual_cand = (
                    2,
                    FieldExtraction(
                        value=q_head or raw_q,
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="qualification_label",
                    ),
                )
                if department is None:
                    department = FieldExtraction(
                        value=m_sub_dept.group(1).strip(" .,-:"),
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="qualification_in_department",
                    )
            elif raw_q:
                qual_cand = (
                    2,
                    FieldExtraction(
                        value=raw_q,
                        confidence=line.mean_conf,
                        status="extracted",
                        reason="qualification_label",
                    ),
                )
        elif qual_cand is None and not re.search(r"\bdiploma\s+certificate\b|\bdegree\s+certificate\b", text, re.IGNORECASE):
            m_deg = _DEGREE_PHRASE_RE.search(text)
            if m_deg:
                raw_deg = m_deg.group(1).strip(" .,-:")
                is_cert_course = bool(re.match(r"^(?:professional\s+)?certificate\s+in\b", raw_deg, re.IGNORECASE))
                m_sub_dept = _DEPT_IN_TAIL_RE.search(raw_deg)
                if m_sub_dept and not is_cert_course:
                    q_head = raw_deg[: m_sub_dept.start()].strip(" .,-:")
                    qual_cand = (
                        1,
                        FieldExtraction(
                            value=q_head or raw_deg,
                            confidence=line.mean_conf,
                            status="extracted",
                            reason="degree_phrase",
                        ),
                    )
                    if department is None:
                        department = FieldExtraction(
                            value=m_sub_dept.group(1).strip(" .,-:"),
                            confidence=line.mean_conf,
                            status="extracted",
                            reason="degree_in_department",
                        )
                else:
                    qual_cand = (
                        1,
                        FieldExtraction(
                            value=raw_deg,
                            confidence=line.mean_conf,
                            status="extracted",
                            reason="degree_phrase",
                        ),
                    )
                    tail = text[m_deg.end() :]
                    m_tail_dept = _DEPT_IN_TAIL_RE.match(tail.lstrip())
                    if department is None and m_tail_dept:
                        department = FieldExtraction(
                            value=m_tail_dept.group(1).strip(" .,-:"),
                            confidence=line.mean_conf,
                            status="extracted",
                            reason="degree_following_department",
                        )

    qualification = qual_cand[1] if qual_cand is not None else None

    # For professional certificates with no Issued By / Signatory label, allow explicit non-academic issuer org lines only
    if issuer is None:
        for line in lines:
            text = line.text.strip()
            if (
                _TRAINING_ORG_RE.search(text)
                and not _RECIPIENT_PHRASE_RE.search(text)
                and not _EXPLICIT_QUAL_RE.match(text)
                and not (institution is not None and text.lower() == (institution.value or "").lower())
                and len(text) <= 90
            ):
                issuer = FieldExtraction(
                    value=text.strip(" .,-:"),
                    confidence=line.mean_conf,
                    status="extracted",
                    reason="issuing_org_line",
                )
                break

    return (
        institution or FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_institution_match"),
        qualification or FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_qualification_match"),
        department or FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_department_match"),
        issuer or FieldExtraction(value=None, confidence=0.0, status="not_found", reason="no_issuer_match"),
    )


def extract_certificate_fields(lines: list[OcrLine]) -> CertificateExtractionResult:
    """Deterministically extract certificate fields with strict date and signatory guardrails."""
    recipient, recip_conflicts, recip_reasons = _extract_recipient(lines)
    cert_date, dob, date_conflicts, date_reasons = _extract_dates(lines)
    cert_number = _extract_certificate_number(lines)
    institution, qualification, department, issuer = _extract_education_and_issuer(lines)

    conflicts: dict[str, list[dict[str, object]]] = {}
    if recip_conflicts:
        conflicts["person.name"] = recip_conflicts
    conflicts.update(date_conflicts)

    fields: dict[str, FieldExtraction] = {
        "person.name": recipient,
        "education.institution": institution,
        "education.qualification": qualification,
        "education.department": department,
        "certificate.date": cert_date,
        "certificate.number": cert_number,
        "certificate.issuer": issuer,
        "person.date_of_birth": dob,
    }
    return CertificateExtractionResult(
        fields=fields,
        review_reasons=recip_reasons + date_reasons,
        conflicting_candidates=conflicts,
    )
