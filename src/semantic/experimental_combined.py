"""Strategy A (Deterministic baseline) and Strategy C (GLiNER + Deterministic guardrails)."""

from __future__ import annotations

import datetime as dt
import re
import time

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
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"
    r"|(?<!\d)\+?\d{1,3}[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{4}(?!\d)"
)
_PIN_OR_ADDR_HINT_RE = re.compile(
    r"\b\d{6}\b|\bsector\b|\broad\b|\bstreet\b|\bnagar\b|\blane\b|\bcolony\b|\bmaharashtra\b|\bkarnataka\b",
    re.IGNORECASE,
)
_YEAR_4_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_EXPERIENCE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\+?\s*(?:years?|yrs?|months?|mos?)\b", re.IGNORECASE
)

_SECTION_MAP = (
    (re.compile(r"^\s*(?:contact(?:\s+details|\s+info)?)\s*[.:\-]?\s*$", re.IGNORECASE), "contact"),
    (re.compile(r"^\s*(?:work\s+experience|experience|employment(?:\s+history)?)\s*[.:\-]?\s*$", re.IGNORECASE), "experience"),
    (re.compile(r"^\s*(?:education|academic\s+background|academics)\s*[.:\-]?\s*$", re.IGNORECASE), "education"),
    (re.compile(r"^\s*(?:technical\s+)?skills\s*[.:\-]?\s*$", re.IGNORECASE), "skills"),
    (re.compile(r"^\s*(?:career\s+objective|objective|summary|profile)\s*[.:\-]?\s*$", re.IGNORECASE), "objective"),
    (re.compile(r"^\s*(?:key\s+)?projects?(?:\s+summary)?\s*[.:\-]?\s*$", re.IGNORECASE), "projects"),
    (
        re.compile(
            r"^\s*(?:certifications?(?:\s*(?:&|and)\s*workshops?)?|workshops?(?:\s*(?:&|and)\s*certifications?)?|licenses?(?:\s*(?:&|and)\s*certifications?)?)\s*[.:\-]?\s*$",
            re.IGNORECASE,
        ),
        "certifications",
    ),
    (
        re.compile(
            r"^\s*(?:awards?(?:\s*(?:&|and)\s*(?:honors?|achievements?))?|honors?|achievements?)\s*[.:\-]?\s*$",
            re.IGNORECASE,
        ),
        "awards",
    ),
)

_RESUME_ANCHOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("person.name", re.compile(r"^\s*(?:full\s+|candidate\s+)?name\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("person.address", re.compile(r"^\s*(?:residential\s+)?address\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("person.gender", re.compile(r"^\s*(?:gender|sex)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("employment.designation", re.compile(r"^\s*(?:designation|role|position|job\s*title)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("employment.company", re.compile(r"^\s*(?:company|employer|organization)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("employment.experience", re.compile(r"^\s*(?:total\s+experience|work\s+experience|experience)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("education.qualification", re.compile(r"^\s*(?:qualification|degree)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("education.department", re.compile(r"^\s*(?:department|branch|major|specialization)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
    ("education.institution", re.compile(r"^\s*(?:institution|college|university|institute|school)\s*[:\-]\s*(.+)$", re.IGNORECASE)),
)

_LABEL_NOISE_WORDS = {
    "email",
    "e-mail",
    "phone",
    "mobile",
    "dob",
    "d.o.b",
    "gender",
    "sex",
    "address",
    "name",
    "role",
    "designation",
    "company",
    "employer",
    "degree",
    "qualification",
    "department",
    "institution",
    "college",
    "university",
    "experience",
    "total experience",
    "work experience",
    "education",
    "academic background",
    "career objective",
    "skills",
    "contact",
    "project",
    "projects",
    "key projects",
    "awards",
    "certification",
    "certifications",
    "workshops",
    "profile",
}
_SYNTH_WATERMARK_RE = re.compile(
    r"\b(?:synthetic\s+(?:held[\-\s]*out|document|resume|aadhaar|pan|fixture|test|sample|eval)"
    r"|held[\-\s]*out\s+synthetic|fictional\s+test\s+data|not\s+a\s+real\s+(?:person|id)"
    r"|invalid\s+document|no\s+real\s+p[il1]{2}|test\s+resume|sample\s+fixture)\b",
    re.IGNORECASE,
)
_INSTITUTION_HINT_RE = re.compile(
    r"\b(?:university|college|institute|polytechnic|academy|school)\b",
    re.IGNORECASE,
)
_COMPANY_HINT_RE = re.compile(
    r"\b(?:pvt|ltd|limited|inc|corp|llc|llp|labs?|systems?|solutions?|tech(?:nologies)?|"
    r"analytics|works|infotech|fintech|software|metrics|warehousing|studio|group)\b",
    re.IGNORECASE,
)
_ROLE_HINT_RE = re.compile(
    r"\b(?:engineer|developer|analyst|manager|architect|scientist|lead|consultant|intern|director|specialist)\b",
    re.IGNORECASE,
)
_LEADING_DATE_RANGE_RE = re.compile(
    r"^\s*(?:"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}"
    r"(?:\s*[-–—to]+\s*(?:present|current|now|(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?(?:19|20)\d{2}))?"
    r"|\d{2}[/-]\d{2}[/-]\d{4}(?:\s*[-–—to]+\s*\d{2}[/-]\d{2}[/-]\d{4})?"
    r")\b[\s,:\-|]*",
    re.IGNORECASE,
)
_TRAILING_DURATION_RE = re.compile(
    r"\s*\(\s*(\d+(?:\.\d+)?\+?\s*(?:years?|yrs?|months?|mos?))\s*\)\s*$",
    re.IGNORECASE,
)
_NON_DOB_RESUME_CONTEXT_RE = re.compile(
    r"\b(?:issue|download|print|generated|enrol?ment|valid|updated?|completed|release[d]?|certified|workshop|awarded|created)\b",
    re.IGNORECASE,
)
_ROLE_AT_COMPANY_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /&.\-]{1,45})\s+at\s+([A-Za-z][A-Za-z0-9 &.,\-]{1,65})$")
_DEGREE_IN_DEPT_RE = re.compile(
    r"^(Master\s+of\s+[A-Za-z]+|Bachelor\s+of\s+[A-Za-z]+|B[.\-\s]*Tech|M[.\-\s]*Tech|B[.\-\s]*E\.?|M[.\-\s]*E\.?|B[.\-\s]*Sc\.?|M[.\-\s]*Sc\.?|MCA|BCA|MBA|Diploma(?:\s+in\s+[A-Za-z ]+)?)"
    r"(?:\s+in\s+([A-Za-z &]+?))?(?:\s*\([^)]*\))?$",
    re.IGNORECASE,
)


def _normalize_degree_label(raw_deg: str) -> str:
    """Normalize punctuation variants introduced by OCR on standard degrees (e.g. M-Tech -> M.Tech)."""
    s = re.sub(r"\s+", " ", raw_deg.strip())
    s = re.sub(r"^(B|M)[.\-\s]*Tech$", lambda m: f"{m.group(1).upper()}.Tech", s, flags=re.IGNORECASE)
    s = re.sub(r"^(B|M)[.\-\s]*E\.?$", lambda m: f"{m.group(1).upper()}.E.", s, flags=re.IGNORECASE)
    s = re.sub(r"^(B|M)[.\-\s]*Sc\.?$", lambda m: f"{m.group(1).upper()}.Sc.", s, flags=re.IGNORECASE)
    return s


def _is_valid_phone_match(raw: str) -> bool:
    """Validate Indian/international phone digits while excluding unanchored 12-digit Aadhaar IDs."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 10 and digits[0] in "6789":
        return True
    if len(digits) == 11 and digits.startswith("0") and digits[1] in "6789":
        return True
    if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
        return True
    if "+" in raw and 10 <= len(digits) <= 13:
        return True
    return False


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


def _line_spans_with_sections(text: str) -> list[tuple[int, int, str, str]]:
    """Return (start_offset, end_offset, clean_line, section_name) in reading order."""
    entries: list[tuple[int, int, str, str]] = []
    section = "header"
    cursor = 0
    for raw in text.splitlines(keepends=True):
        stripped = raw.rstrip("\r\n")
        clean = stripped.strip()
        start = cursor + (len(stripped) - len(stripped.lstrip()))
        end = start + len(clean)
        cursor += len(raw)
        if not clean:
            continue
        matched_sec = None
        for sec_re, sec_name in _SECTION_MAP:
            if sec_re.match(clean):
                matched_sec = sec_name
                break
        if matched_sec is not None:
            section = matched_sec
        entries.append((start, end, clean, section))
    return entries


def _section_for_offset(
    line_entries: list[tuple[int, int, str, str]], char_start: int
) -> str:
    for ls, le, _, sec in line_entries:
        if ls <= char_start <= le:
            return sec
    return "header"


def _strip_leading_date_prefix(text: str) -> tuple[str, int]:
    """Strip a leading row date range and return (remainder, start_offset_delta)."""
    m = _LEADING_DATE_RANGE_RE.match(text)
    if not m:
        return text, 0
    rem = text[m.end() :]
    l_trim = len(rem) - len(rem.lstrip())
    return rem.strip(), m.end() + l_trim


def _parse_experience_segment(text: str) -> tuple[str, str | None, int | None, int | None]:
    """Parse leading date range and trailing (duration) within one experience row/line.

    Returns (core_role_company_text, duration_value, dur_rel_start, dur_rel_end).
    """
    body, body_delta = _strip_leading_date_prefix(text)
    dur_val: str | None = None
    dur_s: int | None = None
    dur_e: int | None = None
    m_dur = _TRAILING_DURATION_RE.search(body)
    if m_dur:
        dur_val = m_dur.group(1).strip()
        dur_s = body_delta + m_dur.start(1)
        dur_e = body_delta + m_dur.end(1)
        body = body[: m_dur.start()].strip()
    return body, dur_val, dur_s, dur_e


def _is_resume_anchor_line(clean: str) -> bool:
    if any(pat.match(clean) for _, pat in _RESUME_ANCHOR_PATTERNS):
        return True
    return bool(re.match(r"^\s*(?:phone|mobile|tel|contact)\s*[:\-]\s*(.+)$", clean, re.IGNORECASE))


def _set_found_field(
    found: dict[str, tuple[str, int, int, str, bool]],
    field: str,
    val: str,
    start: int,
    end: int,
    reason: str,
    is_heuristic: bool,
) -> None:
    """Record field candidate while letting explicit Key:Value anchors upgrade heuristics."""
    existing = found.get(field)
    if existing is None or (existing[4] and not is_heuristic):
        found[field] = (val, start, end, reason, is_heuristic)


def _extract_resume_deterministic_details(
    text: str,
) -> tuple[dict[str, tuple[str, int, int, str, bool]], int | None]:
    """Extract anchored Key:Value and section-structured resume fields.

    Returns (found_map, primary_experience_end_offset).
    """
    entries = _line_spans_with_sections(text)
    found: dict[str, tuple[str, int, int, str, bool]] = {}
    primary_exp_closed = False
    primary_exp_end_offset: int | None = None
    exp_consumed_until = -1

    for idx, (l_start, l_end, clean, section) in enumerate(entries):
        if _SYNTH_WATERMARK_RE.search(clean):
            continue

        # Multi-item pipe-separated contact bars in header/contact (e.g. Phone: ... | Email: ... | Address)
        if section in ("header", "contact") and "|" in clean:
            seg_cursor = 0
            for raw_seg in clean.split("|"):
                seg_stripped = raw_seg.strip()
                seg_lead = len(raw_seg) - len(raw_seg.lstrip())
                seg_abs_start = l_start + seg_cursor + seg_lead
                seg_cursor += len(raw_seg) + 1
                if not seg_stripped:
                    continue
                matched_seg = False
                for fld, pat in _RESUME_ANCHOR_PATTERNS:
                    m = pat.match(seg_stripped)
                    if not m:
                        continue
                    val = m.group(1).strip()
                    if val and fld != "person.name":
                        vs = seg_abs_start + m.start(1)
                        _set_found_field(found, fld, val, vs, vs + len(val), "anchored_resume_label", False)
                    matched_seg = True
                    break
                if matched_seg:
                    continue
                pm_seg = re.match(r"^\s*(?:phone|mobile|tel|contact)\s*[:\-]\s*(.+)$", seg_stripped, re.IGNORECASE)
                if pm_seg and "person.phone" not in found:
                    pm = _PHONE_RE.search(pm_seg.group(1))
                    if pm and _is_valid_phone_match(pm.group(0)):
                        p_val = pm.group(0).strip()
                        ps = seg_abs_start + seg_stripped.find(p_val)
                        _set_found_field(found, "person.phone", p_val, ps, ps + len(p_val), "anchored_phone", False)
                    continue
                if (
                    "person.address" not in found
                    and ":" not in seg_stripped
                    and "@" not in seg_stripped
                    and not _PHONE_RE.search(seg_stripped)
                    and _PIN_OR_ADDR_HINT_RE.search(seg_stripped)
                ):
                    _set_found_field(
                        found,
                        "person.address",
                        seg_stripped,
                        seg_abs_start,
                        seg_abs_start + len(seg_stripped),
                        "section_address_hint",
                        True,
                    )
            continue

        # 1. Explicit Key: Value labels (authoritative deterministic matches)
        matched_anchor = False
        for fld, pat in _RESUME_ANCHOR_PATTERNS:
            m = pat.match(clean)
            if not m:
                continue
            val = m.group(1).strip()
            if not val:
                continue
            if fld == "person.gender":
                norm_g = _match_gender_token(val)
                if norm_g is None:
                    continue
                val = norm_g
            elif fld == "person.name":
                cleaned = _clean_name_text(val)
                if not _is_valid_name_candidate(cleaned):
                    continue
                val = cleaned
            elif fld == "employment.experience":
                if not _EXPERIENCE_RE.search(val):
                    continue
            v_start = l_start + m.start(1)
            v_end = v_start + len(m.group(1).strip())
            _set_found_field(found, fld, val, v_start, v_end, "anchored_resume_label", False)
            matched_anchor = True
            break
        if matched_anchor:
            continue

        # Inline Phone / Mobile anchor (handles +91 and local formats safely)
        pm_line = re.match(r"^\s*(?:phone|mobile|tel|contact)\s*[:\-]\s*(.+)$", clean, re.IGNORECASE)
        if pm_line and "person.phone" not in found:
            pm = _PHONE_RE.search(pm_line.group(1))
            if pm and _is_valid_phone_match(pm.group(0)):
                p_val = pm.group(0).strip()
                ps = l_start + clean.find(p_val)
                _set_found_field(found, "person.phone", p_val, ps, ps + len(p_val), "anchored_phone", False)
            continue

        # 2. Unlabeled structured lines constrained by section context
        if section == "header":
            if (
                "person.name" not in found
                and ":" not in clean
                and "@" not in clean
                and not _PHONE_RE.search(clean)
                and not _PIN_OR_ADDR_HINT_RE.search(clean)
                and not _INSTITUTION_HINT_RE.search(clean)
            ):
                cleaned_n = _clean_name_text(clean)
                if _is_valid_name_candidate(cleaned_n):
                    _set_found_field(
                        found,
                        "person.name",
                        cleaned_n,
                        l_start,
                        l_end,
                        "header_name_line",
                        True,
                    )
            elif (
                "person.address" not in found
                and ":" not in clean
                and "@" not in clean
                and not _PHONE_RE.search(clean)
                and _PIN_OR_ADDR_HINT_RE.search(clean)
            ):
                _set_found_field(found, "person.address", clean, l_start, l_end, "section_address_hint", True)

        elif section == "contact":
            if (
                "person.address" not in found
                and ":" not in clean
                and "@" not in clean
                and not _PHONE_RE.search(clean)
                and _PIN_OR_ADDR_HINT_RE.search(clean)
            ):
                _set_found_field(found, "person.address", clean, l_start, l_end, "section_address_hint", True)

        elif section == "experience":
            if idx <= exp_consumed_until or any(sec_re.match(clean) for sec_re, _ in _SECTION_MAP):
                continue
            if primary_exp_closed:
                continue

            core_body, dur_val, dur_s, dur_e = _parse_experience_segment(clean)
            body_no_date, body_delta = _strip_leading_date_prefix(clean)

            m_at = _ROLE_AT_COMPANY_RE.match(core_body)
            if m_at:
                role_v = m_at.group(1).strip()
                comp_v = m_at.group(2).strip()
                rs = l_start + body_delta + m_at.start(1)
                cs = l_start + body_delta + m_at.start(2)
                _set_found_field(
                    found,
                    "employment.designation",
                    role_v,
                    rs,
                    rs + len(role_v),
                    "section_role_at_company",
                    True,
                )
                _set_found_field(
                    found,
                    "employment.company",
                    comp_v,
                    cs,
                    cs + len(comp_v),
                    "section_role_at_company",
                    True,
                )
                if dur_val is not None and dur_s is not None and dur_e is not None:
                    _set_found_field(
                        found,
                        "employment.experience",
                        dur_val,
                        l_start + dur_s,
                        l_start + dur_e,
                        "section_experience_row_duration",
                        True,
                    )
                primary_exp_closed = True
                primary_exp_end_offset = l_end
                exp_consumed_until = idx
                continue

            # Multi-line primary experience block: Role line -> Company line -> optional Date/Duration line
            if (
                core_body
                and len(core_body.split()) <= 7
                and ":" not in core_body
                and "@" not in core_body
                and "|" not in core_body
                and idx + 1 < len(entries)
            ):
                n_start, n_end, n_clean, n_sec = entries[idx + 1]
                if (
                    n_sec == "experience"
                    and not _SYNTH_WATERMARK_RE.search(n_clean)
                    and not any(sec_re.match(n_clean) for sec_re, _ in _SECTION_MAP)
                    and not _is_resume_anchor_line(n_clean)
                ):
                    next_core, next_dur, next_ds, next_de = _parse_experience_segment(n_clean)
                    next_no_date, next_delta = _strip_leading_date_prefix(n_clean)
                    has_line2_date_or_dur = False
                    l2_entry: tuple[int, int, str, str] | None = None
                    if idx + 2 < len(entries):
                        cand2 = entries[idx + 2]
                        if (
                            cand2[3] == "experience"
                            and not any(sec_re.match(cand2[2]) for sec_re, _ in _SECTION_MAP)
                            and (_LEADING_DATE_RANGE_RE.match(cand2[2]) or _EXPERIENCE_RE.search(cand2[2]))
                            and not _ROLE_AT_COMPANY_RE.match(cand2[2])
                        ):
                            has_line2_date_or_dur = True
                            l2_entry = cand2

                    if (
                        next_core
                        and 2 <= len(next_core) <= 80
                        and len(next_core.split()) <= 9
                        and ":" not in next_core
                        and "@" not in next_core
                        and "|" not in next_core
                        and not _ROLE_AT_COMPANY_RE.match(next_core)
                        and (
                            _COMPANY_HINT_RE.search(next_core)
                            or _ROLE_HINT_RE.search(core_body)
                            or has_line2_date_or_dur
                        )
                    ):
                        rs = l_start + body_delta + body_no_date.find(core_body)
                        cs = n_start + next_delta + next_no_date.find(next_core)
                        _set_found_field(
                            found,
                            "employment.designation",
                            core_body,
                            rs,
                            rs + len(core_body),
                            "section_multiline_role",
                            True,
                        )
                        _set_found_field(
                            found,
                            "employment.company",
                            next_core,
                            cs,
                            cs + len(next_core),
                            "section_multiline_company",
                            True,
                        )
                        if dur_val is not None and dur_s is not None and dur_e is not None:
                            _set_found_field(
                                found,
                                "employment.experience",
                                dur_val,
                                l_start + dur_s,
                                l_start + dur_e,
                                "section_experience_row_duration",
                                True,
                            )
                        elif next_dur is not None and next_ds is not None and next_de is not None:
                            _set_found_field(
                                found,
                                "employment.experience",
                                next_dur,
                                n_start + next_ds,
                                n_start + next_de,
                                "section_experience_row_duration",
                                True,
                            )
                        elif l2_entry is not None:
                            m_exp2 = _EXPERIENCE_RE.search(l2_entry[2])
                            if m_exp2:
                                _set_found_field(
                                    found,
                                    "employment.experience",
                                    m_exp2.group(0).strip(),
                                    l2_entry[0] + m_exp2.start(),
                                    l2_entry[0] + m_exp2.end(),
                                    "section_experience_row_duration",
                                    True,
                                )
                        last_idx = (idx + 2) if l2_entry is not None else (idx + 1)
                        exp_consumed_until = last_idx
                        primary_exp_closed = True
                        primary_exp_end_offset = entries[last_idx][1]

        elif section == "education":
            if any(sec_re.match(clean) for sec_re, _ in _SECTION_MAP):
                continue
            edu_body, edu_delta = _strip_leading_date_prefix(clean)
            if not edu_body:
                continue
            m_deg = _DEGREE_IN_DEPT_RE.match(edu_body)
            if m_deg:
                deg_v = _normalize_degree_label(m_deg.group(1))
                ds = l_start + edu_delta + m_deg.start(1)
                _set_found_field(
                    found,
                    "education.qualification",
                    deg_v,
                    ds,
                    ds + len(m_deg.group(1).strip()),
                    "section_degree_pattern",
                    True,
                )
                if m_deg.group(2):
                    dept_v = m_deg.group(2).strip()
                    dps = l_start + edu_delta + m_deg.start(2)
                    _set_found_field(
                        found,
                        "education.department",
                        dept_v,
                        dps,
                        dps + len(dept_v),
                        "section_degree_pattern",
                        True,
                    )
            elif "education.institution" not in found and _INSTITUTION_HINT_RE.search(edu_body):
                _set_found_field(
                    found,
                    "education.institution",
                    edu_body,
                    l_start + edu_delta,
                    l_start + edu_delta + len(edu_body),
                    "section_edu_institution",
                    True,
                )

    return found, primary_exp_end_offset


def _extract_resume_deterministic_fields(
    text: str,
) -> dict[str, tuple[str, int, int, str, bool]]:
    """Extract anchored Key:Value and section-structured resume fields."""
    found, _ = _extract_resume_deterministic_details(text)
    return found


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
            if _is_valid_phone_match(pm.group(0)):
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


def _validate_dob_span(
    span: SemanticSpan,
    full_text: str,
    line_entries: list[tuple[int, int, str, str]] | None = None,
) -> tuple[bool, str]:
    ctx_start = max(0, span.char_start - 35)
    ctx_end = min(len(full_text), span.char_end + 10)
    ctx = full_text[ctx_start:ctx_end]
    if (_NON_DOB_ANCHOR_RE.search(ctx) or _NON_DOB_RESUME_CONTEXT_RE.search(ctx)) and not _DOB_ANCHOR_RE.search(ctx):
        return False, "issue_or_download_date_context"
    if line_entries is not None and any(sec != "header" for _, _, _, sec in line_entries):
        sec = _section_for_offset(line_entries, span.char_start)
        if sec in ("experience", "education", "projects", "certifications", "awards", "skills") and not _DOB_ANCHOR_RE.search(ctx):
            return False, f"unanchored_date_in_resume_section({sec})"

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
    field: str,
    span: SemanticSpan,
    full_text: str,
    line_entries: list[tuple[int, int, str, str]] | None = None,
    primary_exp_end_offset: int | None = None,
) -> tuple[bool, str, str | None]:
    """Return (is_valid, status_reason, optional_normalized_value)."""
    raw = span.original_span.strip()
    if not raw or raw.lower() in _LABEL_NOISE_WORDS:
        return False, "label_token_noise", None

    # Reject multi-line spans that accidentally concatenate a trailing field label/section header.
    if "\n" in raw:
        parts = [p.strip() for p in raw.splitlines() if p.strip()]
        if len(parts) > 1 and any(p.lower() in _LABEL_NOISE_WORDS or ":" in p for p in parts):
            return False, "cross_label_multiline_span", None

    if field == "person.name":
        if line_entries is not None:
            sec = _section_for_offset(line_entries, span.char_start)
            if sec in ("experience", "education", "skills", "objective", "projects", "certifications", "awards"):
                return False, f"name_in_non_header_section({sec})", None
        cleaned = _clean_name_text(raw)
        if not _is_valid_name_candidate(cleaned):
            return False, "invalid_name_or_header_noise", None
        return True, "valid", cleaned

    if field == "person.date_of_birth":
        ok, reason = _validate_dob_span(span, full_text, line_entries=line_entries)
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
        if not _is_valid_phone_match(raw):
            return False, "invalid_phone_length_or_id_collision", None
        return True, "valid", raw

    if field == "person.address":
        if len(raw) < 6 or _EMAIL_RE.fullmatch(raw):
            return False, "invalid_address_span", None
        return True, "valid", raw

    if field in ("employment.company", "employment.designation", "employment.experience"):
        if line_entries is not None:
            sec = _section_for_offset(line_entries, span.char_start)
            if sec in ("projects", "certifications", "awards", "education", "skills"):
                return False, f"employment_span_in_non_employment_section({sec})", None

    if field == "employment.experience":
        if primary_exp_end_offset is not None and span.char_start > primary_exp_end_offset:
            return False, "secondary_experience_row_duration", None
        if not _EXPERIENCE_RE.search(raw) and not re.search(r"\d", raw):
            return False, "missing_duration_signal", None
        return True, "valid", raw

    if field == "education.institution":
        if line_entries is not None:
            sec = _section_for_offset(line_entries, span.char_start)
            if sec == "experience" and not _INSTITUTION_HINT_RE.search(raw):
                return False, "company_in_experience_section", None

    # Other open-schema semantic fields: basic anti-noise sanity checks
    if len(raw) < 2 or _EMAIL_RE.fullmatch(raw) or _FULL_DATE_RE.fullmatch(raw):
        return False, "implausible_semantic_span", None
    return True, "valid", raw


def _same_normalized_value(field: str, a: str | None, b: str | None) -> bool:
    """Return True when two candidate strings represent the same normalized value."""
    if not a or not b:
        return False
    na = re.sub(r"\s+", " ", a.strip()).lower()
    nb = re.sub(r"\s+", " ", b.strip()).lower()
    if na == nb:
        return True
    if field == "person.date_of_birth":
        return na.replace("-", "/") == nb.replace("-", "/")
    if field == "person.phone":
        return re.sub(r"[\s\-]+", "", na) == re.sub(r"[\s\-]+", "", nb)
    return False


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
            det_empty = self.deterministic.extract(
                text, ocr_confidence=ocr_confidence, active_fields=active_fields
            )
            return SemanticExtractionOutput(
                extractor_name=self.name,
                fields=det_empty.fields,
                manual_review_required=True,
                review_reasons=["empty_ocr_text"],
                latency_sec=round(time.perf_counter() - t0, 4),
            )

        gliner_out = self.gliner.extract(
            text, ocr_confidence=ocr_confidence, active_fields=active_fields
        )
        det_out = self.deterministic.extract(
            text, ocr_confidence=ocr_confidence, active_fields=active_fields
        )
        line_entries = _line_spans_with_sections(text)
        resume_anchors, primary_exp_end_offset = _extract_resume_deterministic_details(text)
        has_resume_sections = any(sec != "header" for _, _, _, sec in line_entries)

        results: dict[str, SemanticFieldResult] = {}
        review_reasons: list[str] = []

        for fld in active_fields:
            g_res = gliner_out.fields[fld]
            d_res = det_out.fields[fld]
            anchor = resume_anchors.get(fld)

            accepted_cand: SemanticSpan | None = None
            accepted_val: str | None = None
            rejected_reason = ""

            for cand in g_res.candidates:
                if cand.confidence < self.gliner.config.accept_threshold:
                    continue
                ok, reason, norm_val = _validate_candidate(
                    fld,
                    cand,
                    text,
                    line_entries=line_entries,
                    primary_exp_end_offset=primary_exp_end_offset,
                )
                if ok and norm_val is not None:
                    accepted_cand = cand
                    accepted_val = norm_val
                    break
                rejected_reason = reason

            # Resolve best deterministic candidate in priority order:
            # 1) explicit Key:Value resume anchor,
            # 2) strict regex/date/gender baseline (DOB suppressed in unanchored resume sections),
            # 3) layout/section anchor (e.g., header_name_line, section_*),
            # 4) generic name fallback (excluding email/address lines).
            det_val: str | None = None
            det_span: str | None = None
            det_start: int | None = None
            det_end: int | None = None
            det_reason = ""
            det_is_heuristic = False

            d_res_dob_valid = True
            if fld == "person.date_of_birth" and d_res.value is not None:
                d_start = d_res.char_start or 0
                d_end = d_res.char_end or (d_start + len(d_res.value))
                d_span = SemanticSpan(
                    canonical_field=fld,
                    original_span=d_res.original_span or d_res.value,
                    char_start=d_start,
                    char_end=d_end,
                    confidence=1.0,
                    raw_label="deterministic",
                )
                d_res_dob_valid, _ = _validate_dob_span(d_span, text, line_entries=line_entries)
                if has_resume_sections:
                    line_s = text.rfind("\n", 0, d_start) + 1
                    nl_e = text.find("\n", d_end)
                    line_e = len(text) if nl_e < 0 else nl_e
                    line_ctx = text[line_s:line_e]
                    if not _DOB_ANCHOR_RE.search(line_ctx):
                        d_res_dob_valid = False

            if anchor is not None and not anchor[4]:
                det_val, det_start, det_end, det_reason, det_is_heuristic = anchor
                det_span = text[det_start:det_end] if det_start is not None else det_val
            elif fld == "person.date_of_birth" and d_res.value is not None and d_res_dob_valid:
                det_val = d_res.value
                det_span = d_res.original_span
                det_start = d_res.char_start
                det_end = d_res.char_end
                det_reason = "deterministic_rule"
                det_is_heuristic = False
            elif fld in ("person.gender", "person.email", "person.phone") and d_res.value is not None:
                det_val = d_res.value
                det_span = d_res.original_span
                det_start = d_res.char_start
                det_end = d_res.char_end
                det_reason = "deterministic_rule"
                det_is_heuristic = False
            elif anchor is not None and anchor[4]:
                det_val, det_start, det_end, det_reason, det_is_heuristic = anchor
                det_span = text[det_start:det_end] if det_start is not None else det_val
            elif d_res.value is not None and (fld != "person.date_of_birth" and (fld != "person.name" or ("@" not in d_res.value and ":" not in d_res.value))):
                det_val = d_res.value
                det_span = d_res.original_span
                det_start = d_res.char_start
                det_end = d_res.char_end
                det_reason = "deterministic_rule"
                det_is_heuristic = False

            # Case 3 (Prompt 14): Both deterministic and semantic candidates present & agree.
            if det_val is not None and accepted_cand is not None and accepted_val is not None:
                if _same_normalized_value(fld, det_val, accepted_val):
                    results[fld] = SemanticFieldResult(
                        canonical_field=fld,
                        value=det_val,
                        original_span=det_span,
                        char_start=det_start,
                        char_end=det_end,
                        extractor_confidence=accepted_cand.confidence,
                        validation_status="valid",
                        manual_review_required=False,
                        ocr_confidence=ocr_confidence,
                        reason="agreed_deterministic_and_semantic",
                        deterministic_candidate=det_val,
                        semantic_candidate=accepted_val,
                        selected_source="agreed",
                        disagreement=False,
                        candidates=g_res.candidates,
                    )
                    continue

                # Cases 1 & 2 (Prompt 14): Disagreement -> deterministic remains authoritative,
                # both candidates preserved, and manual review explicitly required.
                review_reasons.append(f"{fld}:deterministic_semantic_disagreement")
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=det_val,
                    original_span=det_span,
                    char_start=det_start,
                    char_end=det_end,
                    extractor_confidence=accepted_cand.confidence,
                    validation_status="valid",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason="deterministic_semantic_disagreement",
                    deterministic_candidate=det_val,
                    semantic_candidate=accepted_val,
                    selected_source="deterministic",
                    disagreement=True,
                    candidates=g_res.candidates,
                )
                continue

            # Deterministic-only match (GLiNER missing, abstained, or failed guardrail validation)
            if det_val is not None:
                if anchor is not None and not anchor[4]:
                    needs_rev = False
                    reason = det_reason
                else:
                    needs_rev = True
                    reason = (
                        det_reason
                        if det_is_heuristic
                        else f"deterministic_fallback({rejected_reason or g_res.reason})"
                    )
                    review_reasons.append(
                        f"{fld}:{det_reason}"
                        if det_is_heuristic
                        else f"{fld}:fallback_to_deterministic"
                    )
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=det_val,
                    original_span=det_span,
                    char_start=det_start,
                    char_end=det_end,
                    extractor_confidence=1.0 if not needs_rev else 0.0,
                    validation_status="valid",
                    manual_review_required=needs_rev,
                    ocr_confidence=ocr_confidence,
                    reason=reason,
                    deterministic_candidate=det_val,
                    semantic_candidate=None,
                    selected_source="deterministic",
                    disagreement=False,
                    candidates=g_res.candidates,
                )
                continue

            # Semantic-only match (no deterministic candidate)
            if accepted_cand is not None:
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
                    deterministic_candidate=None,
                    semantic_candidate=accepted_val,
                    selected_source="semantic",
                    disagreement=False,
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
                    deterministic_candidate=None,
                    semantic_candidate=g_res.original_span,
                    selected_source="none",
                    disagreement=False,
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
                    deterministic_candidate=None,
                    semantic_candidate=g_res.original_span,
                    selected_source="none",
                    disagreement=False,
                    candidates=g_res.candidates,
                )

        return SemanticExtractionOutput(
            extractor_name=self.name,
            fields=results,
            manual_review_required=bool(review_reasons),
            review_reasons=review_reasons,
            latency_sec=round(time.perf_counter() - t0, 4),
        )
