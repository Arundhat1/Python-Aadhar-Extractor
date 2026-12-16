"""Indian Passport extraction with ICAO 9303 TD3 MRZ parsing, check digits, and date guardrails."""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from src.extraction.name import _clean_name_text, _is_valid_name_candidate
from src.extraction.types import FieldExtraction
from src.ocr.tesseract_engine import OcrLine

_CHECK_WEIGHTS = (7, 3, 1)
_INDIAN_PASSPORT_NO_RE = re.compile(r"^[A-Z][0-9]{7}$")
_MRZ_ALLOWED_RE = re.compile(r"^[A-Z0-9<]{44}$")

_NUMERIC_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})\b")
_DOB_ANCHOR_RE = re.compile(r"\b(?:date\s*of\s*birth|d\.o\.b\.?|dob)\b", re.IGNORECASE)
_ISSUE_ANCHOR_RE = re.compile(r"\b(?:date\s+of\s+issue|issue\s+date|issued\s+on)\b", re.IGNORECASE)
_EXPIRY_ANCHOR_RE = re.compile(
    r"\b(?:date\s+of\s+(?:expiry|expiration)|expiry\s+date|valid\s+(?:until|till|upto|up\s+to))\b",
    re.IGNORECASE,
)

_PASSPORT_NO_LABEL_RE = re.compile(
    r"(?:passport\s*(?:no\.?|number))\s*[:#\-]?\s*([A-Z0-9]{6,12})\b",
    re.IGNORECASE,
)
_NATIONALITY_LABEL_RE = re.compile(r"\bnationality\s*[:\-]\s*([A-Za-z]{2,20})\b", re.IGNORECASE)
_SURNAME_LABEL_RE = re.compile(r"^\s*surname\s*[:\-]\s*(.+)$", re.IGNORECASE)
_GIVEN_NAME_LABEL_RE = re.compile(r"^\s*given\s+names?(?:\s*\(s\))?\s*[:\-]\s*(.+)$", re.IGNORECASE)
_FULL_NAME_LABEL_RE = re.compile(r"^\s*(?:full\s+)?name\s*[:\-]\s*(.+)$", re.IGNORECASE)
_GENDER_LABEL_RE = re.compile(r"\b(?:sex|gender)\s*[:\-]\s*(female|male|transgender|other|f|m|x)\b", re.IGNORECASE)
_PLACE_OF_ISSUE_RE = re.compile(r"^\s*place\s+of\s+issue\s*[:\-]\s*(.+)$", re.IGNORECASE)
_ADDRESS_LABEL_RE = re.compile(r"^\s*(?:residential\s+)?address\s*[:\-]\s*(.+)$", re.IGNORECASE)
_ANY_PASSPORT_LABEL_RE = re.compile(
    r"^\s*(?:passport|type|country|nationality|surname|given|sex|gender|date\s+of|place\s+of|file\s+no)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MrzParseResult:
    """Result of parsing and validating two ICAO TD3 MRZ lines (without exposing PII in logs)."""

    detected: bool
    structural_valid: bool
    passport_check_valid: bool | None = None
    dob_check_valid: bool | None = None
    expiry_check_valid: bool | None = None
    optional_check_valid: bool | None = None
    composite_check_valid: bool | None = None
    indian_format_valid: bool | None = None
    passport_number: str | None = None
    full_name: str | None = None
    nationality: str | None = None
    dob_str: str | None = None
    dob_date: dt.date | None = None
    dob_century_ambiguous: bool = False
    gender: str | None = None
    expiry_str: str | None = None
    expiry_date: dt.date | None = None
    expiry_century_ambiguous: bool = False
    is_expired: bool | None = None
    line1_length: int = 0
    line2_length: int = 0
    raw_mrz_lines: tuple[str, ...] = ()
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PassportExtractionResult:
    """Unified deterministic + MRZ extraction outcome for an Indian passport."""

    fields: dict[str, FieldExtraction]
    mrz: MrzParseResult
    is_expired: bool | None = None
    review_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    conflicting_candidates: dict[str, list[dict[str, object]]] = field(default_factory=dict)


def _mrz_char_value(ch: str) -> int | None:
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    if ch == "<":
        return 0
    return None


def compute_mrz_check_digit(data: str) -> str:
    """Compute ICAO 9303 modulo-10 check digit over [A-Z0-9<] using weights 7, 3, 1."""
    total = 0
    for idx, ch in enumerate(data):
        val = _mrz_char_value(ch)
        if val is None:
            raise ValueError(f"Invalid MRZ character in check-digit input: {ch!r}")
        total += val * _CHECK_WEIGHTS[idx % 3]
    return str(total % 10)


def verify_mrz_check_digit(data: str, check_char: str) -> bool:
    """Verify a single ICAO check digit strictly (never repairs)."""
    if len(check_char) != 1 or not ("0" <= check_char <= "9"):
        return False
    try:
        return compute_mrz_check_digit(data) == check_char
    except ValueError:
        return False


def resolve_mrz_yymmdd(
    yymmdd: str,
    *,
    kind: str,  # "dob" | "expiry"
    reference_date: dt.date | None = None,
) -> tuple[dt.date | None, str | None, bool, str | None]:
    """Resolve YYMMDD into calendar date with an explicit documented century policy.

    Policy:
    - Expiry dates: Passports rarely span beyond [ref_year - 75, ref_year + 15]. We choose
      `2000 + yy` when `<= ref_year + 15`, else `1900 + yy`. Years inside the transition
      window `(ref_year + 15, ref_year + 25]` are marked `century_ambiguous=True` for review.
    - Birth dates (DOB): DOB cannot lie in the future. Years with `2000 + yy > ref_year`
      unambiguously resolve to `1900 + yy`. When `2000 + yy <= ref_year`, `2000 + yy` is
      selected if `1900 + yy` would make the holder > 90 years old; if `1900 + yy` lies in
      a plausible living centenarian overlap `[90..108]` years old (`<= 108` yrs), we still
      resolve conservatively to `2000 + yy` (or `1900 + yy` when year==ref_year) and mark
      `century_ambiguous=True` so human review confirms the century when 4-digit text is absent.
    """
    if len(yymmdd) != 6 or not yymmdd.isdigit():
        return None, None, False, "invalid_yymmdd_digits"
    today = reference_date or dt.date.today()
    yy = int(yymmdd[0:2])
    mm = int(yymmdd[2:4])
    dd = int(yymmdd[4:6])

    if kind == "expiry":
        cutoff_hi = today.year + 15
        year = 2000 + yy if (2000 + yy) <= cutoff_hi else 1900 + yy
        ambiguous = (cutoff_hi < (2000 + yy) <= today.year + 25)
        try:
            d_obj = dt.date(year, mm, dd)
            return d_obj, d_obj.strftime("%d/%m/%Y"), ambiguous, None
        except ValueError:
            return None, None, False, "invalid_calendar_date"

    # DOB century resolution
    y2000 = 2000 + yy
    y1900 = 1900 + yy
    ambiguous = False
    if y2000 > today.year:
        year = y1900
    else:
        try:
            cand2000 = dt.date(y2000, mm, dd)
        except ValueError:
            cand2000 = None
        if cand2000 is not None and cand2000 > today:
            year = y1900
        else:
            age_if_1900 = today.year - y1900
            if age_if_1900 <= 108:
                # Could plausibly be an elderly holder born ~1918-1926 OR a child born 2018-2026
                ambiguous = True
            year = y2000

    try:
        d_obj = dt.date(year, mm, dd)
        return d_obj, d_obj.strftime("%d/%m/%Y"), ambiguous, None
    except ValueError:
        return None, None, False, "invalid_calendar_date"


def _parse_mrz_name(name_zone: str) -> str | None:
    """Parse TD3 MRZ line1[5:44] (`SURNAME<<GIVEN<NAMES<<<<`) cleanly into `Given Names Surname`."""
    parts = name_zone.split("<<", 1)
    surname = re.sub(r"\s+", " ", parts[0].replace("<", " ")).strip()
    given = ""
    if len(parts) == 2:
        given = re.sub(r"\s+", " ", parts[1].replace("<", " ")).strip()
    if given and surname:
        return f"{given} {surname}"
    if surname:
        return surname
    return given or None


def _locate_td3_candidates(lines: list[OcrLine]) -> list[str]:
    """Identify up to two MRZ-like lines preserving reading order without mutating characters."""
    mrz_cands: list[str] = []
    for ln in lines:
        compact = re.sub(r"\s+", "", ln.text.upper())
        # Detect any line strongly resembling MRZ (<< fillers, P< header, or dense 30+ char < line)
        if len(compact) >= 24 and (
            compact.startswith("P<")
            or "<<" in compact
            or compact.count("<") >= 4
            or bool(re.match(r"^[A-Z0-9<]{28,}$", compact))
        ):
            mrz_cands.append(compact)
    return mrz_cands


def parse_td3_mrz(
    lines: list[OcrLine],
    *,
    reference_date: dt.date | None = None,
) -> MrzParseResult:
    """Strictly parse and check-digit-validate ICAO 9303 TD3 MRZ (2 lines x 44 chars)."""
    cands = _locate_td3_candidates(lines)
    if not cands:
        return MrzParseResult(detected=False, structural_valid=False)

    if len(cands) < 2:
        return MrzParseResult(
            detected=True,
            structural_valid=False,
            line1_length=len(cands[0]),
            raw_mrz_lines=tuple(cands),
            errors=["mrz_incomplete_pair"],
        )

    # Prefer a pair starting with a 'P<' / document-code line followed immediately by line 2
    pair_idx = 0
    for i in range(len(cands) - 1):
        if cands[i].startswith("P<") or (cands[i].startswith("P") and "<<" in cands[i]):
            pair_idx = i
            break
    line1 = cands[pair_idx]
    line2 = cands[pair_idx + 1]

    errors: list[str] = []
    if len(line1) != 44 or len(line2) != 44:
        errors.append("mrz_invalid_line_length")
    if not _MRZ_ALLOWED_RE.match(line1) or not _MRZ_ALLOWED_RE.match(line2):
        if "mrz_invalid_line_length" not in errors:
            errors.append("mrz_invalid_characters")
    if not line1.startswith("P"):
        errors.append("mrz_invalid_document_code")

    if errors:
        return MrzParseResult(
            detected=True,
            structural_valid=False,
            line1_length=len(line1),
            line2_length=len(line2),
            raw_mrz_lines=(line1, line2),
            errors=errors,
        )

    pp_raw = line2[0:9]
    pp_cd = line2[9]
    nat_raw = line2[10:13]
    dob_raw = line2[13:19]
    dob_cd = line2[19]
    sex_raw = line2[20]
    exp_raw = line2[21:27]
    exp_cd = line2[27]
    opt_raw = line2[28:42]
    opt_cd = line2[42]
    comp_cd = line2[43]

    pp_valid = verify_mrz_check_digit(pp_raw, pp_cd)
    dob_valid = verify_mrz_check_digit(dob_raw, dob_cd)
    exp_valid = verify_mrz_check_digit(exp_raw, exp_cd)

    if opt_raw == "<" * 14 and opt_cd == "<":
        opt_valid: bool | None = True
    else:
        opt_valid = verify_mrz_check_digit(opt_raw, opt_cd)

    comp_input = line2[0:10] + line2[13:20] + line2[21:43]
    comp_valid = verify_mrz_check_digit(comp_input, comp_cd)

    if not pp_valid:
        errors.append("mrz_passport_check_digit_failed")
    if not dob_valid:
        errors.append("mrz_dob_check_digit_failed")
    if not exp_valid:
        errors.append("mrz_expiry_check_digit_failed")
    if opt_valid is False:
        errors.append("mrz_optional_check_digit_failed")
    if not comp_valid:
        errors.append("mrz_composite_check_digit_failed")

    passport_no = pp_raw.replace("<", "").strip()
    indian_fmt = bool(_INDIAN_PASSPORT_NO_RE.match(passport_no))
    nationality = nat_raw.replace("<", "").strip() or None
    full_name = _parse_mrz_name(line1[5:44])

    gender = {"M": "Male", "F": "Female", "<": "Unspecified", "X": "Other"}.get(sex_raw)
    if gender is None:
        errors.append("mrz_invalid_sex_marker")

    today = reference_date or dt.date.today()
    dob_dt, dob_str, dob_ambig, dob_err = resolve_mrz_yymmdd(dob_raw, kind="dob", reference_date=today)
    if dob_err:
        errors.append(f"mrz_dob_{dob_err}")
    if dob_ambig:
        errors.append("mrz_dob_century_ambiguous")

    exp_dt, exp_str, exp_ambig, exp_err = resolve_mrz_yymmdd(exp_raw, kind="expiry", reference_date=today)
    if exp_err:
        errors.append(f"mrz_expiry_{exp_err}")
    if exp_ambig:
        errors.append("mrz_expiry_century_ambiguous")

    is_expired = (exp_dt < today) if exp_dt is not None else None

    return MrzParseResult(
        detected=True,
        structural_valid=True,
        passport_check_valid=pp_valid,
        dob_check_valid=dob_valid,
        expiry_check_valid=exp_valid,
        optional_check_valid=opt_valid,
        composite_check_valid=comp_valid,
        indian_format_valid=indian_fmt,
        passport_number=passport_no if (pp_valid and comp_valid and passport_no) else None,
        full_name=full_name if comp_valid else None,
        nationality=nationality if comp_valid else None,
        dob_str=dob_str if (dob_valid and comp_valid) else None,
        dob_date=dob_dt if (dob_valid and comp_valid) else None,
        dob_century_ambiguous=dob_ambig,
        gender=gender if comp_valid else None,
        expiry_str=exp_str if (exp_valid and comp_valid) else None,
        expiry_date=exp_dt if (exp_valid and comp_valid) else None,
        expiry_century_ambiguous=exp_ambig,
        is_expired=is_expired if (exp_valid and comp_valid) else None,
        line1_length=44,
        line2_length=44,
        raw_mrz_lines=(line1, line2),
        errors=errors,
    )


def _parse_calendar_date(raw: str) -> tuple[dt.date | None, str | None]:
    m = _NUMERIC_DATE_RE.search(raw)
    if not m:
        return None, None
    tok = m.group(1)
    if "-" in tok and len(tok.split("-")[0]) == 4:
        y, m_i, d = (int(x) for x in tok.split("-"))
    else:
        sep = "/" if "/" in tok else "-"
        d_s, m_s, y_s = tok.split(sep)
        d, m_i, y = int(d_s), int(m_s), int(y_s)
    try:
        d_obj = dt.date(y, m_i, d)
        return d_obj, d_obj.strftime("%d/%m/%Y")
    except ValueError:
        return None, None


def _norm_nationality(val: str) -> str:
    v = val.strip().upper()
    if v == "INDIAN":
        return "IND"
    return v


def _values_match(field: str, a: str, b: str) -> bool:
    if field == "identity.nationality":
        return _norm_nationality(a) == _norm_nationality(b)
    if field == "person.name":
        ta = sorted(re.findall(r"[a-z]+", a.lower()))
        tb = sorted(re.findall(r"[a-z]+", b.lower()))
        return bool(ta) and ta == tb
    if field in ("person.date_of_birth", "identity.passport_expiry"):
        da, _ = _parse_calendar_date(a)
        db, _ = _parse_calendar_date(b)
        return da is not None and da == db
    return a.strip().lower() == b.strip().lower()


def extract_passport_fields(
    lines: list[OcrLine],
    *,
    reference_date: dt.date | None = None,
) -> PassportExtractionResult:
    """Extract Indian passport fields combining ICAO TD3 MRZ validation and labeled VIZ lines."""
    today = reference_date or dt.date.today()
    mrz = parse_td3_mrz(lines, reference_date=today)
    mrz_set = set(mrz.raw_mrz_lines)

    # Extract explicit visual inspection zone (VIZ) labeled fields (never parsing MRZ lines as labels)
    viz_pp: tuple[str, float] | None = None
    viz_nat: tuple[str, float] | None = None
    viz_surname: tuple[str, float] | None = None
    viz_given: tuple[str, float] | None = None
    viz_full_name: tuple[str, float] | None = None
    viz_gender: tuple[str, float] | None = None
    viz_dob: tuple[dt.date, str, float] | None = None
    viz_issue_date: tuple[dt.date, str, float] | None = None
    viz_expiry_date: tuple[dt.date, str, float] | None = None
    viz_place_issue: tuple[str, float] | None = None
    viz_address: tuple[str, float] | None = None

    for idx, ln in enumerate(lines):
        compact = re.sub(r"\s+", "", ln.text.upper())
        if compact in mrz_set or compact.startswith("P<"):
            continue
        text = ln.text.strip()
        if not text:
            continue

        if viz_pp is None:
            m_pp = _PASSPORT_NO_LABEL_RE.search(text)
            if m_pp:
                viz_pp = (m_pp.group(1).upper(), ln.mean_conf)

        if viz_nat is None:
            m_nat = _NATIONALITY_LABEL_RE.search(text)
            if m_nat:
                viz_nat = (m_nat.group(1).strip().upper(), ln.mean_conf)

        if viz_surname is None:
            m_sur = _SURNAME_LABEL_RE.match(text)
            if m_sur:
                cleaned = _clean_name_text(m_sur.group(1))
                if cleaned:
                    viz_surname = (cleaned, ln.mean_conf)

        if viz_given is None:
            m_giv = _GIVEN_NAME_LABEL_RE.match(text)
            if m_giv:
                cleaned = _clean_name_text(m_giv.group(1))
                if cleaned:
                    viz_given = (cleaned, ln.mean_conf)

        if viz_full_name is None:
            m_fn = _FULL_NAME_LABEL_RE.match(text)
            if m_fn:
                cleaned = _clean_name_text(m_fn.group(1))
                if cleaned and _is_valid_name_candidate(cleaned):
                    viz_full_name = (cleaned, ln.mean_conf)

        if viz_gender is None:
            m_g = _GENDER_LABEL_RE.search(text)
            if m_g:
                raw_g = m_g.group(1).upper()
                norm_g = {"M": "Male", "MALE": "Male", "F": "Female", "FEMALE": "Female", "X": "Other", "OTHER": "Other"}.get(raw_g, raw_g.title())
                viz_gender = (norm_g, ln.mean_conf)

        # Strict date-context routing on labeled VIZ dates only (never unlabelled dates!)
        has_dob = bool(_DOB_ANCHOR_RE.search(text))
        has_iss = bool(_ISSUE_ANCHOR_RE.search(text))
        has_exp = bool(_EXPIRY_ANCHOR_RE.search(text))
        if has_dob or has_iss or has_exp:
            # Handle multi-date lines by splitting around known label anchors
            parts = re.split(
                r"(?=\b(?:date\s*of\s*birth|d\.o\.b\.?|dob|date\s+of\s+issue|issue\s+date|issued\s+on|date\s+of\s+(?:expiry|expiration)|expiry\s+date)\b)",
                text,
                flags=re.IGNORECASE,
            )
            for part in parts:
                d_obj, d_str = _parse_calendar_date(part)
                if d_obj is None or d_str is None:
                    continue
                if _DOB_ANCHOR_RE.search(part) and viz_dob is None:
                    viz_dob = (d_obj, d_str, ln.mean_conf)
                elif _ISSUE_ANCHOR_RE.search(part) and not _EXPIRY_ANCHOR_RE.search(part) and viz_issue_date is None:
                    viz_issue_date = (d_obj, d_str, ln.mean_conf)
                elif _EXPIRY_ANCHOR_RE.search(part) and viz_expiry_date is None:
                    viz_expiry_date = (d_obj, d_str, ln.mean_conf)

        if viz_place_issue is None:
            m_poi = _PLACE_OF_ISSUE_RE.match(text)
            if m_poi:
                val = m_poi.group(1).strip(" .,-:")
                if val:
                    viz_place_issue = (val, ln.mean_conf)

        if viz_address is None:
            m_addr = _ADDRESS_LABEL_RE.match(text)
            if m_addr:
                addr_parts = [m_addr.group(1).strip()]
                addr_conf = ln.mean_conf
                if idx + 1 < len(lines):
                    nxt_txt = lines[idx + 1].text.strip()
                    nxt_cmp = re.sub(r"\s+", "", nxt_txt.upper())
                    if (
                        nxt_txt
                        and nxt_cmp not in mrz_set
                        and not nxt_cmp.startswith("P<")
                        and not _ANY_PASSPORT_LABEL_RE.match(nxt_txt)
                    ):
                        addr_parts.append(nxt_txt)
                viz_address = (", ".join(p for p in addr_parts if p), addr_conf)

    viz_name: tuple[str, float] | None = None
    if viz_given and viz_surname:
        viz_name = (f"{viz_given[0]} {viz_surname[0]}", min(viz_given[1], viz_surname[1]))
    elif viz_full_name:
        viz_name = viz_full_name
    elif viz_surname:
        viz_name = viz_surname

    mean_conf = sum(ln.mean_conf for ln in lines) / len(lines) if lines else 0.0
    review_reasons: list[str] = []
    warnings: list[str] = []
    conflicts: dict[str, list[dict[str, object]]] = {}

    if mrz.detected and not mrz.structural_valid:
        review_reasons.extend(mrz.errors or ["mrz_malformed"])
        warnings.append("Passport MRZ detected but structurally malformed; MRZ values were rejected.")
    elif mrz.detected and mrz.structural_valid:
        for err in mrz.errors:
            if err not in review_reasons:
                review_reasons.append(err)
        if not (mrz.composite_check_valid and mrz.passport_check_valid and mrz.dob_check_valid and mrz.expiry_check_valid):
            warnings.append("One or more ICAO TD3 MRZ check digits failed verification; invalid MRZ fields rejected.")
    elif not mrz.detected:
        review_reasons.append("passport_mrz_not_detected")
        warnings.append("No readable ICAO TD3 MRZ detected; extracted visible labeled fields require manual review.")

    mrz_usable = mrz.detected and mrz.structural_valid and bool(mrz.composite_check_valid)
    fields: dict[str, FieldExtraction] = {}

    def _reconcile(
        canonical: str,
        mrz_val: str | None,
        mrz_field_ok: bool | None,
        mrz_err_tag: str | None,
        viz_cand: tuple[str, float] | None,
        *,
        extra_invalid: bool = False,
    ) -> FieldExtraction:
        # Reject invalid MRZ fields rather than surfacing corrupted MRZ values.
        if mrz.detected and not mrz.structural_valid:
            return FieldExtraction(
                value=None,
                confidence=mean_conf,
                status="rejected_checksum",
                reason="mrz_malformed",
            )
        if mrz.detected and mrz.structural_valid and (mrz_field_ok is False or not mrz.composite_check_valid):
            return FieldExtraction(
                value=None,
                confidence=mean_conf,
                status="rejected_checksum",
                reason=mrz_err_tag or "mrz_check_digit_failed",
            )

        if mrz_usable and mrz_val is not None:
            if viz_cand is not None and not _values_match(canonical, mrz_val, viz_cand[0]):
                conflicts[canonical] = [{"value": viz_cand[0], "reason": "viz_label_mismatch"}]
                review_reasons.append(f"{canonical}:mrz_visual_conflict")
                warnings.append(f"Mismatch between MRZ and visible text for {canonical}; manual review required.")
                return FieldExtraction(
                    value=mrz_val,
                    confidence=viz_cand[1],
                    status="abstained",
                    reason="mrz_visual_conflict",
                )
            return FieldExtraction(
                value=mrz_val,
                confidence=mean_conf if viz_cand is None else max(mean_conf, viz_cand[1]),
                status="abstained" if extra_invalid else "extracted",
                reason="mrz_century_ambiguous" if extra_invalid else "td3_mrz_verified",
            )

        if viz_cand is not None:
            return FieldExtraction(
                value=viz_cand[0],
                confidence=viz_cand[1],
                status="extracted",
                reason="viz_label_unverified_by_mrz" if not mrz.detected else "viz_label",
            )
        return FieldExtraction(value=None, confidence=0.0, status="not_found", reason=f"no_{canonical}_match")

    # Resolve DOB century with VIZ 4-digit year disambiguation if available and unambiguous
    dob_val = mrz.dob_str
    dob_dt = mrz.dob_date
    dob_ambig = mrz.dob_century_ambiguous
    if dob_ambig and dob_dt is not None and viz_dob is not None:
        v_dt = viz_dob[0]
        if v_dt.month == dob_dt.month and v_dt.day == dob_dt.day and (v_dt.year % 100) == (dob_dt.year % 100):
            dob_dt = v_dt
            dob_val = v_dt.strftime("%d/%m/%Y")
            dob_ambig = False
            if "mrz_dob_century_ambiguous" in review_reasons:
                review_reasons.remove("mrz_dob_century_ambiguous")

    fields["identity.passport_number"] = _reconcile(
        "identity.passport_number",
        mrz.passport_number,
        mrz.passport_check_valid,
        "mrz_passport_check_digit_failed",
        viz_pp,
    )
    # Format advisory if passport number present cleanly without failing valid non-Indian test edge cases
    pp_extracted_val = fields["identity.passport_number"].value
    if pp_extracted_val and not _INDIAN_PASSPORT_NO_RE.match(pp_extracted_val):
        review_reasons.append("identity.passport_number:non_standard_indian_format")

    fields["person.name"] = _reconcile(
        "person.name",
        mrz.full_name,
        True if mrz.composite_check_valid else None,
        "mrz_composite_check_digit_failed",
        viz_name,
    )
    fields["person.date_of_birth"] = _reconcile(
        "person.date_of_birth",
        dob_val,
        mrz.dob_check_valid,
        "mrz_dob_check_digit_failed",
        (viz_dob[1], viz_dob[2]) if viz_dob else None,
        extra_invalid=dob_ambig,
    )
    fields["person.gender"] = _reconcile(
        "person.gender",
        mrz.gender,
        True if mrz.composite_check_valid else None,
        "mrz_composite_check_digit_failed",
        viz_gender,
    )
    fields["identity.nationality"] = _reconcile(
        "identity.nationality",
        mrz.nationality,
        True if mrz.composite_check_valid else None,
        "mrz_composite_check_digit_failed",
        viz_nat,
    )
    fields["identity.passport_expiry"] = _reconcile(
        "identity.passport_expiry",
        mrz.expiry_str,
        mrz.expiry_check_valid,
        "mrz_expiry_check_digit_failed",
        (viz_expiry_date[1], viz_expiry_date[2]) if viz_expiry_date else None,
        extra_invalid=mrz.expiry_century_ambiguous,
    )

    # Fields strictly NOT present in TD3 MRZ -> extract ONLY from explicit document text labels
    if viz_issue_date is not None:
        iss_dt, iss_str, iss_conf = viz_issue_date
        fields["identity.passport_issue_date"] = FieldExtraction(
            value=iss_str, confidence=iss_conf, status="extracted", reason="viz_issue_date_label"
        )
    else:
        iss_dt = None
        fields["identity.passport_issue_date"] = FieldExtraction(
            value=None, confidence=0.0, status="not_found", reason="no_issue_date_label"
        )

    if viz_place_issue is not None:
        fields["identity.place_of_issue"] = FieldExtraction(
            value=viz_place_issue[0], confidence=viz_place_issue[1], status="extracted", reason="viz_place_of_issue_label"
        )
    else:
        fields["identity.place_of_issue"] = FieldExtraction(
            value=None, confidence=0.0, status="not_found", reason="no_place_of_issue_label"
        )

    if viz_address is not None:
        fields["person.address"] = FieldExtraction(
            value=viz_address[0], confidence=viz_address[1], status="extracted", reason="viz_address_label"
        )
    else:
        fields["person.address"] = FieldExtraction(
            value=None, confidence=0.0, status="not_found", reason="no_address_label"
        )

    # Determine expiry date object and validate chronological ordering: DOB < issue < expiry
    exp_dt = mrz.expiry_date if (mrz_usable and mrz.expiry_check_valid) else (viz_expiry_date[0] if viz_expiry_date else None)
    eff_dob_dt = dob_dt if (mrz_usable and mrz.dob_check_valid) else (viz_dob[0] if viz_dob else None)
    is_expired = (exp_dt < today) if exp_dt is not None else mrz.is_expired
    if is_expired:
        warnings.append(f"Passport is expired (expiry={fields['identity.passport_expiry'].value}).")

    if eff_dob_dt is not None and iss_dt is not None and eff_dob_dt >= iss_dt:
        review_reasons.append("passport:invalid_date_order_dob_after_issue")
        warnings.append("Chronological inconsistency: DOB is on or after Passport Issue Date.")
    if iss_dt is not None and exp_dt is not None and iss_dt >= exp_dt:
        review_reasons.append("passport:invalid_date_order_issue_after_expiry")
        warnings.append("Chronological inconsistency: Passport Issue Date is on or after Expiry Date.")
    if eff_dob_dt is not None and exp_dt is not None and eff_dob_dt >= exp_dt:
        review_reasons.append("passport:invalid_date_order_dob_after_expiry")
        warnings.append("Chronological inconsistency: DOB is on or after Expiry Date.")

    return PassportExtractionResult(
        fields=fields,
        mrz=mrz,
        is_expired=is_expired,
        review_reasons=list(dict.fromkeys(review_reasons)),
        warnings=list(dict.fromkeys(warnings)),
        conflicting_candidates=conflicts,
    )
