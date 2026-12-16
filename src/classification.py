"""Lightweight deterministic classifier for Aadhaar, PAN, Resume, Certificate, and Passport text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.extraction.aadhaar import _GROUPED_12_RE
from src.extraction.pan import PAN_FORMAT_RE, PAN_SPACED_RE
from src.ocr.tesseract_engine import OcrLine
from src.validation.verhoeff import is_valid_verhoeff, normalize_aadhaar_digits

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")

_PAN_KEYWORDS = (
    ("permanent account number", 4.0),
    ("income tax department", 3.5),
    ("tax department", 2.5),
    ("pan card", 2.5),
)
_AADHAAR_KEYWORDS = (
    ("unique identification", 3.5),
    ("uidai", 3.5),
    ("aadhaar", 3.5),
    ("aadhar", 3.5),
    ("government of india", 2.0),
    ("year of birth", 2.0),
    ("mock qr", 2.0),
    ("demo authority", 2.0),
)
_RESUME_SECTIONS = (
    "work experience",
    "total experience",
    "experience",
    "academic background",
    "education",
    "career objective",
    "curriculum vitae",
    "resume",
    "designation",
    "qualification",
    "employment",
    "skills",
    "projects",
)
_RESUME_TOKENS = (
    "b.tech",
    "b.e.",
    "m.tech",
    "bachelor of",
    "master of",
    "diploma",
    "engineer",
    "developer",
    "analyst",
    "university",
    "college",
    "institute",
    "pvt ltd",
)

_CERTIFICATE_STRONG_PHRASES = (
    ("certificate of completion", 4.0),
    ("certificate of achievement", 4.0),
    ("certificate of participation", 3.5),
    ("certificate of merit", 3.5),
    ("provisional certificate", 3.5),
    ("degree certificate", 3.5),
    ("diploma certificate", 3.5),
    ("statement of marks", 3.5),
    ("marksheet", 3.0),
    ("mark sheet", 3.0),
    ("this is to certify", 4.0),
    ("hereby certified that", 3.5),
    ("is awarded to", 3.0),
    ("awarded to", 2.5),
    ("conferred upon", 3.0),
    ("presented to", 2.5),
    ("has successfully completed", 3.5),
    ("successfully completed", 2.5),
)
_CERTIFICATE_WEAK_KEYWORDS = (
    ("certificate", 1.2),
    ("diploma", 1.0),
    ("degree", 0.9),
    ("university", 0.7),
    ("institute", 0.7),
    ("college", 0.6),
)


@dataclass(frozen=True)
class DocumentClassification:
    document_type: str  # aadhaar | pan | resume | certificate | passport | unknown
    confidence: float
    signals: tuple[str, ...]


def classify_document(lines: list[OcrLine]) -> DocumentClassification:
    """Deterministically classify OCR lines as aadhaar, pan, resume, certificate, passport, or unknown."""
    if not lines:
        return DocumentClassification(
            document_type="unknown",
            confidence=0.0,
            signals=("no_ocr_text",),
        )

    full_text = "\n".join(line.text for line in lines)
    low = full_text.lower()
    upper = full_text.upper()

    scores: dict[str, float] = {
        "aadhaar": 0.0,
        "pan": 0.0,
        "resume": 0.0,
        "certificate": 0.0,
        "passport": 0.0,
    }
    signals: dict[str, list[str]] = {
        "aadhaar": [],
        "pan": [],
        "resume": [],
        "certificate": [],
        "passport": [],
    }

    # PAN signals
    for phrase, weight in _PAN_KEYWORDS:
        if phrase in low:
            scores["pan"] += weight
            signals["pan"].append(f"keyword:{phrase}")
    if re.search(r"\bpan\s*[:\-]", low):
        scores["pan"] += 2.5
        signals["pan"].append("label:pan")
    if PAN_FORMAT_RE.search(upper) or PAN_SPACED_RE.search(upper):
        scores["pan"] += 4.5
        signals["pan"].append("pattern:pan_10char")

    # Aadhaar signals
    for phrase, weight in _AADHAAR_KEYWORDS:
        if phrase in low:
            scores["aadhaar"] += weight
            signals["aadhaar"].append(f"keyword:{phrase}")
    aadhaar_cands = [
        normalize_aadhaar_digits(m.group(1))
        for m in _GROUPED_12_RE.finditer(full_text)
    ]
    if aadhaar_cands:
        scores["aadhaar"] += 3.0
        signals["aadhaar"].append("pattern:12_digits")
        if any(is_valid_verhoeff(digits) for digits in aadhaar_cands):
            scores["aadhaar"] += 3.0
            signals["aadhaar"].append("checksum:verhoeff_valid")
    if re.search(r"\b(?:male|female|transgender)\b", low) and (
        re.search(r"\bdob\b", low) or "year of birth" in low
    ):
        scores["aadhaar"] += 1.5
        signals["aadhaar"].append("combo:dob_gender")

    # Resume signals
    email_matches = [
        m.group(0)
        for m in _EMAIL_RE.finditer(full_text)
        if "uidai" not in m.group(0).lower()
    ]
    if email_matches:
        scores["resume"] += 2.5
        signals["resume"].append("pattern:email")
    if _PHONE_RE.search(full_text):
        scores["resume"] += 1.5
        signals["resume"].append("pattern:phone")

    section_hits = 0
    for phrase in _RESUME_SECTIONS:
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            section_hits += 1
            signals["resume"].append(f"section:{phrase}")
    scores["resume"] += min(section_hits * 2.0, 8.0)

    token_hits = sum(1 for tok in _RESUME_TOKENS if tok in low)
    if token_hits:
        scores["resume"] += min(token_hits * 1.2, 4.8)
        signals["resume"].append(f"resume_terms:{token_hits}")

    # Certificate signals (multi-signal gate; avoids isolated keywords or CV sections)
    cert_strong_hits = 0
    matched_strong: list[str] = []
    for phrase, weight in _CERTIFICATE_STRONG_PHRASES:
        if phrase in low and not any(phrase in prev for prev in matched_strong):
            scores["certificate"] += weight
            signals["certificate"].append(f"phrase:{phrase}")
            matched_strong.append(phrase)
            cert_strong_hits += 1

    if re.search(r"\b(?:certificate|cert\.?|serial|credential)\s*(?:no\.?|number|id)\s*[:#\-]", low):
        scores["certificate"] += 2.5
        signals["certificate"].append("label:certificate_number")
    if re.search(r"\b(?:date\s+of\s+(?:issue|completion)|issued?\s+on|completed\s+on|awarded\s+on|certified\s+on)\b", low):
        scores["certificate"] += 2.0
        signals["certificate"].append("label:certificate_date")
    if re.search(r"\b(?:authorized\s+signatory|controller\s+of\s+examinations|vice[\s\-]+chancellor|registrar)\b", low):
        scores["certificate"] += 1.5
        signals["certificate"].append("role:signatory")
    if re.search(r"\bdegree\s+of\b|\bdiploma\s+in\b|\bbachelor\s+of\b|\bmaster\s+of\b", low):
        scores["certificate"] += 1.2
        signals["certificate"].append("pattern:credential_title")

    weak_hits = 0
    for kw, weight in _CERTIFICATE_WEAK_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", low):
            if any(kw in s for s in matched_strong):
                continue
            weak_hits += 1
            scores["certificate"] += weight
            signals["certificate"].append(f"keyword:{kw}")

    # Guardrails against false positives:
    # 1) Never classify as certificate on weak single-keyword matches alone (e.g., "University" or "Certificate").
    # 2) Strong Resume structure (work experience + contact/skills/sections) outweighs isolated certificate terms.
    has_resume_structure = (
        section_hits >= 2
        or ("pattern:email" in signals["resume"] and "pattern:phone" in signals["resume"])
        or bool(re.search(r"\bwork\s+experience\b|\bcareer\s+objective\b|\bcurriculum\s+vitae\b", low))
    )
    if cert_strong_hits == 0 and len(signals["certificate"]) < 3:
        scores["certificate"] = min(scores["certificate"], 1.5)
    if len(signals["certificate"]) < 2 or scores["certificate"] < 3.0:
        scores["certificate"] = 0.0
    if has_resume_structure and cert_strong_hits < 2:
        scores["certificate"] = max(0.0, scores["certificate"] - 4.0)

    # Passport signals (multi-signal + TD3 MRZ; rejects generic name/nationality/date-only docs)
    has_passport_anchor = False
    if "republic of india" in low:
        scores["passport"] += 3.0
        signals["passport"].append("keyword:republic of india")
        has_passport_anchor = True
    if re.search(r"\bpassport\b", low):
        scores["passport"] += 2.5
        signals["passport"].append("keyword:passport")
        has_passport_anchor = True
    if re.search(r"\bpassport\s*(?:no\.?|number)\s*[:#\-]?", low):
        scores["passport"] += 3.0
        signals["passport"].append("label:passport_number")
        has_passport_anchor = True
    if re.search(r"\bdate\s+of\s+(?:expiry|expiration)\b|\bexpiry\s+date\b", low):
        scores["passport"] += 2.0
        signals["passport"].append("label:date_of_expiry")
        has_passport_anchor = True
    if "place of issue" in low:
        scores["passport"] += 2.0
        signals["passport"].append("label:place_of_issue")
        has_passport_anchor = True
    if "place of birth" in low:
        scores["passport"] += 1.5
        signals["passport"].append("label:place_of_birth")
    if "nationality" in low:
        scores["passport"] += 1.2
        signals["passport"].append("label:nationality")
    if re.search(r"\bsurname\b", low) and re.search(r"\bgiven\s+name", low):
        scores["passport"] += 1.5
        signals["passport"].append("label:surname_given_name")

    mrz_line_hits = 0
    for ln in lines:
        compact = re.sub(r"\s+", "", ln.text.upper())
        if len(compact) >= 28 and (
            (compact.startswith("P<") and "<<" in compact)
            or bool(re.match(r"^[A-Z0-9<]{9}\d[A-Z<]{3}\d{6}\d[MFX<]\d{6}\d", compact))
        ):
            mrz_line_hits += 1
    if mrz_line_hits >= 1:
        scores["passport"] += 4.5 if mrz_line_hits >= 2 else 3.0
        signals["passport"].append(f"pattern:td3_mrz({mrz_line_hits})")
        has_passport_anchor = True

    if (
        not has_passport_anchor
        or len(signals["passport"]) < 2
        or scores["passport"] < 3.5
    ):
        scores["passport"] = 0.0
    if has_resume_structure and mrz_line_hits == 0 and "keyword:passport" not in signals["passport"]:
        scores["passport"] = 0.0

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_type, top_score = ranked[0]
    runner_score = ranked[1][1]
    if top_score <= 0.0:
        return DocumentClassification(
            document_type="unknown",
            confidence=0.0,
            signals=("no_matching_doc_signals",),
        )

    total = sum(scores.values())
    rel_conf = round(top_score / max(total, 1e-6), 3)
    # Require slight separation over zero; ambiguous ties slightly reduce score.
    if runner_score == top_score:
        rel_conf = round(min(rel_conf, 0.5), 3)

    return DocumentClassification(
        document_type=top_type,
        confidence=rel_conf,
        signals=tuple(signals[top_type]),
    )
