"""DOB candidates with context scoring. Year-only is preserved as a year-only value."""
import re
from dataclasses import dataclass
from datetime import date

_FULL = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b")
_YEAR_LABELED = re.compile(r"(?:year\s+of\s+birth|yob)\s*[:\-]?\s*(\d{4})", re.I)
_DOB_LABEL = re.compile(r"\b(dob|d\.o\.b|date\s+of\s+birth|birth)\b", re.I)
_ISSUE_LABEL = re.compile(r"\b(issue|issued|download|downloaded|generated|vid)\b", re.I)


@dataclass
class DobCandidate:
    value: str          # 'DD/MM/YYYY' or 'YYYY'
    kind: str           # 'full' | 'year'
    score: int
    line_idx: int


def _valid(d, m, y) -> bool:
    try:
        date(y, m, d)
        return 1900 <= y <= date.today().year
    except ValueError:
        return False


def find_dob_candidates(lines: list) -> list:
    out = []
    for i, t in enumerate(lines):
        ctx = " ".join(lines[max(0, i - 1): i + 1])
        for m in _FULL.finditer(t):
            d, mo, y = map(int, m.groups())
            if not _valid(d, mo, y):
                continue
            score = 1
            if _DOB_LABEL.search(t) or _DOB_LABEL.search(lines[i - 1] if i else ""):
                score += 3
            if _ISSUE_LABEL.search(ctx) and not _DOB_LABEL.search(t):
                score -= 3
            out.append(DobCandidate(f"{d:02d}/{mo:02d}/{y}", "full", score, i))
        for m in _YEAR_LABELED.finditer(t):
            y = int(m.group(1))
            if 1900 <= y <= date.today().year:
                out.append(DobCandidate(str(y), "year", 3, i))
    return sorted(out, key=lambda c: -c.score)


def select_dob(lines: list, min_score: int = 1):
    """Best DobCandidate or None (abstain on low score or tied conflicting candidates)."""
    c = find_dob_candidates(lines)
    if not c or c[0].score < min_score:
        return None
    if len(c) > 1 and c[0].score == c[1].score and c[0].value != c[1].value:
        return None
    return c[0]


def extract_dob(lines: list, min_score: int = 1) -> str | None:
    c = select_dob(lines, min_score)
    return c.value if c else None
