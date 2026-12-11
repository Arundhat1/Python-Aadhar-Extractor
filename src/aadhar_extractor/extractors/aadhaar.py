"""Aadhaar validation. Never repairs digits; invalid candidates are flagged, not fixed."""
import re

_D = [[0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],[3,4,0,1,2,8,9,5,6,7],
      [4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],[6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],
      [8,7,6,5,9,3,2,1,0,4],[9,8,7,6,5,4,3,2,1,0]]
_P = [[0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],[8,9,1,6,0,4,3,5,2,7],
      [9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],[2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]


def verhoeff_valid(number: str) -> bool:
    if not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def normalize(text: str) -> str:
    """Strip spaces/hyphens only. Keeps leading zeros (string, never int)."""
    return re.sub(r"[\s\-]", "", text)


def is_valid_aadhaar(text: str) -> bool:
    n = normalize(text)
    return len(n) == 12 and n.isdigit() and n[0] not in "01" and verhoeff_valid(n)


def classify(text: str) -> str:
    """'valid' | 'bad_checksum' | 'bad_format'. Note: ground-truth may hold format-invalid
    labels; those are evaluated separately, not discarded. (UIDAI numbers do not start with 0/1.)"""
    n = normalize(text)
    if not (len(n) == 12 and n.isdigit()):
        return "bad_format"
    return "valid" if verhoeff_valid(n) else "bad_checksum"


# ---------------- candidate discovery & voting ----------------
from collections import Counter


def find_digit_runs(lines: list, min_digits: int = 8, max_digits: int = 16) -> list:
    """Maximal runs of consecutive all-digit words WITHIN one real OCR line.
    Returns [{'digits','bbox':(x1,y1,x2,y2)}]. Near-misses (8-16 digits) are kept so a
    focused re-OCR of the crop can resolve them."""
    out = []
    for ln in lines:
        run = []
        for w in ln.words + [None]:
            if w is not None and re.fullmatch(r"\d+", w.text):
                run.append(w)
                continue
            if run:
                d = "".join(x.text for x in run)
                if min_digits <= len(d) <= max_digits:
                    out.append({"digits": d, "bbox": (min(x.left for x in run), min(x.top for x in run),
                                max(x.left + x.width for x in run), max(x.top + x.height for x in run))})
                run = []
    return out


def vote(readings: list) -> dict:
    """readings: digit strings from different crops/variants. Never edits digits.
    Accepts only checksum-valid 12-digit values; abstains on conflicting valid values."""
    twelve = [r for r in readings if len(r) == 12]
    valid = Counter(r for r in twelve if is_valid_aadhaar(r))
    if valid:
        ranked = valid.most_common()
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return {"value": None, "status": "ambiguous", "votes": dict(valid)}
        return {"value": ranked[0][0], "status": "valid", "votes": dict(valid)}
    if twelve:
        return {"value": None, "status": "invalid_only", "votes": dict(Counter(twelve))}
    return {"value": None, "status": "not_found", "votes": {}}
