"""Name extraction: anchored to the DOB line, skipping labels, guardian lines and junk.
Single-word names are allowed. Abstains (None) when nothing credible is found."""
import re

_GUARDIAN = re.compile(r"^\s*(s\s*/\s*o|d\s*/\s*o|w\s*/\s*o|c\s*/\s*o|h\s*/\s*o|son\s+of|daughter\s+of|wife\s+of|father|husband)\b", re.I)
_JUNK_WORDS = {"government", "govt", "india", "unique", "identification", "authority", "aadhaar",
               "aadhar", "uidai", "enrolment", "enrollment", "download", "downloaded", "address",
               "mobile", "birth", "dob", "male", "female", "year", "vid", "issue", "issued",
               "help", "www", "gov", "in", "of", "to", "your", "no", "number", "name"}
_PREFIX = re.compile(r"^\s*(name\s*[:\-]?|to\s*[:,]?|mr\.?|mrs\.?|ms\.?|shri\.?|smt\.?)\s+", re.I)
_ALLOWED = re.compile(r"^[A-Za-z][A-Za-z.'\-]*$")


def clean_name_line(text: str) -> str:
    t = re.sub(r"[|_~=<>\[\]{}()*#@!?,;:\"`]", " ", text)
    t = _PREFIX.sub("", t)
    return re.sub(r"\s+", " ", t).strip(" .-'")


def _is_name_like(text: str, conf: float | None, min_conf: float) -> bool:
    if not text or re.search(r"\d", text) or _GUARDIAN.match(text):
        return False
    toks = text.split()
    if not 1 <= len(toks) <= 5:
        return False
    if any(t.lower().strip(".") in _JUNK_WORDS for t in toks):
        return False
    if not all(_ALLOWED.match(t) for t in toks):
        return False
    if max(len(t.strip(".")) for t in toks) < 3:   # e.g. 'a b c' garbage
        return False
    if conf is not None and conf < min_conf:
        return False
    return True


def extract_name(lines: list, anchor_idx: int | None, confs: list | None = None,
                 min_conf: float = 40.0, max_lookback: int = 4) -> str | None:
    """lines: line texts in reading order. anchor_idx: DOB line index (None -> abstain).
    Walks upward from the anchor; the first name-like line wins."""
    if anchor_idx is None:
        return None
    confs = confs or [None] * len(lines)
    lo = max(0, anchor_idx - max_lookback)
    for j in range(anchor_idx - 1, lo - 1, -1):
        cand = clean_name_line(lines[j])
        if _is_name_like(cand, confs[j], min_conf):
            return cand
    return None
