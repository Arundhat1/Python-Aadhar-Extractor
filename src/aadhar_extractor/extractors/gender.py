"""Gender: whole-word matching only; abstain (None) on absence or conflict."""
import re

_FEMALE = re.compile(r"\bfemale\b", re.I)
_MALE = re.compile(r"\bmale\b", re.I)  # \b prevents matching inside 'female'


def extract_gender(lines: list) -> str | None:
    found = set()
    for t in lines:
        if _FEMALE.search(t):
            found.add("Female")
        if _MALE.search(t):
            found.add("Male")
    return found.pop() if len(found) == 1 else None
