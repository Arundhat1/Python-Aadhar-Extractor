"""Deterministic Verhoeff checksum validation for 12-digit Aadhaar identifiers."""

from __future__ import annotations

import re

_D_TABLE = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_P_TABLE = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_INV_TABLE = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def normalize_aadhaar_digits(raw: str) -> str:
    """Strip whitespace and hyphens from an Aadhaar candidate string."""
    if not isinstance(raw, str):
        return ""
    return re.sub(r"[\s-]+", "", raw.strip())


def is_valid_verhoeff(number: str) -> bool:
    """Return True if ``number`` passes the Verhoeff dihedral checksum."""
    if not number or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D_TABLE[c][_P_TABLE[i % 8][int(ch)]]
    return c == 0


def compute_verhoeff_check_digit(payload: str) -> str:
    """Compute the trailing Verhoeff check digit for a numeric payload string."""
    if not payload or not payload.isdigit():
        raise ValueError("Payload must be a non-empty digit string.")
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _D_TABLE[c][_P_TABLE[(i + 1) % 8][int(ch)]]
    return str(_INV_TABLE[c])


def validate_aadhaar(raw: str) -> tuple[bool, str, str]:
    """Validate format and Verhoeff checksum.

    Returns ``(is_valid, normalized_digits, reason)``.
    """
    normalized = normalize_aadhaar_digits(raw)
    if not normalized:
        return False, "", "empty"
    if not normalized.isdigit():
        return False, normalized, "non_digit_characters"
    if len(normalized) != 12:
        return False, normalized, f"invalid_length_{len(normalized)}"
    if len(set(normalized)) == 1:
        return False, normalized, "degenerate_repeated_digits"
    if not is_valid_verhoeff(normalized):
        return False, normalized, "verhoeff_checksum_failed"
    return True, normalized, "valid"
