"""Unit tests for Verhoeff checksum and Aadhaar validation."""

from src.validation.verhoeff import (
    compute_verhoeff_check_digit,
    is_valid_verhoeff,
    validate_aadhaar,
)


def test_valid_verhoeff_roundtrip() -> None:
    payload = "99900000001"
    full = payload + compute_verhoeff_check_digit(payload)
    assert full == "999000000011"
    assert is_valid_verhoeff(full)
    ok, norm, reason = validate_aadhaar("9990 0000 0011")
    assert ok is True
    assert norm == "999000000011"
    assert reason == "valid"


def test_single_digit_and_transposition_failures() -> None:
    assert is_valid_verhoeff("999000000010") is False  # single-digit mutation
    assert is_valid_verhoeff("999010000180") is False  # adjacent transposition
    ok, _, reason = validate_aadhaar("999000000010")
    assert ok is False
    assert reason == "verhoeff_checksum_failed"


def test_invalid_formats_rejected() -> None:
    for bad, expected_reason in [
        ("", "empty"),
        ("XXXX XXXX 4321", "non_digit_characters"),
        ("99900000019", "invalid_length_11"),
        ("000000000000", "degenerate_repeated_digits"),
    ]:
        ok, _, reason = validate_aadhaar(bad)
        assert ok is False
        assert reason == expected_reason
