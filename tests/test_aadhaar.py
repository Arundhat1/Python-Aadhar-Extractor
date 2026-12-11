from aadhar_extractor.extractors.aadhaar import *

def make_valid(prefix11: str) -> str:
    for c in "0123456789":
        if verhoeff_valid(prefix11 + c):
            return prefix11 + c

def test_verhoeff_known_vector():
    assert verhoeff_valid("2363") and not verhoeff_valid("2364")  # classic Wikipedia vector
def test_valid_synthetic():
    n = make_valid("23456789012")
    assert is_valid_aadhaar(n) and is_valid_aadhaar(" ".join([n[:4], n[4:8], n[8:]]))
def test_transposition_detected():
    n = make_valid("23456789012")
    t = n[:3] + n[4] + n[3] + n[5:]
    assert classify(t) == "bad_checksum"
def test_masked_is_bad_format():
    assert classify("xxxxxxxx3513") == "bad_format"
def test_leading_zero_preserved():
    assert normalize("0123 4567 8901") == "012345678901"
def test_no_repair():
    assert normalize("2345 6789 012") == "23456789012"  # 11 digits stays 11

