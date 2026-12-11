from aadhar_extractor.layout import Line, Word
from aadhar_extractor.extractors.aadhaar import find_digit_runs, vote, verhoeff_valid

def mk(num):
    for c in "0123456789":
        if verhoeff_valid(num + c):
            return num + c
V = mk("23456789012")

def W(t, x): return Word(t, 90, x, 10, 40, 12)

def test_run_within_line_only():
    l1 = Line((1,1,1,1), [W("2345", 0), W("6789", 50), W("0123", 100)])
    l2 = Line((1,2,1,1), [W("9999", 0)])
    runs = find_digit_runs([l1, l2])
    assert len(runs) == 1 and runs[0]["digits"] == "234567890123"[:12]

def test_vote_valid_majority():
    r = vote([V, V, "123456789012"])
    assert r["status"] == "valid" and r["value"] == V
def test_vote_conflict_abstains():
    V2 = mk("34567890123")
    assert vote([V, V2])["status"] == "ambiguous"
def test_vote_invalid_only_no_repair():
    bad = V[:-1] + str((int(V[-1]) + 1) % 10)
    r = vote([bad])
    assert r["value"] is None and r["status"] == "invalid_only"
def test_vote_not_found():
    assert vote(["123", ""])["status"] == "not_found"
