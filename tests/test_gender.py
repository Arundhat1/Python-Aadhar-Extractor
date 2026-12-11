from aadhar_extractor.extractors.gender import extract_gender

def test_female_not_male():
    assert extract_gender(["DOB: 01/01/1990", "FEMALE"]) == "Female"
def test_male():
    assert extract_gender(["Male"]) == "Male"
def test_conflict_abstains():
    assert extract_gender(["Male", "Female"]) is None
def test_no_length_guessing():
    assert extract_gender(["abcd", "abcdef"]) is None
