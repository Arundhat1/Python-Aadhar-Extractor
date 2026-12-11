from aadhar_extractor.extractors.dob import extract_dob

def test_labeled_dob():
    assert extract_dob(["DOB: 05/03/1987"]) == "05/03/1987"
def test_issue_date_penalized():
    assert extract_dob(["Aadhaar no. issued: 10/10/2020", "DOB: 05/03/1987"]) == "05/03/1987"
def test_year_only_preserved():
    assert extract_dob(["Year of Birth: 1975"]) == "1975"
def test_invalid_date_rejected():
    assert extract_dob(["DOB: 31/02/1990"]) is None
def test_dash_format_normalized():
    assert extract_dob(["DOB: 02-06-1984"]) == "02/06/1984"
