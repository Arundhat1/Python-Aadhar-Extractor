from aadhar_extractor.extractors.name import extract_name

def test_basic_above_dob():
    L = ["Government of India", "Ramesh Kumar Nagula", "DOB: 08/12/1976", "MALE"]
    assert extract_name(L, 2) == "Ramesh Kumar Nagula"
def test_single_word_name():
    assert extract_name(["Government of India", "Chandrakala", "DOB: 01/01/1975"], 2) == "Chandrakala"
def test_skips_guardian_line():
    L = ["Sangeeta Raju Gayakawad", "W/O Raju Gayakawad", "Year of Birth: 1979"]
    assert extract_name(L, 2) == "Sangeeta Raju Gayakawad"
def test_strips_label_prefix():
    assert extract_name(["Name: Asha Rao", "DOB: 01/01/1990"], 1) == "Asha Rao"
def test_initials_allowed():
    assert extract_name(["P G Lavanya", "DOB: 25/01/2002"], 1) == "P G Lavanya"
def test_no_anchor_abstains():
    assert extract_name(["Asha Rao"], None) is None
def test_junk_and_digits_rejected():
    assert extract_name(["Government of India", "Ab12 Cd", "DOB: 01/01/1990"], 2) is None
def test_low_conf_rejected():
    assert extract_name(["Asha Rao", "DOB: 01/01/1990"], 1, confs=[10.0, 90.0]) is None
