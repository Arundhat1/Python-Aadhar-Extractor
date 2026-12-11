"""Unit tests for deterministic field extractors and confidence abstention."""

from src.extraction.dob import extract_dob
from src.extraction.gender import extract_gender
from src.extraction.name import extract_name
from src.ocr.tesseract_engine import OcrLine, OcrToken


def _line(text: str, conf: float = 92.0, idx: int = 0) -> OcrLine:
    tok = OcrToken(text, conf, 10, idx * 30, 100, 20, 1, 1, idx + 1, 1)
    return OcrLine(
        text=text,
        mean_conf=conf,
        bbox=(10, idx * 30, 110, idx * 30 + 20),
        tokens=(tok,),
        block_num=1,
        par_num=1,
        line_num=idx + 1,
    )


def test_gender_female_not_shadowed_by_male() -> None:
    lines = [_line("DOB: 22/11/1988", idx=0), _line("FEMALE / Female", idx=1)]
    res = extract_gender(lines, dob_line_index=0)
    assert res.status == "extracted"
    assert res.value == "Female"


def test_gender_ignores_4_or_6_char_noise() -> None:
    lines = [_line("DOB: 22/11/1988", idx=0), _line("ABCD", idx=1), _line("XYZ123", idx=2)]
    res = extract_gender(lines, dob_line_index=0)
    assert res.value is None
    assert res.status == "not_found"


def test_dob_prefers_dob_over_issue_date_and_supports_year_only() -> None:
    lines = [
        _line("Issue Date: 12/01/2018", idx=0),
        _line("DOB: 19/08/1990", idx=1),
    ]
    res = extract_dob(lines)
    assert res.status == "extracted"
    assert res.value == "19/08/1990"

    yob_res = extract_dob([_line("Year of Birth: 1979", idx=0)])
    assert yob_res.status == "extracted"
    assert yob_res.value == "1979"

    spaced_res = extract_dob([_line("DOB: 14/10/1 989", idx=0)])
    assert spaced_res.status == "extracted"
    assert spaced_res.value == "14/10/1989"


def test_name_handles_single_word_and_skips_guardian_and_issue_suffix() -> None:
    single = extract_name([_line("Kaveri", idx=0), _line("DOB: 01/01/1985", idx=1)], dob_line_index=1)
    assert single.status == "extracted"
    assert single.value == "Kaveri"

    guardian = extract_name(
        [
            _line("KARTHIK TEST RECORD", idx=0),
            _line("C) S/O: SURESH TEST RECORD", idx=1),
            _line("DOB: 28/02/1983", idx=2),
        ],
        dob_line_index=2,
    )
    assert guardian.value == "KARTHIK TEST RECORD"

    merged = extract_name(
        [_line("Rohan IssueDateTrap Issue Date: 12/01/2018", idx=0), _line("DOB: 19/08/1990", idx=1)],
        dob_line_index=1,
    )
    assert merged.value == "Rohan IssueDateTrap"

    dob_noise = extract_name(
        [_line("Aarav Testuser", idx=0), _line("noisy label DOB: 09/07/1981", idx=1)],
        dob_line_index=1,
    )
    assert dob_noise.value == "Aarav Testuser"


def test_low_confidence_abstention() -> None:
    lines = [_line("Aarav Testuser", conf=22.0, idx=0), _line("DOB: 14/05/1992", conf=25.0, idx=1)]
    assert extract_name(lines, dob_line_index=1, min_confidence=40.0).status == "abstained"
    assert extract_dob(lines, min_confidence=40.0).status == "abstained"
