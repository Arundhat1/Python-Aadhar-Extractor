"""Prompt 23 tests for Indian passport classification, ICAO TD3 MRZ parsing, date guardrails, and API compatibility."""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.generate_passport_fixtures import build_td3_mrz
from src.api.app import create_app
from src.classification import classify_document
from src.config import AppConfig
from src.document_ai import extract_document_from_bytes
from src.extraction.passport import (
    compute_mrz_check_digit,
    extract_passport_fields,
    parse_td3_mrz,
    resolve_mrz_yymmdd,
)
from src.semantic.experimental_combined import text_to_ocr_lines

_EXT_ID = "testpassportlocalext0000000000000"
_EXT_ORIGIN = f"chrome-extension://{_EXT_ID}"
_EXT_TOKEN = "test-passport-token-554433"
_EXT_HEADERS = {"Origin": _EXT_ORIGIN, "X-Local-Token": _EXT_TOKEN}


def _test_config() -> AppConfig:
    return AppConfig(local_api_token=_EXT_TOKEN, allowed_extension_ids=(_EXT_ID,))


def test_passport_fixture_checksums_intact() -> None:
    checksum_path = Path("data/synthetic/passport/CHECKSUMS.sha256")
    assert checksum_path.exists()
    rows = [ln.strip() for ln in checksum_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 8
    for row in rows:
        expected_hash, rel_path = row.split(None, 1)
        target = Path(rel_path.strip())
        assert target.exists(), f"Missing frozen passport fixture: {target}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {target}"


def test_passport_classification_positive_and_negative() -> None:
    with_mrz = classify_document(
        text_to_ocr_lines(
            "REPUBLIC OF INDIA\nPassport No.: Z9876543\nNationality: IND\n"
            "P<INDVERMA<<AARAV<<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
            "Z9876543<9IND9205144M3108106<<<<<<<<<<<<<<08"
        )
    )
    assert with_mrz.document_type == "passport"

    without_mrz = classify_document(
        text_to_ocr_lines(
            "REPUBLIC OF INDIA\nPassport No.: M7654321\nNationality: INDIAN\n"
            "Date of Issue: 20/03/2022\nDate of Expiry: 19/03/2032\nPlace of Issue: AHMEDABAD"
        )
    )
    assert without_mrz.document_type == "passport"

    # Negative 1: Ordinary resume with Nationality/DOB must stay Resume
    resume_cls = classify_document(
        text_to_ocr_lines(
            "Rohan Demo\nNationality: Indian\nDate of Birth: 14/05/1992\n"
            "Email: rohan@example.org\nPhone: +91 9811223344\nWORK EXPERIENCE\n"
            "Engineer at Tech Pvt Ltd (4 years)\nEDUCATION\nB.Tech CSE"
        )
    )
    assert resume_cls.document_type == "resume"

    # Negative 2: Generic form with Name, Nationality, DOB must not become passport
    unrelated = classify_document(
        text_to_ocr_lines(
            "Registration Form\nFull Name: Sunita Demo\nNationality: Indian\nDate of Birth: 05/08/1990"
        )
    )
    assert unrelated.document_type != "passport"


def test_td3_mrz_parsing_check_digits_fillers_and_rejections() -> None:
    l1, l2 = build_td3_mrz("VERMA", "AARAV KUMAR NATH", "Z9876543", "IND", "920514", "M", "310810")
    valid = parse_td3_mrz(text_to_ocr_lines(f"{l1}\n{l2}"), reference_date=dt.date(2026, 6, 1))
    assert valid.detected is True
    assert valid.structural_valid is True
    assert valid.passport_check_valid is True
    assert valid.dob_check_valid is True
    assert valid.expiry_check_valid is True
    assert valid.optional_check_valid is True
    assert valid.composite_check_valid is True
    assert valid.full_name == "AARAV KUMAR NATH VERMA"
    assert valid.passport_number == "Z9876543"
    assert valid.nationality == "IND"
    assert valid.dob_str == "14/05/1992"
    assert valid.gender == "Male"
    assert valid.expiry_str == "10/08/2031"

    # Invalid line length (< 44 chars) must fail structural validation cleanly
    bad_len = parse_td3_mrz(text_to_ocr_lines(f"{l1[:-2]}\n{l2}"))
    assert bad_len.structural_valid is False
    assert "mrz_invalid_line_length" in bad_len.errors
    assert bad_len.passport_number is None

    # Helper to flip one single character deterministically
    def _flip_digit(s: str, idx: int) -> str:
        return s[:idx] + str((int(s[idx]) + 1) % 10) + s[idx + 1 :]

    # Corrupt passport number check digit (pos 9)
    bad_pp = parse_td3_mrz(text_to_ocr_lines(f"{l1}\n{_flip_digit(l2, 9)}"))
    assert bad_pp.passport_check_valid is False
    assert bad_pp.composite_check_valid is False
    assert bad_pp.passport_number is None

    # Corrupt DOB check digit (pos 19)
    bad_dob = parse_td3_mrz(text_to_ocr_lines(f"{l1}\n{_flip_digit(l2, 19)}"))
    assert bad_dob.dob_check_valid is False
    assert bad_dob.composite_check_valid is False
    assert bad_dob.dob_str is None

    # Corrupt expiry check digit (pos 27)
    bad_exp = parse_td3_mrz(text_to_ocr_lines(f"{l1}\n{_flip_digit(l2, 27)}"))
    assert bad_exp.expiry_check_valid is False
    assert bad_exp.composite_check_valid is False
    assert bad_exp.expiry_str is None

    # Corrupt composite check digit ONLY (pos 43) -> individual checks pass, composite fails -> reject MRZ fields
    bad_comp = parse_td3_mrz(text_to_ocr_lines(f"{l1}\n{_flip_digit(l2, 43)}"))
    assert bad_comp.passport_check_valid is True
    assert bad_comp.composite_check_valid is False
    assert bad_comp.passport_number is None
    assert bad_comp.dob_str is None
    assert bad_comp.expiry_str is None

    # Optional personal data check digit validation (pos 42)
    opt_data = "IND12345<<<<<<"
    bad_opt_cd = str((int(compute_mrz_check_digit(opt_data)) + 1) % 10)
    l2_opt_bad = l2[:28] + opt_data + bad_opt_cd + compute_mrz_check_digit(
        l2[:10] + l2[13:20] + l2[21:28] + opt_data + bad_opt_cd
    )
    bad_opt = parse_td3_mrz(text_to_ocr_lines(f"{l1}\n{l2_opt_bad}"))
    assert bad_opt.optional_check_valid is False
    assert "mrz_optional_check_digit_failed" in bad_opt.errors


def test_mrz_century_resolution_and_date_guardrails() -> None:
    ref = dt.date(2026, 6, 1)

    # DOB boundaries
    d1, s1, amb1, _ = resolve_mrz_yymmdd("920514", kind="dob", reference_date=ref)
    assert s1 == "14/05/1992" and amb1 is False
    d2, s2, amb2, _ = resolve_mrz_yymmdd("050819", kind="dob", reference_date=ref)
    assert s2 == "19/08/2005" and amb2 is False
    # 240310 could be 1924 (age 102) or 2024 (age 2) -> ambiguous without 4-digit VIZ confirmation
    _, s3, amb3, _ = resolve_mrz_yymmdd("240310", kind="dob", reference_date=ref)
    assert s3 == "10/03/2024" and amb3 is True

    # Expiry boundaries
    _, e1, eamb1, _ = resolve_mrz_yymmdd("310810", kind="expiry", reference_date=ref)
    assert e1 == "10/08/2031" and eamb1 is False
    _, e2, eamb2, _ = resolve_mrz_yymmdd("980510", kind="expiry", reference_date=ref)
    assert e2 == "10/05/1998" and eamb2 is False
    _, _, eamb3, _ = resolve_mrz_yymmdd("450510", kind="expiry", reference_date=ref)
    assert eamb3 is True

    # Chronological date ordering violation triggers manual review
    l1, l2 = build_td3_mrz("SINGH", "AMIT", "A1234567", "IND", "920514", "M", "310810")
    bad_order = extract_passport_fields(
        text_to_ocr_lines(
            f"REPUBLIC OF INDIA\nDate of Issue: 01/01/1990\n{l1}\n{l2}"
        ),
        reference_date=ref,
    )
    assert "passport:invalid_date_order_dob_after_issue" in bad_order.review_reasons

    # Conflicting MRZ vs VIZ Passport No preserves MRZ and records conflict for review
    conflict_res = extract_passport_fields(
        text_to_ocr_lines(
            f"REPUBLIC OF INDIA\nPassport No.: P0000001\n{l1}\n{l2}"
        ),
        reference_date=ref,
    )
    assert conflict_res.fields["identity.passport_number"].value == "A1234567"
    assert "identity.passport_number:mrz_visual_conflict" in conflict_res.review_reasons
    assert conflict_res.conflicting_candidates["identity.passport_number"][0]["value"] == "P0000001"


def test_passport_frozen_fixtures_expired_invalid_and_api_flows() -> None:
    # 1. Valid text-layer passport
    p1 = Path("data/synthetic/passport/files/passport_valid_mrz_text.pdf")
    r1 = extract_document_from_bytes(p1.read_bytes(), filename=p1.name)
    assert r1.document_type == "passport"
    assert r1.input_format == "pdf_text"
    assert r1.status == "success"
    assert r1.needs_manual_review is False
    assert r1.gliner_status == "not_required"
    assert r1.fields["identity.passport_number"].value == "Z9876543"
    assert r1.fields["identity.passport_number"].validation_status == "mrz_verified"
    assert r1.fields["person.name"].value == "AARAV KUMAR VERMA"
    assert r1.fields["person.date_of_birth"].value == "14/05/1992"
    assert r1.fields["identity.passport_issue_date"].value == "11/08/2021"
    assert r1.fields["identity.passport_expiry"].value == "10/08/2031"
    assert r1.fields["identity.place_of_issue"].value == "BENGALURU"
    assert r1.fields["person.address"].value == "42 Lavelle Road, Bengaluru 560001"
    assert r1.fields["identity.passport_number"].source_page == 1

    # 2. Expired passport remains extractable and explicitly flags expired validation_status + warning
    p_exp = Path("data/synthetic/passport/files/passport_expired_text.pdf")
    r_exp = extract_document_from_bytes(p_exp.read_bytes(), filename=p_exp.name)
    assert r_exp.document_type == "passport"
    assert r_exp.status == "success"
    assert r_exp.fields["identity.passport_expiry"].value == "04/06/2024"
    assert r_exp.fields["identity.passport_expiry"].validation_status == "expired"
    assert any("expired" in w.lower() for w in r_exp.warnings)

    # 3. Visual-only passport without MRZ extracts labeled fields + flags manual review
    p_no_mrz = Path("data/synthetic/passport/files/passport_no_mrz_text.pdf")
    r_no_mrz = extract_document_from_bytes(p_no_mrz.read_bytes(), filename=p_no_mrz.name)
    assert r_no_mrz.status == "partial"
    assert r_no_mrz.needs_manual_review is True
    assert "passport_mrz_not_detected" in r_no_mrz.review_reasons
    assert r_no_mrz.fields["person.name"].value == "ROHAN PATEL"
    assert r_no_mrz.fields["person.address"].value is None

    # 4. Invalid MRZ check digit rejects corrupted passport_number safely
    p_bad = Path("data/synthetic/passport/files/passport_invalid_mrz_check_text.pdf")
    r_bad = extract_document_from_bytes(p_bad.read_bytes(), filename=p_bad.name)
    assert r_bad.needs_manual_review is True
    assert r_bad.fields["identity.passport_number"].field_status == "invalid"
    assert r_bad.fields["identity.passport_number"].validation_status == "rejected_mrz_checksum"
    assert r_bad.fields["identity.passport_number"].value is None

    # 5. Multi-line address + unlabelled print date ignored
    p_addr = Path("data/synthetic/passport/files/passport_issue_place_address_text.pdf")
    r_addr = extract_document_from_bytes(p_addr.read_bytes(), filename=p_addr.name)
    assert r_addr.fields["person.address"].value == "10 FC Road, Pune, Maharashtra 411004"
    assert r_addr.fields["person.date_of_birth"].value == "09/09/1994"
    assert r_addr.fields["identity.passport_issue_date"].value == "12/02/2023"

    # 6. API endpoint for both text-layer and image-only OCR PDF
    app = create_app(config=_test_config())
    client = TestClient(app)
    with p1.open("rb") as f:
        api_res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": (p1.name, f, "application/pdf")},
        )
    assert api_res.status_code == 200
    api_body = api_res.json()
    assert api_body["document_type"] == "passport"
    assert api_body["fields"]["identity.passport_number"]["value"] == "Z9876543"
    assert isinstance(api_body["fields"]["person.name"]["conflicting_candidates"], list)

    p_img = Path("data/synthetic/passport/files/passport_valid_mrz_image.pdf")
    with p_img.open("rb") as f:
        img_res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": (p_img.name, f, "application/pdf")},
        )
    assert img_res.status_code == 200
    img_body = img_res.json()
    assert img_body["document_type"] == "passport"
    assert img_body["input_format"] == "pdf_image"
    assert img_body["extraction_method"] == "tesseract_plus_rapidocr_mrz_fallback"
    assert img_body["fields"]["identity.passport_number"]["value"] == "K1234567"
    assert img_body["fields"]["identity.passport_number"]["validation_status"] == "mrz_verified"
    assert img_body["fields"]["identity.passport_issue_date"]["value"] == "15/01/2020"
    assert img_body["fields"]["identity.place_of_issue"]["value"] == "MUMBAI"
