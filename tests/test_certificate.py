"""Prompt 22 tests for certificate classification, extraction, date/signatory guardrails, and API compatibility."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.classification import classify_document
from src.config import AppConfig
from src.document_ai import extract_document_from_bytes
from src.extraction.certificate import extract_certificate_fields
from src.semantic.experimental_combined import text_to_ocr_lines

_EXT_ID = "testcertlocalextensionid000000000"
_EXT_ORIGIN = f"chrome-extension://{_EXT_ID}"
_EXT_TOKEN = "test-cert-token-987654"
_EXT_HEADERS = {"Origin": _EXT_ORIGIN, "X-Local-Token": _EXT_TOKEN}


def _test_config() -> AppConfig:
    return AppConfig(local_api_token=_EXT_TOKEN, allowed_extension_ids=(_EXT_ID,))


def test_certificate_fixture_checksums_intact() -> None:
    checksum_path = Path("data/synthetic/certificate/CHECKSUMS.sha256")
    assert checksum_path.exists()
    rows = [ln.strip() for ln in checksum_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 8
    for row in rows:
        expected_hash, rel_path = row.split(None, 1)
        target = Path(rel_path.strip())
        assert target.exists(), f"Missing frozen certificate fixture: {target}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {target}"


def test_certificate_classification_positive_and_negative() -> None:
    edu_cert = classify_document(
        text_to_ocr_lines(
            "Nalanda Synthetic University\nDEGREE CERTIFICATE\n"
            "This is to certify that Ananya DemoRecipient has successfully completed B.Tech in CSE.\n"
            "Certificate No: NSU-2024-101\nIssued on: 18/06/2024"
        )
    )
    assert edu_cert.document_type == "certificate"
    assert edu_cert.confidence > 0.5

    prof_cert = classify_document(
        text_to_ocr_lines(
            "Certificate of Completion\nAwarded to Meera CloudSample\n"
            "Issued by: Sahyadri Cloud Academy\nCompleted on: 09/11/2024\nCredential ID: SCA-101"
        )
    )
    assert prof_cert.document_type == "certificate"

    # Negative 1: Ordinary resume with Certifications / University / Diploma stays Resume
    resume_cls = classify_document(
        text_to_ocr_lines(
            "Rohan ResumeDemo\nEmail: rohan@example.org\nPhone: +91 9811223344\n"
            "WORK EXPERIENCE\nSenior Software Engineer at Acme Pvt Ltd (4 years)\n"
            "EDUCATION\nB.Tech, National University\nCERTIFICATIONS\nCloud Certificate"
        )
    )
    assert resume_cls.document_type == "resume"

    # Negative 2: Unrelated notices with isolated single keywords must not become certificate
    for unrelated in (
        "University Library Notice: Please return borrowed books before Friday.",
        "Annual Institute Sports Meet Schedule - Grounds open at 8 AM.",
        "Store the certificate file inside the archive directory.",
        "General Diploma handbook table of contents.",
    ):
        cls_res = classify_document(text_to_ocr_lines(unrelated))
        assert cls_res.document_type != "certificate", f"False positive for: {unrelated}"


def test_certificate_extraction_fields_and_abstention() -> None:
    # 1. Text-layer educational degree certificate (with department & serial number, distinct issuer)
    p_deg = Path("data/synthetic/certificate/files/cert_degree_text.pdf")
    res_deg = extract_document_from_bytes(p_deg.read_bytes(), filename=p_deg.name)
    assert res_deg.document_type == "certificate"
    assert res_deg.input_format == "pdf_text"
    assert res_deg.status == "success"
    assert res_deg.needs_manual_review is False
    assert res_deg.gliner_status == "not_required"
    assert res_deg.fields["person.name"].value == "Ananya DemoRecipient"
    assert res_deg.fields["education.institution"].value == "Nalanda Synthetic University"
    assert res_deg.fields["education.qualification"].value == "Bachelor of Technology"
    assert res_deg.fields["education.department"].value == "Computer Science"
    assert res_deg.fields["certificate.date"].value == "18/06/2024"
    assert res_deg.fields["certificate.number"].value == "NSU-2024-88412"
    assert res_deg.fields["certificate.issuer"].value == "Dr. R. K. Verma"
    assert res_deg.fields["person.date_of_birth"].value is None
    assert res_deg.fields["person.date_of_birth"].field_status == "missing"
    assert res_deg.fields["person.name"].source_page == 1

    # 2. Text-layer professional course certificate (abstains cleanly on department & institution)
    p_course = Path("data/synthetic/certificate/files/cert_course_text.pdf")
    res_course = extract_document_from_bytes(p_course.read_bytes(), filename=p_course.name)
    assert res_course.document_type == "certificate"
    assert res_course.status == "success"
    assert res_course.needs_manual_review is False
    assert res_course.fields["person.name"].value == "Meera CloudSample"
    assert res_course.fields["education.institution"].value is None
    assert res_course.fields["education.department"].value is None
    assert res_course.fields["education.qualification"].value == "Professional Certificate in Cloud Architecture"
    assert res_course.fields["certificate.issuer"].value == "Sahyadri Cloud Academy"
    assert res_course.fields["certificate.number"].value == "SCA-CLD-2024-0091"
    assert res_course.fields["certificate.date"].value == "09/11/2024"


def test_certificate_date_and_signatory_guardrails() -> None:
    # 1. Explicit DOB remains DOB while Completion Date remains certificate.date
    p_dip = Path("data/synthetic/certificate/files/cert_diploma_text.pdf")
    res_dip = extract_document_from_bytes(p_dip.read_bytes(), filename=p_dip.name)
    assert res_dip.document_type == "certificate"
    assert res_dip.fields["person.date_of_birth"].value == "14/08/2002"
    assert res_dip.fields["certificate.date"].value == "22/05/2023"
    assert res_dip.fields["certificate.number"].value is None
    assert res_dip.fields["education.department"].value == "Mechanical Engineering"

    # 2. Unlabelled date triggers manual review and NEVER leaks into person.date_of_birth
    p_guard = Path("data/synthetic/certificate/files/cert_guardrail_unlabelled_date.pdf")
    res_guard = extract_document_from_bytes(p_guard.read_bytes(), filename=p_guard.name)
    assert res_guard.document_type == "certificate"
    assert res_guard.status == "partial"
    assert res_guard.needs_manual_review is True
    assert "certificate.date:unlabelled_date_requires_review" in res_guard.review_reasons
    assert res_guard.fields["person.date_of_birth"].value is None
    assert res_guard.fields["person.name"].value == "Neha GuardrailTest"
    assert res_guard.fields["certificate.issuer"].value == "Dr. Ashok Signatory"
    # Signatory must never replace recipient
    assert "Ashok" not in (res_guard.fields["person.name"].value or "")

    # 3. Multiple dates on same line keep semantic label context; multiple issue dates flag review
    same_line = extract_certificate_fields(
        text_to_ocr_lines(
            "Student Name: Kirti TwoDates | DOB: 05/03/2001 | Issued on: 19/07/2024"
        )
    )
    assert same_line.fields["person.date_of_birth"].value == "05/03/2001"
    assert same_line.fields["certificate.date"].value == "19/07/2024"

    ambig_dates = extract_certificate_fields(
        text_to_ocr_lines(
            "Certificate of Completion\nAwarded to Dev MultiDate\n"
            "Completed on: 10/05/2024\nIssued on: 18/05/2024"
        )
    )
    assert ambig_dates.fields["certificate.date"].status == "abstained"
    assert "certificate.date:multiple_labeled_dates" in ambig_dates.review_reasons
    assert ambig_dates.conflicting_candidates["certificate.date"][0]["value"] == "10/05/2024"
    assert ambig_dates.fields["person.date_of_birth"].value is None


def test_certificate_image_only_ocr_pdfs_and_api_endpoint() -> None:
    app = create_app(config=_test_config())
    client = TestClient(app)

    for pdf_name, expected_name, expected_qual, expected_dept, expected_num in (
        ("cert_degree_image.pdf", "Karthik ImageTest", "Master of Technology", "Data Analytics", "BSIT-MT-2024-310"),
        ("cert_course_image.pdf", "Priya SafetyTest", "Workplace Safety and Compliance", None, None),
    ):
        p = Path("data/synthetic/certificate/files") / pdf_name
        with p.open("rb") as f:
            resp = client.post(
                "/extract-document",
                headers=_EXT_HEADERS,
                files={"file": (p.name, f, "application/pdf")},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["document_type"] == "certificate"
        assert body["input_format"] == "pdf_image"
        assert body["page_count"] == 1
        assert body["pages_processed"] == 1
        assert body["fields"]["person.name"]["value"] == expected_name
        assert body["fields"]["person.name"]["source_page"] == 1
        assert body["fields"]["education.qualification"]["value"] == expected_qual
        assert body["fields"]["education.department"]["value"] == expected_dept
        assert body["fields"]["certificate.number"]["value"] == expected_num
        assert body["fields"]["person.date_of_birth"]["value"] is None
        assert isinstance(body["fields"]["certificate.date"]["conflicting_candidates"], list)
