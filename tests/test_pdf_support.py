"""Integration, validation, security, and regression tests for Prompt 20 single-page PDF support."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import AppConfig
from src.document_ai import LazyGlinerManager, extract_document_from_bytes
from src.preprocessing.pdf_processing import PdfValidationError, inspect_and_extract_pdf_page1
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor

_EXT_ID = "abcdefghijklmnopabcdefghijklmnop"
_EXT_ORIGIN = f"chrome-extension://{_EXT_ID}"
_TEST_TOKEN = "pdf-test-local-token"
_HEADERS = {"X-Local-Token": _TEST_TOKEN, "Origin": _EXT_ORIGIN}
_PDF_DIR = Path("data/synthetic/pdf")


def _make_client(**cfg_overrides) -> TestClient:
    app = create_app(config=AppConfig(local_api_token=_TEST_TOKEN, **cfg_overrides))
    return TestClient(app)


def test_pdf_fixture_checksums_intact() -> None:
    checksums = _PDF_DIR / "CHECKSUMS.sha256"
    assert checksums.exists()
    rows = [ln.strip() for ln in checksums.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 13
    for row in rows:
        expected_hash, rel_path = row.split(None, 1)
        actual_hash = hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Synthetic PDF fixture modified: {rel_path}"


def test_text_layer_aadhaar_pan_and_resume_pdfs() -> None:
    mgr = LazyGlinerManager(
        factory=lambda: GlinerSemanticExtractor(GlinerConfig(device="cpu", local_files_only=True))
    )
    client = TestClient(create_app(config=AppConfig(local_api_token=_TEST_TOKEN), gliner_manager=mgr))

    # 1. Text-layer Aadhaar PDF (must NOT load GLiNER)
    aad_bytes = (_PDF_DIR / "files/pdf_text_aadhaar.pdf").read_bytes()
    r_aad = client.post(
        "/extract-document",
        headers=_HEADERS,
        files={"file": ("pdf_text_aadhaar.pdf", aad_bytes, "application/pdf")},
    )
    assert r_aad.status_code == 200
    b_aad = r_aad.json()
    assert b_aad["document_type"] == "aadhaar"
    assert b_aad["input_format"] == "pdf_text"
    assert b_aad["page_count"] == 1
    assert b_aad["pages_processed"] == 1
    assert b_aad["gliner_status"] == "not_required"
    assert b_aad["fields"]["identity.aadhaar_number"]["value"] == "999000000011"
    assert b_aad["fields"]["identity.aadhaar_number"]["verhoeff_valid"] is True
    assert b_aad["fields"]["person.name"]["value"] == "Aarav Testuser"
    assert b_aad["fields"]["person.date_of_birth"]["value"] == "14/05/1992"
    assert b_aad["fields"]["person.gender"]["value"] == "Male"
    assert mgr.is_loaded is False

    # 2. Text-layer PAN PDF (must NOT load GLiNER)
    pan_bytes = (_PDF_DIR / "files/pdf_text_pan.pdf").read_bytes()
    r_pan = client.post(
        "/extract-document",
        headers=_HEADERS,
        files={"file": ("pdf_text_pan.pdf", pan_bytes, "application/pdf")},
    )
    assert r_pan.status_code == 200
    b_pan = r_pan.json()
    assert b_pan["document_type"] == "pan"
    assert b_pan["input_format"] == "pdf_text"
    assert b_pan["gliner_status"] == "not_required"
    assert b_pan["fields"]["identity.pan_number"]["value"] == "ABCDE1234F"
    assert b_pan["fields"]["person.name"]["value"] == "ROHAN TESTCARD"
    assert b_pan["fields"]["person.fathers_name"]["value"] == "SURESH TESTCARD"
    assert b_pan["fields"]["person.date_of_birth"]["value"] == "18/07/1991"
    assert mgr.is_loaded is False

    # 3. Text-layer Resume PDF (lazy-loads GLiNER & preserves provenance)
    res_bytes = (_PDF_DIR / "files/pdf_text_resume.pdf").read_bytes()
    r_res = client.post(
        "/extract-document",
        headers=_HEADERS,
        files={"file": ("pdf_text_resume.pdf", res_bytes, "application/pdf")},
    )
    assert r_res.status_code == 200
    b_res = r_res.json()
    assert b_res["document_type"] == "resume"
    assert b_res["input_format"] == "pdf_text"
    assert b_res["gliner_status"] == "loaded"
    assert b_res["fields"]["person.name"]["value"] == "Kavya Pdfdemo"
    assert b_res["fields"]["person.phone"]["value"] == "+91 9811223344"
    assert b_res["fields"]["person.email"]["value"] == "kavya.pdf@example.org"
    assert b_res["fields"]["employment.company"]["value"] == "Aravalli Data Labs Pvt Ltd"
    assert b_res["fields"]["education.institution"]["value"] == "Jaipur Synthetic Institute"
    assert "deterministic_candidate" in b_res["fields"]["person.name"]
    assert "selected_source" in b_res["fields"]["person.name"]
    assert "disagreement" in b_res["fields"]["person.name"]


def test_image_only_and_mixed_pdfs_route_through_ocr() -> None:
    client = _make_client()

    for fn, exp_doc, exp_fmt in (
        ("pdf_image_aadhaar.pdf", "aadhaar", "pdf_image"),
        ("pdf_image_pan.pdf", "pan", "pdf_image"),
        ("pdf_mixed_text_and_image.pdf", "aadhaar", "pdf_image"),
    ):
        raw = (_PDF_DIR / "files" / fn).read_bytes()
        res = client.post(
            "/extract-document",
            headers=_HEADERS,
            files={"file": (fn, raw, "application/pdf")},
        )
        assert res.status_code == 200, fn
        body = res.json()
        assert body["input_format"] == exp_fmt
        assert body["document_type"] == exp_doc
        assert body["quality"] is not None


def test_multipage_pdf_processes_page1_only_and_flags_manual_review() -> None:
    client = _make_client()
    raw = (_PDF_DIR / "files/pdf_multipage_aadhaar.pdf").read_bytes()
    res = client.post(
        "/extract-document",
        headers=_HEADERS,
        files={"file": ("pdf_multipage_aadhaar.pdf", raw, "application/pdf")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["input_format"] == "pdf_text"
    assert body["page_count"] == 2
    assert body["pages_processed"] == 1
    assert body["status"] == "partial"
    assert body["needs_manual_review"] is True
    assert "multipage_pdf_page1_only" in body["review_reasons"]
    # Page 1 values retained; Page 2 identity ignored
    assert body["fields"]["person.name"]["value"] == "Priya Demofixture"
    assert body["fields"]["identity.aadhaar_number"]["value"] == "999000000024"


def test_pdf_rejections_encrypted_corrupt_zeropage_oversized_and_mismatch() -> None:
    client = _make_client()

    for bad_fn in ("pdf_encrypted.pdf", "pdf_corrupt.pdf", "pdf_zeropage.pdf"):
        raw = (_PDF_DIR / "files" / bad_fn).read_bytes()
        res = client.post(
            "/extract-document",
            headers=_HEADERS,
            files={"file": (bad_fn, raw, "application/pdf")},
        )
        assert res.status_code == 422, f"{bad_fn} returned {res.status_code}: {res.text}"

    with pytest.raises(PdfValidationError, match="zero pages"):
        inspect_and_extract_pdf_page1((_PDF_DIR / "files/pdf_zeropage.pdf").read_bytes())

    # Oversized PDF -> 413
    small_client = _make_client(max_upload_bytes=120)
    big_res = small_client.post(
        "/extract-document",
        headers=_HEADERS,
        files={
            "file": (
                "pdf_text_aadhaar.pdf",
                (_PDF_DIR / "files/pdf_text_aadhaar.pdf").read_bytes(),
                "application/pdf",
            )
        },
    )
    assert big_res.status_code == 413

    # PNG bytes disguised as .pdf -> 415
    png_bytes = Path("data/synthetic/images/synth_001.png").read_bytes()
    fake_pdf = client.post(
        "/extract-document",
        headers=_HEADERS,
        files={"file": ("fake.pdf", png_bytes, "application/pdf")},
    )
    assert fake_pdf.status_code == 415

    # PDF bytes disguised as .png -> 415
    pdf_bytes = (_PDF_DIR / "files/pdf_text_aadhaar.pdf").read_bytes()
    fake_png = client.post(
        "/extract-document",
        headers=_HEADERS,
        files={"file": ("fake.png", pdf_bytes, "image/png")},
    )
    assert fake_png.status_code == 415


def test_pdf_render_dimension_cap_and_extract_contract_and_extension_accept() -> None:
    # Oversized PDF MediaBox (e.g. 2000pt x 2000pt) must respect max_render_dim=3600
    huge_page = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2400 2400] >>\nendobj\n"
        b"xref\n0 4\n0000000000 65535 f \n"
        b"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    )
    # Blank page still raises PdfValidationError (blank/uniform) after bounded render without OOM.
    with pytest.raises(PdfValidationError):
        inspect_and_extract_pdf_page1(huge_page, max_render_dim=1200)

    # /extract remains strictly image-only (rejects application/pdf with 415).
    client = _make_client()
    pdf_bytes = (_PDF_DIR / "files/pdf_text_aadhaar.pdf").read_bytes()
    legacy_res = client.post(
        "/extract",
        files={"file": ("pdf_text_aadhaar.pdf", pdf_bytes, "application/pdf")},
    )
    assert legacy_res.status_code == 415

    # Auth/Origin security still enforced on PDF uploads.
    unauth = client.post(
        "/extract-document",
        files={"file": ("pdf_text_aadhaar.pdf", pdf_bytes, "application/pdf")},
    )
    assert unauth.status_code == 401

    # Chrome extension accepts .pdf with zero extra permissions.
    popup_html = Path("extension/popup.html").read_text(encoding="utf-8")
    popup_js = Path("extension/popup.js").read_text(encoding="utf-8")
    manifest = json.loads(Path("extension/manifest.json").read_text(encoding="utf-8"))
    assert ".pdf" in popup_html and "application/pdf" in popup_html
    assert '".pdf"' in popup_js
    assert manifest["permissions"] == []
