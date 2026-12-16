"""Prompt 25 Phase B regression tests for narrowly scoped Passport MRZ RapidOCR fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from scripts.generate_passport_fixtures import build_td3_mrz
from src.api.app import create_app
from src.config import AppConfig
from src.document_ai import LazyRapidOcrManager, extract_document_from_bytes
from src.ocr.experimental_rapidocr import RapidOcrAdapter, RapidOcrConfig
from src.ocr.tesseract_engine import OcrBlock, OcrDocument
from src.semantic.experimental_combined import text_to_ocr_lines

_EXT_ID = "testpassportfbext000000000000000"
_EXT_ORIGIN = f"chrome-extension://{_EXT_ID}"
_EXT_TOKEN = "test-passport-fb-token-998877"
_EXT_HEADERS = {"Origin": _EXT_ORIGIN, "X-Local-Token": _EXT_TOKEN}


def _counting_rapidocr_manager() -> tuple[LazyRapidOcrManager, list[int]]:
    calls = [0]

    class _CountingAdapter(RapidOcrAdapter):
        def load(self) -> float:
            calls[0] += 1
            return super().load()

    return LazyRapidOcrManager(factory=lambda: _CountingAdapter(RapidOcrConfig(rec_lang="en"))), calls


def test_phase_a_scan_diversity_checksums_intact() -> None:
    checksum_path = Path("data/synthetic/passport_mrz_scans/CHECKSUMS.sha256")
    assert checksum_path.exists()
    rows = [ln.strip() for ln in checksum_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 6
    for row in rows:
        expected_hash, rel_path = row.split(None, 1)
        target = Path(rel_path.strip())
        assert target.exists(), f"Missing frozen scan fixture: {target}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {target}"


def test_tesseract_mrz_success_does_not_invoke_rapidocr_and_scans_recover() -> None:
    mgr, calls = _counting_rapidocr_manager()

    # Valid Tesseract MRZ docs must NOT load/invoke RapidOCR
    for fname in ("passport_mrz_skew_4deg.pdf", "passport_mrz_lowres.pdf", "passport_mrz_blur_jpeg.pdf"):
        p = Path("data/synthetic/passport_mrz_scans/files") / fname
        res = extract_document_from_bytes(p.read_bytes(), filename=p.name, rapidocr_manager=mgr)
        assert res.document_type == "passport"
        assert res.extraction_method == "deterministic_passport_td3"
        assert res.fields["identity.passport_number"].value == "K1234567"
        assert res.fields["identity.passport_number"].validation_status == "mrz_verified"
    assert calls[0] == 0

    # Structural failure in Tesseract (baseline + perspective) triggers RapidOCR EN fallback once & recovers 9/9
    for p in (
        Path("data/synthetic/passport/files/passport_valid_mrz_image.pdf"),
        Path("data/synthetic/passport_mrz_scans/files/passport_mrz_perspective.pdf"),
    ):
        res = extract_document_from_bytes(p.read_bytes(), filename=p.name, rapidocr_manager=mgr)
        assert res.document_type == "passport"
        assert res.extraction_method == "tesseract_plus_rapidocr_mrz_fallback"
        assert res.status == "success"
        assert res.needs_manual_review is False
        assert res.fields["identity.passport_number"].value == "K1234567"
        assert res.fields["person.name"].value == "PRIYA DEVI RAO"
        assert res.fields["identity.passport_number"].validation_status == "mrz_verified"
    assert calls[0] == 1  # Loaded once and reused across both triggered fallback calls


def test_tesseract_check_digit_failure_invokes_fallback_and_both_fail_abstains() -> None:
    l1, l2_good = build_td3_mrz("RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114")
    _, l2_bad_cd = build_td3_mrz(
        "RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114", corrupt_passport_cd=True
    )

    # 1) Simulate Tesseract reading valid-looking 44-char MRZ with bad check digit -> fallback invoked -> recovers
    tess_bad_lines = text_to_ocr_lines(
        f"REPUBLIC OF INDIA\nPassport No.: K1234567\nPlace of Issue: MUMBAI\n{l1}\n{l2_bad_cd}"
    )
    tess_doc = OcrDocument(lines=tess_bad_lines, tokens=[], blocks=[], image_width=1000, image_height=800)

    class _FakeGoodAdapter:
        def load(self) -> float:
            return 0.01

        def run_full_ocr(self, image, psm: int = 3):
            return text_to_ocr_lines(
                f"REPUBLIC OF INDIA\nPassport No.: K1234567\nPlace of Issue: MUMBAI\n{l1}\n{l2_good}"
            ), []

    mgr_good = LazyRapidOcrManager(factory=lambda: _FakeGoodAdapter())  # type: ignore[arg-type]
    p = Path("data/synthetic/passport/files/passport_valid_mrz_image.pdf")
    with patch("src.document_ai.run_structured_ocr", return_value=tess_doc):
        res_rec = extract_document_from_bytes(p.read_bytes(), filename=p.name, rapidocr_manager=mgr_good)
    assert res_rec.extraction_method == "tesseract_plus_rapidocr_mrz_fallback"
    assert res_rec.fields["identity.passport_number"].value == "K1234567"
    assert res_rec.fields["identity.passport_number"].validation_status == "mrz_verified"

    # 2) Both Tesseract & RapidOCR produce bad check digit -> reject invalid MRZ cleanly and require manual review
    class _FakeBadAdapter:
        def load(self) -> float:
            return 0.01

        def run_full_ocr(self, image, psm: int = 3):
            return text_to_ocr_lines(f"REPUBLIC OF INDIA\n{l1}\n{l2_bad_cd}"), []

    mgr_bad = LazyRapidOcrManager(factory=lambda: _FakeBadAdapter())  # type: ignore[arg-type]
    with patch("src.document_ai.run_structured_ocr", return_value=tess_doc):
        res_both_bad = extract_document_from_bytes(p.read_bytes(), filename=p.name, rapidocr_manager=mgr_bad)
    assert res_both_bad.needs_manual_review is True
    assert "passport_mrz_fallback_failed" in res_both_bad.review_reasons
    assert res_both_bad.fields["identity.passport_number"].field_status == "invalid"
    assert res_both_bad.fields["identity.passport_number"].value is None


def test_conflicting_ocr_candidates_and_rapidocr_unavailable() -> None:
    l1, l2_good = build_td3_mrz("RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114")
    _, l2_bad_cd = build_td3_mrz(
        "RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114", corrupt_passport_cd=True
    )
    tess_lines = text_to_ocr_lines(
        f"REPUBLIC OF INDIA\nPlace of Issue: CHENNAI\n{l1}\n{l2_bad_cd}"
    )
    tess_doc = OcrDocument(lines=tess_lines, tokens=[], blocks=[], image_width=1000, image_height=800)

    class _ConflictAdapter:
        def load(self) -> float:
            return 0.01

        def run_full_ocr(self, image, psm: int = 3):
            return text_to_ocr_lines(
                f"REPUBLIC OF INDIA\nPlace of Issue: MUMBAI\n{l1}\n{l2_good}"
            ), []

    mgr_conflict = LazyRapidOcrManager(factory=lambda: _ConflictAdapter())  # type: ignore[arg-type]
    p = Path("data/synthetic/passport/files/passport_valid_mrz_image.pdf")
    with patch("src.document_ai.run_structured_ocr", return_value=tess_doc):
        res_conf = extract_document_from_bytes(p.read_bytes(), filename=p.name, rapidocr_manager=mgr_conflict)
    assert res_conf.needs_manual_review is True
    assert "identity.place_of_issue:ocr_engine_conflict" in res_conf.review_reasons
    poi = res_conf.fields["identity.place_of_issue"]
    assert poi.disagreement is True
    assert poi.manual_review_required is True
    assert any(c.get("value") == "CHENNAI" for c in poi.conflicting_candidates)
    assert any(c.get("value") == "MUMBAI" for c in poi.conflicting_candidates)

    # Unavailable RapidOCR handles RuntimeError cleanly and falls back to manual review
    def _boom():
        raise RuntimeError("mock_rapidocr_missing")

    mgr_unavail = LazyRapidOcrManager(factory=_boom)
    with patch("src.document_ai.run_structured_ocr", return_value=tess_doc):
        res_unavail = extract_document_from_bytes(p.read_bytes(), filename=p.name, rapidocr_manager=mgr_unavail)
    assert res_unavail.needs_manual_review is True
    assert "rapidocr_mrz_fallback_unavailable" in res_unavail.review_reasons
    assert res_unavail.fields["identity.passport_number"].field_status == "invalid"


def test_isolation_non_passport_text_layer_and_api_never_trigger_fallback() -> None:
    mgr, calls = _counting_rapidocr_manager()
    app = create_app(
        config=AppConfig(local_api_token=_EXT_TOKEN, allowed_extension_ids=(_EXT_ID,)),
        rapidocr_manager=mgr,
    )
    client = TestClient(app)

    # Text-layer passport, Aadhaar PNG, PAN PNG, Certificate PDF must NEVER invoke RapidOCR
    targets = [
        ("passport_valid_mrz_text.pdf", Path("data/synthetic/passport/files/passport_valid_mrz_text.pdf"), "application/pdf"),
        ("synth_002.png", Path("data/synthetic/images/synth_002.png"), "image/png"),
        ("pan_001.png", Path("data/synthetic/multidoc/images/pan_001.png"), "image/png"),
        ("cert_degree_text.pdf", Path("data/synthetic/certificate/files/cert_degree_text.pdf"), "application/pdf"),
    ]
    for fname, path, mime in targets:
        with path.open("rb") as f:
            resp = client.post(
                "/extract-document",
                headers=_EXT_HEADERS,
                files={"file": (fname, f, mime)},
            )
        assert resp.status_code == 200
    assert calls[0] == 0
