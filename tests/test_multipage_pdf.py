"""Prompt 21 multi-page PDF extraction, provenance, partial-failure, and regression tests."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pypdf
from fastapi.testclient import TestClient
from PIL import Image

from src.api.app import DocumentFieldResponse, create_app
from src.config import AppConfig
from src.document_ai import (
    RESUME_FIELDS,
    DocumentFieldView,
    LazyGlinerManager,
    _merge_resume_page_fields,
    extract_document_from_bytes,
)
from src.preprocessing.pdf_processing import MAX_MULTIPAGE_PDF_PAGES
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor

_EXT_ID = "testlocalextensionid000000000000"
_EXT_ORIGIN = f"chrome-extension://{_EXT_ID}"
_EXT_TOKEN = "test-local-token-123456"
_EXT_HEADERS = {
    "Origin": _EXT_ORIGIN,
    "X-Local-Token": _EXT_TOKEN,
}


def _test_config() -> AppConfig:
    return AppConfig(
        local_api_token=_EXT_TOKEN,
        allowed_extension_ids=(_EXT_ID,),
    )


def _image_file_to_pdf_bytes(img_path: Path) -> bytes:
    with Image.open(img_path) as im:
        buf = BytesIO()
        im.convert("RGB").save(buf, format="PDF", resolution=150.0)
        return buf.getvalue()


def test_multipage_pdf_fixture_checksums_intact() -> None:
    checksum_path = Path("data/synthetic/pdf_multipage/CHECKSUMS.sha256")
    assert checksum_path.exists()
    rows = [ln.strip() for ln in checksum_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 11
    for row in rows:
        expected_hash, rel_path = row.split(None, 1)
        target = Path(rel_path.strip())
        assert target.exists(), f"Missing frozen multi-page fixture: {target}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {target}"


def test_multipage_resume_2page_and_3page_extraction_and_page_order() -> None:
    mgr = LazyGlinerManager()

    p2 = Path("data/synthetic/pdf_multipage/files/mp_resume_2page.pdf")
    res2 = extract_document_from_bytes(p2.read_bytes(), filename=p2.name, gliner_manager=mgr)
    assert res2.document_type == "resume"
    assert res2.input_format == "pdf_text"
    assert res2.page_count == 2
    assert res2.pages_processed == 2
    assert res2.gliner_status == "loaded"
    assert res2.fields["person.name"].value == "Ananya Testdemo"
    assert res2.fields["person.phone"].value == "+91 9822113344"
    assert res2.fields["employment.company"].value == "Sahyadri Cloud Systems Pvt Ltd"
    assert res2.fields["education.institution"].value == "Pune Synthetic Institute of Technology"
    assert res2.fields["person.name"].source_page == 1
    assert res2.fields["education.institution"].source_page == 2

    p3 = Path("data/synthetic/pdf_multipage/files/mp_resume_3page.pdf")
    res3 = extract_document_from_bytes(p3.read_bytes(), filename=p3.name, gliner_manager=mgr)
    assert res3.document_type == "resume"
    assert res3.page_count == 3
    assert res3.pages_processed == 3
    assert res3.fields["person.name"].value == "Vikram Sampledev"
    assert res3.fields["person.name"].source_page == 1
    assert res3.fields["employment.company"].value == "Narmada Analytics Pvt Ltd"
    assert res3.fields["employment.company"].source_page == 2
    assert res3.fields["education.institution"].value == "Bengaluru Demo Engineering College"
    assert res3.fields["education.institution"].source_page == 3


def test_multipage_resume_distributed_source_page_provenance_and_missing_none() -> None:
    p = Path("data/synthetic/pdf_multipage/files/mp_resume_distributed.pdf")
    res = extract_document_from_bytes(p.read_bytes(), filename=p.name)
    assert res.document_type == "resume"
    assert res.page_count == 3
    assert res.pages_processed == 3
    assert res.fields["person.name"].value == "Meera Distributed"
    assert res.fields["person.name"].source_page == 1
    assert res.fields["person.phone"].source_page == 1
    assert res.fields["person.email"].source_page == 1
    assert res.fields["person.address"].source_page == 1
    assert res.fields["employment.experience"].value == "7 years"
    assert res.fields["employment.experience"].source_page == 2
    assert res.fields["education.institution"].value == "Hyderabad Synthetic University"
    assert res.fields["education.institution"].source_page == 3
    # Missing field must not fabricate a page number.
    assert res.fields["person.date_of_birth"].value is None
    assert res.fields["person.date_of_birth"].source_page is None

    # Regression check: single-page PNG image populates source_page=1 cleanly.
    img_path = Path("data/synthetic/images/synth_001.png")
    img_res = extract_document_from_bytes(img_path.read_bytes(), filename=img_path.name)
    assert img_res.input_format == "image"
    assert img_res.page_count == 1
    assert img_res.pages_processed == 1
    assert img_res.fields["identity.aadhaar_number"].source_page == 1


def test_multipage_resume_duplicate_and_conflicting_fields_plus_precedence() -> None:
    p = Path("data/synthetic/pdf_multipage/files/mp_resume_conflict.pdf")
    res = extract_document_from_bytes(p.read_bytes(), filename=p.name)
    assert res.document_type == "resume"
    assert res.page_count == 2
    assert res.pages_processed == 2
    assert res.needs_manual_review is True

    # Identical phone repeated across p1 and p2 does not create a conflict.
    assert res.fields["person.phone"].value == "+91 9855667788"
    assert res.fields["person.phone"].source_page == 1
    assert res.fields["person.phone"].conflicting_candidates == []

    # Conflicting email & company across p1 vs p2 retain p1 and preserve p2 conflict + review flag.
    email_f = res.fields["person.email"]
    assert email_f.value == "karthik.conflict@example.org"
    assert email_f.source_page == 1
    assert email_f.manual_review_required is True
    assert any(c["value"] == "karthik.alt@example.org" and c["source_page"] == 2 for c in email_f.conflicting_candidates)

    comp_f = res.fields["employment.company"]
    assert comp_f.value == "Kaveri Tech Solutions Pvt Ltd"
    assert comp_f.source_page == 1
    assert comp_f.disagreement is True
    assert comp_f.manual_review_required is True
    assert any(c["value"] == "Tungabhadra AI Labs Pvt Ltd" and c["source_page"] == 2 for c in comp_f.conflicting_candidates)
    assert "employment.company:multipage_conflict(p1_vs_p2)" in res.review_reasons

    # Cross-page deterministic-vs-semantic precedence:
    # 1) Page 1 semantic ("Old Co") vs Page 2 deterministic ("New Co Pvt Ltd") -> deterministic wins with source_page=2.
    def _empty_resume_dict() -> dict[str, DocumentFieldView]:
        return {
            fld: DocumentFieldView(
                field_name=fld,
                label=fld,
                value=None,
                field_status="missing",
                validation_status="not_found",
                manual_review_required=False,
                confidence=None,
                confidence_scale="none",
                confidence_note="",
            )
            for fld in RESUME_FIELDS
        }

    sem_p1 = DocumentFieldView(
        field_name="employment.company",
        label="Company / Employer",
        value="Old Co",
        field_status="uncertain",
        validation_status="validated",
        manual_review_required=False,
        confidence=0.72,
        confidence_scale="model_score",
        confidence_note="semantic",
        deterministic_candidate=None,
        semantic_candidate="Old Co",
        selected_source="semantic",
        disagreement=False,
        source_page=1,
    )
    det_p2 = DocumentFieldView(
        field_name="employment.company",
        label="Company / Employer",
        value="New Co Pvt Ltd",
        field_status="extracted",
        validation_status="validated",
        manual_review_required=False,
        confidence=0.85,
        confidence_scale="deterministic",
        confidence_note="deterministic",
        deterministic_candidate="New Co Pvt Ltd",
        semantic_candidate=None,
        selected_source="deterministic",
        disagreement=False,
        source_page=2,
    )
    agg_dict = _empty_resume_dict()
    agg_dict["employment.company"] = sem_p1
    p2_dict = _empty_resume_dict()
    p2_dict["employment.company"] = det_p2
    reasons: list[str] = []
    warnings: list[str] = []
    _merge_resume_page_fields(agg_dict, p2_dict, page_num=2, review_reasons=reasons, warnings=warnings)
    merged_det_wins = agg_dict["employment.company"]
    assert merged_det_wins.value == "New Co Pvt Ltd"
    assert merged_det_wins.selected_source == "deterministic"
    assert merged_det_wins.source_page == 2
    assert merged_det_wins.disagreement is True
    assert merged_det_wins.manual_review_required is True
    assert merged_det_wins.conflicting_candidates[0]["value"] == "Old Co"

    # 2) Page 1 deterministic cannot be overwritten by Page 3 semantic.
    p3_sem_dict = _empty_resume_dict()
    p3_sem_dict["employment.company"] = sem_p1
    _merge_resume_page_fields(agg_dict, p3_sem_dict, page_num=3, review_reasons=reasons, warnings=warnings)
    merged_det_stays = agg_dict["employment.company"]
    assert merged_det_stays.value == "New Co Pvt Ltd"
    assert merged_det_stays.selected_source == "deterministic"
    assert merged_det_stays.source_page == 2
    assert merged_det_stays.disagreement is True
    assert merged_det_stays.conflicting_candidates[0]["value"] == "Old Co"


def test_multipage_aadhaar_and_pan_preserve_page1_only_behavior() -> None:
    aadhaar_p = Path("data/synthetic/pdf_multipage/files/mp_aadhaar_2page.pdf")
    res_a = extract_document_from_bytes(aadhaar_p.read_bytes(), filename=aadhaar_p.name)
    assert res_a.document_type == "aadhaar"
    assert res_a.input_format == "pdf_text"
    assert res_a.page_count == 2
    assert res_a.pages_processed == 1
    assert res_a.status == "partial"
    assert res_a.needs_manual_review is True
    assert res_a.gliner_status == "not_required"
    assert "multipage_pdf_page1_only" in res_a.review_reasons
    assert res_a.fields["person.name"].value == "Aarav MultipageDemo"
    assert res_a.fields["identity.aadhaar_number"].value == "999000000011"
    assert res_a.fields["identity.aadhaar_number"].source_page == 1

    pan_p = Path("data/synthetic/pdf_multipage/files/mp_pan_2page.pdf")
    res_p = extract_document_from_bytes(pan_p.read_bytes(), filename=pan_p.name)
    assert res_p.document_type == "pan"
    assert res_p.input_format == "pdf_text"
    assert res_p.page_count == 2
    assert res_p.pages_processed == 1
    assert res_p.status == "partial"
    assert res_p.needs_manual_review is True
    assert res_p.gliner_status == "not_required"
    assert "multipage_pdf_page1_only" in res_p.review_reasons
    assert res_p.fields["identity.pan_number"].value == "FGHIJ5678K"
    assert res_p.fields["person.name"].value == "PRIYA MULTIPANDEMO"
    assert res_p.fields["person.fathers_name"].value == "RAJESH MULTIPANDEMO"
    assert res_p.fields["person.date_of_birth"].value == "09/11/1990"
    assert res_p.fields["identity.pan_number"].source_page == 1


def test_multipage_resume_empty_page_partial_failure_and_irrelevant_page() -> None:
    # 1. Empty page 2 skipped while pages 1 and 3 succeed.
    p_empty = Path("data/synthetic/pdf_multipage/files/mp_resume_with_empty_page.pdf")
    res_empty = extract_document_from_bytes(p_empty.read_bytes(), filename=p_empty.name)
    assert res_empty.document_type == "resume"
    assert res_empty.page_count == 3
    assert res_empty.pages_processed == 2
    assert res_empty.status == "partial"
    assert res_empty.needs_manual_review is True
    assert "empty_pdf_page" in res_empty.review_reasons
    assert res_empty.fields["person.name"].value == "Ritu BlankpageDemo"
    assert res_empty.fields["person.name"].source_page == 1
    assert res_empty.fields["employment.company"].value == "Sabarmati Insights Pvt Ltd"
    assert res_empty.fields["employment.company"].source_page == 3
    assert res_empty.fields["education.institution"].value == "Ahmedabad Synthetic Institute"
    assert res_empty.fields["education.institution"].source_page == 3

    # 2. Deterministic Page 2 render failure (MediaBox [0 0 0 0]) while pages 1 and 3 succeed.
    p_fail = Path("data/synthetic/pdf_multipage/files/mp_resume_with_page2_render_failure.pdf")
    res_fail = extract_document_from_bytes(p_fail.read_bytes(), filename=p_fail.name)
    assert res_fail.document_type == "resume"
    assert res_fail.page_count == 3
    assert res_fail.pages_processed == 2
    assert res_fail.status == "partial"
    assert res_fail.needs_manual_review is True
    assert "partial_pdf_page_failure" in res_fail.review_reasons
    assert res_fail.fields["person.name"].value == "Suresh PartialDemo"
    assert res_fail.fields["person.name"].source_page == 1
    assert res_fail.fields["employment.company"].value == "Vindhya Systems Pvt Ltd"
    assert res_fail.fields["employment.company"].source_page == 1
    assert res_fail.fields["education.institution"].value == "Bhopal Demo Technical Institute"
    assert res_fail.fields["education.institution"].source_page == 3

    # 3. Runtime page extraction exception on page 2 isolated without discarding pages 1 & 3.
    p_dist = Path("data/synthetic/pdf_multipage/files/mp_resume_distributed.pdf")
    from src import document_ai as doc_ai_mod

    orig_extract_single = doc_ai_mod._extract_single_pdf_page

    def _boom_on_page2(page_res, **kwargs):
        if page_res.page_number == 2:
            raise RuntimeError("synthetic_page2_ocr_crash")
        return orig_extract_single(page_res, **kwargs)

    with patch("src.document_ai._extract_single_pdf_page", side_effect=_boom_on_page2):
        res_runtime_fail = extract_document_from_bytes(p_dist.read_bytes(), filename=p_dist.name)
    assert res_runtime_fail.document_type == "resume"
    assert res_runtime_fail.page_count == 3
    assert res_runtime_fail.pages_processed == 2
    assert res_runtime_fail.status == "partial"
    assert res_runtime_fail.needs_manual_review is True
    assert "partial_pdf_page_failure" in res_runtime_fail.review_reasons
    assert res_runtime_fail.fields["person.name"].value == "Meera Distributed"
    assert res_runtime_fail.fields["education.institution"].value == "Hyderabad Synthetic University"
    assert res_runtime_fail.fields["employment.experience"].value is None

    # 4. Irrelevant appendix page skipped safely without fabricating values.
    p_irr = Path("data/synthetic/pdf_multipage/files/mp_resume_with_irrelevant_page.pdf")
    res_irr = extract_document_from_bytes(p_irr.read_bytes(), filename=p_irr.name)
    assert res_irr.document_type == "resume"
    assert res_irr.page_count == 2
    assert res_irr.pages_processed == 2
    assert res_irr.fields["person.name"].value == "Deepa AppendixDemo"
    assert any("Skipped non-resume/unrecognized page(s)" in w for w in res_irr.warnings)


def test_multipage_gliner_lazy_loaded_once_and_mixed_text_image_pdf() -> None:
    load_count = 0

    class CountingGliner(GlinerSemanticExtractor):
        def load(self) -> float:
            nonlocal load_count
            if self._model is None:
                load_count += 1
            return super().load()

    manager = LazyGlinerManager(
        factory=lambda: CountingGliner(GlinerConfig(device="cpu", local_files_only=True))
    )
    p3 = Path("data/synthetic/pdf_multipage/files/mp_resume_3page.pdf")
    res3 = extract_document_from_bytes(p3.read_bytes(), filename=p3.name, gliner_manager=manager)
    assert res3.page_count == 3
    assert res3.pages_processed == 3
    assert load_count == 1

    # Mixed PDF: page 1 from text-layer resume PDF + page 2 from raster resume PNG -> input_format="pdf_mixed"
    p_text_1 = pypdf.PdfReader("data/synthetic/pdf/files/pdf_text_resume.pdf")
    p_img_2 = pypdf.PdfReader(BytesIO(_image_file_to_pdf_bytes(Path("data/synthetic/multidoc/images/resume_001.png"))))
    writer = pypdf.PdfWriter()
    writer.add_page(p_text_1.pages[0])
    writer.add_page(p_img_2.pages[0])
    buf = BytesIO()
    writer.write(buf)

    res_mixed = extract_document_from_bytes(
        buf.getvalue(),
        filename="mixed_resume_test.pdf",
        gliner_manager=manager,
    )
    assert res_mixed.document_type == "resume"
    assert res_mixed.input_format == "pdf_mixed"
    assert res_mixed.page_count == 2
    assert res_mixed.pages_processed == 2
    assert load_count == 1  # Still loaded only once across both PDFs!


def test_multipage_api_backward_compatibility_and_page_limit_cap() -> None:
    app = create_app(config=_test_config())
    client = TestClient(app)

    p = Path("data/synthetic/pdf_multipage/files/mp_resume_distributed.pdf")
    with p.open("rb") as f:
        res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": (p.name, f, "application/pdf")},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["document_type"] == "resume"
    assert body["input_format"] == "pdf_text"
    assert body["page_count"] == 3
    assert body["pages_processed"] == 3
    assert body["fields"]["person.name"]["source_page"] == 1
    assert body["fields"]["employment.experience"]["source_page"] == 2
    assert body["fields"]["education.institution"]["source_page"] == 3
    assert isinstance(body["fields"]["person.name"]["conflicting_candidates"], list)

    # Single-page PDF regression via API
    single_p = Path("data/synthetic/pdf/files/pdf_text_aadhaar.pdf")
    with single_p.open("rb") as f:
        s_res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": (single_p.name, f, "application/pdf")},
        )
    assert s_res.status_code == 200
    s_body = s_res.json()
    assert s_body["input_format"] == "pdf_text"
    assert s_body["page_count"] == 1
    assert s_body["pages_processed"] == 1
    assert s_body["fields"]["identity.aadhaar_number"]["source_page"] == 1

    # Existing /extract contract untouched
    img_p = Path("data/synthetic/images/synth_001.png")
    with img_p.open("rb") as f:
        img_res = client.post("/extract", files={"file": (img_p.name, f, "image/png")})
    assert img_res.status_code == 200
    assert img_res.json()["fields"]["aadhaar"]["value"] == "999000000011"

    # Page limit cap safety check on a 3-page PDF when limit=2
    capped_cfg = _test_config()
    with patch("src.document_ai.MAX_MULTIPAGE_PDF_PAGES", 2):
        capped_res = extract_document_from_bytes(p.read_bytes(), filename=p.name, config=capped_cfg)
    assert capped_res.page_count == 3
    assert capped_res.pages_processed == 2
    assert capped_res.status == "partial"
    assert capped_res.needs_manual_review is True
    assert "pdf_page_limit_exceeded" in capped_res.review_reasons
    assert capped_res.fields["education.institution"].value is None


def _build_text_pdf_from_pages(pages: list[list[str]]) -> bytes:
    """Create a deterministic PDF 1.4 text-layer byte stream for multi-page boundary tests."""
    objects: list[bytes] = []
    page_ids = [4 + i * 2 for i in range(len(pages))]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, lines in enumerate(pages):
        content_obj_num = 5 + idx * 2
        cmds = ["BT", "/F1 12 Tf"]
        y = 750
        for ln in lines:
            esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            cmds.append(f"1 0 0 1 54 {y} Tm ({esc}) Tj")
            y -= 20
        cmds.append("ET")
        stream_bytes = ("\n".join(cmds) + "\n").encode("latin-1", errors="replace")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_num} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream"
        )

    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return buf.getvalue()


def test_multipage_pdf_exceeding_real_20_page_limit() -> None:
    assert MAX_MULTIPAGE_PDF_PAGES == 20
    pages: list[list[str]] = [
        [
            "SYNTHETIC 25-PAGE RESUME - NOT A REAL PERSON",
            "Priya TwentyFiveDemo",
            "Phone: +91 9811002233",
            "Email: priya.limit@example.org",
        ],
        [
            "WORK EXPERIENCE",
            "Software Engineer at River Tech Pvt Ltd (4 years)",
        ],
    ]
    for pnum in range(3, 21):
        pages.append([f"PROJECT SUMMARY PAGE {pnum}", f"Resume project milestone notes for page {pnum}."])
    pages.append(["EDUCATION", "M.Tech in Robotics", "Beyondlimit Synthetic Institute Page21"])
    for pnum in range(22, 26):
        pages.append([f"APPENDIX PAGE {pnum}", "Additional project notes beyond page limit."])

    pdf_25 = _build_text_pdf_from_pages(pages)
    res = extract_document_from_bytes(pdf_25, filename="resume_25pages.pdf")
    assert res.document_type == "resume"
    assert res.page_count == 25
    assert res.pages_processed == 20
    assert res.status == "partial"
    assert res.needs_manual_review is True
    assert "pdf_page_limit_exceeded" in res.review_reasons
    assert any("capped processing at 20 pages" in w for w in res.warnings)
    assert res.fields["person.name"].value == "Priya TwentyFiveDemo"
    assert res.fields["employment.company"].value == "River Tech Pvt Ltd"
    assert res.fields["education.institution"].value is None

    # Also verify >20-page unknown PDF records page_limit_exceeded and caps at 20.
    unknown_pages = [[f"GENERAL POLICY MEMO PAGE {i}", "Standard facility rules apply."] for i in range(1, 23)]
    res_unk = extract_document_from_bytes(_build_text_pdf_from_pages(unknown_pages), filename="unknown_22pages.pdf")
    assert res_unk.document_type == "unknown"
    assert res_unk.page_count == 22
    assert res_unk.pages_processed == 20
    assert res_unk.status == "abstained"
    assert res_unk.needs_manual_review is True
    assert "pdf_page_limit_exceeded" in res_unk.review_reasons
    assert any("capped processing at 20 pages" in w for w in res_unk.warnings)


def test_response_schema_backward_compatibility_and_conflicting_candidates_type() -> None:
    # Minimal legacy payload without Prompt 14/21 optional keys must construct with safe defaults.
    minimal = DocumentFieldResponse(
        field_name="person.name",
        label="Full Name",
        value="Asha Demo",
        field_status="extracted",
        validation_status="validated",
        manual_review_required=False,
        confidence_scale="deterministic",
        confidence_note="legacy",
    )
    assert minimal.source_page is None
    assert minimal.conflicting_candidates == []
    assert minimal.deterministic_candidate is None
    assert minimal.semantic_candidate is None
    assert minimal.selected_source == "none"
    assert minimal.disagreement is False

    # Conflicting multi-page Resume response preserves consistent list[dict] type across all fields.
    p = Path("data/synthetic/pdf_multipage/files/mp_resume_conflict.pdf")
    res = extract_document_from_bytes(p.read_bytes(), filename=p.name)
    payload = res.to_dict()
    for fld_data in payload["fields"].values():
        assert isinstance(fld_data["conflicting_candidates"], list)
        for item in fld_data["conflicting_candidates"]:
            assert isinstance(item, dict)
            assert "value" in item and "source_page" in item
