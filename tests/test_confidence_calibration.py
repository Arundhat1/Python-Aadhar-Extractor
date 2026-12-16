"""Focused regression tests for per-engine confidence scale separation and propagation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from scripts.generate_passport_fixtures import build_td3_mrz
from src.config import DEFAULT_CONFIG
from src.document_ai import (
    LazyGlinerManager,
    LazyRapidOcrManager,
    extract_document_from_bytes,
)
from src.ocr.tesseract_engine import OcrDocument
from src.semantic.experimental_combined import text_to_ocr_lines
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor
from src.semantic.schema import (
    CANONICAL_FIELDS,
    SemanticExtractionOutput,
    SemanticFieldResult,
    SemanticSpan,
)


class _StubResumeGliner(GlinerSemanticExtractor):
    def __init__(self, spans: dict[str, tuple[str, float]]) -> None:
        super().__init__(GlinerConfig(local_files_only=True))
        self._spans = spans
        self._model = object()
        self.load_time_sec = 0.0

    def load(self) -> float:
        return 0.0

    def extract(
        self,
        text: str,
        ocr_confidence: float | None = None,
        active_fields: tuple[str, ...] = CANONICAL_FIELDS,
    ) -> SemanticExtractionOutput:
        fields: dict[str, SemanticFieldResult] = {}
        for fld in active_fields:
            spec = self._spans.get(fld)
            if spec is None:
                fields[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=None,
                    char_start=None,
                    char_end=None,
                    extractor_confidence=0.0,
                    validation_status="not_found",
                    manual_review_required=False,
                    ocr_confidence=ocr_confidence,
                    reason="no_span_detected",
                )
                continue
            val, score = spec
            idx = text.find(val)
            cs = idx if idx >= 0 else 0
            ce = (idx + len(val)) if idx >= 0 else min(len(text), len(val))
            cand = SemanticSpan(fld, val, cs, ce, score, fld)
            fields[fld] = SemanticFieldResult(
                canonical_field=fld,
                value=val,
                original_span=val,
                char_start=cs,
                char_end=ce,
                extractor_confidence=score,
                validation_status="valid",
                manual_review_required=False,
                ocr_confidence=ocr_confidence,
                reason="validated",
                candidates=(cand,),
            )
        return SemanticExtractionOutput(
            extractor_name=self.name,
            fields=fields,
            manual_review_required=False,
            review_reasons=[],
        )


def test_passport_rapidocr_fallback_uses_separate_confidence_scale_without_tesseract_cutoff() -> None:
    l1, l2_good = build_td3_mrz("RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114")
    _, l2_bad = build_td3_mrz(
        "RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114", corrupt_passport_cd=True
    )

    tess_lines = text_to_ocr_lines(
        f"REPUBLIC OF INDIA\nPlace of Issue: CHENNAI\n{l1}\n{l2_bad}",
        default_conf=88.0,
    )
    tess_doc = OcrDocument(lines=tess_lines, tokens=[], blocks=[], image_width=1000, image_height=800)

    # RapidOCR scores are 55% (< Tesseract's 70% cutoff) while MRZ check digits pass,
    # and Place of Issue is omitted by RapidOCR so Tesseract's VIZ field is preserved.
    class _LowScoreValidRapidOcr:
        def load(self) -> float:
            return 0.01

        def run_full_ocr(self, image, psm: int = 3):
            return (
                text_to_ocr_lines(
                    f"REPUBLIC OF INDIA\nPassport No.: K1234567\n{l1}\n{l2_good}",
                    default_conf=55.0,
                ),
                [],
            )

    rapid_mgr = LazyRapidOcrManager(factory=lambda: _LowScoreValidRapidOcr())  # type: ignore[arg-type]
    pdf_path = Path("data/synthetic/passport/files/passport_valid_mrz_image.pdf")

    with patch("src.document_ai.run_structured_ocr", return_value=tess_doc):
        res = extract_document_from_bytes(
            pdf_path.read_bytes(),
            filename=pdf_path.name,
            config=DEFAULT_CONFIG,
            rapidocr_manager=rapid_mgr,
        )

    assert res.extraction_method == "tesseract_plus_rapidocr_mrz_fallback"
    pp = res.fields["identity.passport_number"]
    assert pp.value == "K1234567"
    assert pp.validation_status == "mrz_verified"
    assert pp.confidence_scale == "rapidocr_pct"
    assert pp.manual_review_required is False
    assert "uncalibrated" in pp.confidence_note

    # Preserved Tesseract-only optional VIZ label keeps Tesseract's ocr_pct scale
    poi = res.fields["identity.place_of_issue"]
    assert poi.value == "CHENNAI"
    assert poi.confidence_scale == "ocr_pct"


def test_resume_deterministic_disagreement_keeps_ocr_or_pdf_scale_not_rejected_model_score() -> None:
    stub = _StubResumeGliner(
        {
            "person.name": ("Aditi Sampleperson", 0.90),
            "education.institution": ("Conflicting University", 0.88),
        }
    )
    mgr = LazyGlinerManager(factory=lambda: stub)

    img_bytes = Path("data/synthetic/multidoc/images/resume_001.png").read_bytes()
    img_res = extract_document_from_bytes(
        img_bytes, filename="resume_001.png", config=DEFAULT_CONFIG, gliner_manager=mgr
    )
    inst_img = img_res.fields["education.institution"]
    assert inst_img.selected_source == "deterministic"
    assert inst_img.disagreement is True
    assert inst_img.confidence_scale == "ocr_pct"
    assert inst_img.confidence is not None and inst_img.confidence > 1.0
    assert inst_img.manual_review_required is True
    assert "GLiNER score 0.88" in inst_img.confidence_note

    name_img = img_res.fields["person.name"]
    assert name_img.selected_source == "agreed"
    assert name_img.confidence_scale == "model_score"
    assert name_img.confidence == 0.9

    pdf_bytes = Path("data/synthetic/pdf/files/pdf_text_resume.pdf").read_bytes()
    pdf_res = extract_document_from_bytes(
        pdf_bytes, filename="pdf_text_resume.pdf", config=DEFAULT_CONFIG, gliner_manager=mgr
    )
    # Any deterministic winner in embedded PDF retains pdf_text scale & None confidence
    for fld_view in pdf_res.fields.values():
        if fld_view.selected_source == "deterministic" and fld_view.value is not None:
            assert fld_view.confidence is None
            assert fld_view.confidence_scale == "pdf_text"


def test_high_ocr_confidence_cannot_override_invalid_aadhaar_or_mrz_checksum() -> None:
    # Corrupt Verhoeff checksum with 95% OCR token confidence
    aadhaar_bytes = Path("data/synthetic/images/synth_020.png").read_bytes()
    res_aad = extract_document_from_bytes(aadhaar_bytes, filename="synth_020.png")
    aad_f = res_aad.fields["identity.aadhaar_number"]
    assert aad_f.value is None
    assert aad_f.field_status in ("invalid", "missing", "uncertain")
    assert res_aad.needs_manual_review is True

    # Corrupt MRZ check digit on text-layer passport PDF
    pp_bad = Path("data/synthetic/passport/files/passport_invalid_mrz_check_text.pdf").read_bytes()
    res_pp = extract_document_from_bytes(pp_bad, filename="passport_invalid_mrz_check_text.pdf")
    assert res_pp.fields["identity.passport_number"].field_status == "invalid"
    assert res_pp.fields["identity.passport_number"].confidence_scale == "pdf_text"
    assert res_pp.needs_manual_review is True
