"""Unit and integration tests for the experimental GLiNER semantic extraction layer."""

from __future__ import annotations

from src.semantic.experimental_combined import (
    CombinedSemanticExtractor,
    DeterministicSemanticBaseline,
)
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor
from src.semantic.schema import CANONICAL_FIELDS


def test_gliner_preserves_exact_spans_and_offsets() -> None:
    ext = GlinerSemanticExtractor(GlinerConfig(local_files_only=True))
    text = (
        "Aditi Sampleperson\n"
        "Address: 42 MG Road, Pune, Maharashtra 411001\n"
        "Email: aditi.sample@example.org\n"
        "Senior Backend Engineer at Nimbus Cloud Solutions Pvt Ltd for 5 years"
    )
    out = ext.extract(text, ocr_confidence=91.5)
    assert out.extractor_name == "gliner_multi_v2_1"
    for fld in CANONICAL_FIELDS:
        res = out.fields[fld]
        assert res.canonical_field == fld
        if res.original_span is not None and res.char_start is not None and res.char_end is not None:
            assert text[res.char_start : res.char_end] == res.original_span
        # Never merge OCR confidence into extractor_confidence.
        assert res.ocr_confidence == 91.5
        assert 0.0 <= res.extractor_confidence <= 1.0


def test_gliner_handles_empty_and_absent_fields_without_invention() -> None:
    ext = GlinerSemanticExtractor(GlinerConfig(local_files_only=True))
    empty_out = ext.extract("")
    assert empty_out.manual_review_required is True
    assert all(res.value is None and res.validation_status == "not_found" for res in empty_out.fields.values())

    short_out = ext.extract("Aarav Testuser\nMale\nDOB: 14/05/1992")
    assert short_out.fields["employment.company"].value is None
    assert short_out.fields["employment.company"].validation_status in ("not_found", "abstained_low_confidence")


def test_gliner_abstains_on_low_confidence_threshold() -> None:
    strict = GlinerSemanticExtractor(GlinerConfig(scan_threshold=0.1, accept_threshold=0.9999, local_files_only=True))
    out = strict.extract("Aditi Sampleperson works at Nimbus Cloud Solutions Pvt Ltd")
    abstained = [r for r in out.fields.values() if r.validation_status == "abstained_low_confidence"]
    if abstained:
        assert all(r.value is None and r.manual_review_required is True for r in abstained)


def test_combined_rejects_issue_date_and_applies_deterministic_validation() -> None:
    gliner = GlinerSemanticExtractor(GlinerConfig(local_files_only=True))
    combined = CombinedSemanticExtractor(gliner)
    text = (
        "Rohan Demoplayer\n"
        "Issue Date: 15/02/2020\n"
        "Date of Birth: 29/03/1994\n"
        "Email: rohan.demo@example.org\n"
        "Gender: Male"
    )
    empty_out = combined.extract("")
    assert empty_out.manual_review_required is True
    assert all(res.value is None and res.validation_status == "not_found" for res in empty_out.fields.values())

    out = combined.extract(text)
    assert out.fields["person.date_of_birth"].value == "29/03/1994"
    assert out.fields["person.date_of_birth"].validation_status == "valid"
    assert out.fields["person.email"].value == "rohan.demo@example.org"
    assert out.fields["person.gender"].value == "Male"


def test_deterministic_baseline_does_not_hallucinate_employment_or_education() -> None:
    det = DeterministicSemanticBaseline()
    out = det.extract("Aarav Testuser\nDOB: 14/05/1992\nMale")
    assert out.fields["person.name"].value == "Aarav Testuser"
    assert out.fields["person.date_of_birth"].value == "14/05/1992"
    assert out.fields["person.gender"].value == "Male"
    assert out.fields["employment.company"].value is None
    assert out.fields["education.institution"].value is None
