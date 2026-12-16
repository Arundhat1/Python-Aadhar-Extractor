"""Regression tests for deterministic-vs-GLiNER precedence, disagreement visibility, and frozen held-out checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import AppConfig
from src.document_ai import LazyGlinerManager
from src.semantic.experimental_combined import CombinedSemanticExtractor
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor
from src.semantic.schema import (
    CANONICAL_FIELDS,
    SemanticExtractionOutput,
    SemanticFieldResult,
    SemanticSpan,
)


class _StubGlinerExtractor(GlinerSemanticExtractor):
    """Stub GLiNER returning controlled spans for precedence testing without modifying text."""

    def __init__(self, spans_by_field: dict[str, tuple[str, float]]) -> None:
        super().__init__(GlinerConfig(local_files_only=True))
        self._spans_by_field = spans_by_field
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
            spec = self._spans_by_field.get(fld)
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

            span_val, score = spec
            idx = text.find(span_val)
            cs = idx if idx >= 0 else 0
            ce = (idx + len(span_val)) if idx >= 0 else min(len(text), len(span_val))
            cand = SemanticSpan(
                canonical_field=fld,
                original_span=span_val,
                char_start=cs,
                char_end=ce,
                confidence=score,
                raw_label=fld,
            )
            fields[fld] = SemanticFieldResult(
                canonical_field=fld,
                value=span_val,
                original_span=span_val,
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


def test_case1_deterministic_correct_gliner_wrong_preserves_deterministic_and_flags_review() -> None:
    text = (
        "Arjun Tabletest\n"
        "Address: 77 Riverfront Road, Ahmedabad 380009\n"
        "Date of Birth: 14/05/1992\n"
        "EDUCATION\n"
        "Gujarat Demo Engineering College\n"
        "Ahmedabad Model School\n"
    )
    stub = _StubGlinerExtractor(
        {
            "person.address": ("77 Riverfront Road", 0.91),
            "person.date_of_birth": ("19/08/1990", 0.88),
            "education.institution": ("Ahmedabad Model School", 0.93),
        }
    )
    out = CombinedSemanticExtractor(stub).extract(text, ocr_confidence=92.0)

    # Explicit anchor, strict DOB, and heuristic section institution must ALL keep deterministic values.
    addr = out.fields["person.address"]
    assert addr.value == "77 Riverfront Road, Ahmedabad 380009"
    assert addr.deterministic_candidate == "77 Riverfront Road, Ahmedabad 380009"
    assert addr.semantic_candidate == "77 Riverfront Road"
    assert addr.selected_source == "deterministic"
    assert addr.disagreement is True
    assert addr.manual_review_required is True
    assert addr.reason == "deterministic_semantic_disagreement"

    dob = out.fields["person.date_of_birth"]
    assert dob.value == "14/05/1992"
    assert dob.semantic_candidate == "19/08/1990"
    assert dob.selected_source == "deterministic"
    assert dob.disagreement is True
    assert dob.manual_review_required is True

    inst = out.fields["education.institution"]
    assert inst.value == "Gujarat Demo Engineering College"
    assert inst.semantic_candidate == "Ahmedabad Model School"
    assert inst.selected_source == "deterministic"
    assert inst.disagreement is True
    assert inst.manual_review_required is True

    assert out.manual_review_required is True
    assert "person.address:deterministic_semantic_disagreement" in out.review_reasons
    assert "person.date_of_birth:deterministic_semantic_disagreement" in out.review_reasons
    assert "education.institution:deterministic_semantic_disagreement" in out.review_reasons


def test_case2_deterministic_wrong_gliner_correct_still_does_not_auto_override() -> None:
    # Simulate a deterministic mistake ("Invoice Audit Pipeline" matched under EXPERIENCE)
    # while GLiNER emits the right title ("Lead ML Engineer").
    text = (
        "Kavya Heldout\n"
        "EXPERIENCE\n"
        "Lead ML Engineer\n"
        "Invoice Audit Pipeline at Mewar Retail Systems\n"
    )
    stub = _StubGlinerExtractor(
        {
            "employment.designation": ("Lead ML Engineer", 0.94),
        }
    )
    out = CombinedSemanticExtractor(stub).extract(text, ocr_confidence=94.0)
    desig = out.fields["employment.designation"]

    assert desig.value == "Invoice Audit Pipeline"
    assert desig.deterministic_candidate == "Invoice Audit Pipeline"
    assert desig.semantic_candidate == "Lead ML Engineer"
    assert desig.selected_source == "deterministic"
    assert desig.disagreement is True
    assert desig.manual_review_required is True
    assert desig.reason == "deterministic_semantic_disagreement"
    assert out.manual_review_required is True
    assert "employment.designation:deterministic_semantic_disagreement" in out.review_reasons


def test_case3_agreement_returns_value_with_no_disagreement_or_extra_review() -> None:
    text = (
        "Priya Demofixture\n"
        "Phone: +91 9876543210\n"
        "Email: priya@example.org\n"
        "DOB: 04-11-1986\n"
        "Gender: Female\n"
    )
    stub = _StubGlinerExtractor(
        {
            "person.name": ("Priya Demofixture", 0.91),
            "person.phone": ("+919876543210", 0.85),
            "person.email": ("priya@example.org", 0.89),
            "person.date_of_birth": ("04/11/1986", 0.92),
            "person.gender": ("female", 0.90),
        }
    )
    out = CombinedSemanticExtractor(stub).extract(text, ocr_confidence=95.0)
    assert out.manual_review_required is False
    assert out.review_reasons == []

    for fld in ("person.name", "person.phone", "person.email", "person.date_of_birth", "person.gender"):
        res = out.fields[fld]
        assert res.selected_source == "agreed"
        assert res.disagreement is False
        assert res.manual_review_required is False
        assert res.deterministic_candidate is not None
        assert res.semantic_candidate is not None


def test_disagreement_and_provenance_survive_api_serialization() -> None:
    stub = _StubGlinerExtractor(
        {
            "person.name": ("Aditi Sampleperson", 0.90),
            "person.email": ("aditisample@example.org", 0.90),
            # Intentionally conflict with OCR-anchored Institution on resume_001.png
            "education.institution": ("Conflicting University", 0.88),
        }
    )
    manager = LazyGlinerManager(factory=lambda: stub)
    app = create_app(
        config=AppConfig(local_api_token="api-prov-token"),
        gliner_manager=manager,
    )
    client = TestClient(app)

    img_bytes = Path("data/synthetic/multidoc/images/resume_001.png").read_bytes()
    res = client.post(
        "/extract-document",
        headers={"X-Local-Token": "api-prov-token"},
        files={"file": ("resume_001.png", img_bytes, "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["document_type"] == "resume"
    assert body["needs_manual_review"] is True
    assert "education.institution:deterministic_semantic_disagreement" in body["review_reasons"]

    inst = body["fields"]["education.institution"]
    assert inst["value"] == "Pune Institute of Demo Technology"
    assert inst["deterministic_candidate"] == "Pune Institute of Demo Technology"
    assert inst["semantic_candidate"] == "Conflicting University"
    assert inst["selected_source"] == "deterministic"
    assert inst["disagreement"] is True
    assert inst["manual_review_required"] is True
    assert inst["field_status"] == "uncertain"

    name = body["fields"]["person.name"]
    assert name["value"] == "Aditi Sampleperson"
    assert name["selected_source"] == "agreed"
    assert name["disagreement"] is False
    assert name["manual_review_required"] is False
    assert name["field_status"] == "extracted"


def test_frozen_heldout_checksums_intact() -> None:
    checksum_file = Path("data/synthetic/heldout/CHECKSUMS.sha256")
    assert checksum_file.exists()
    lines = [ln.strip() for ln in checksum_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 5
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        actual_hash = hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Held-out fixture modified: {rel_path}"
