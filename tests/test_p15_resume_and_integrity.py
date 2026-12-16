"""Prompt 15 regression tests for Resume sections, date-prefixed rows, table reading order, education, and held-out integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.ocr.layout import reconstruct_resume_layout
from src.ocr.tesseract_engine import OcrLine
from src.semantic.experimental_combined import CombinedSemanticExtractor
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor
from src.semantic.schema import (
    CANONICAL_FIELDS,
    SemanticExtractionOutput,
    SemanticFieldResult,
    SemanticSpan,
)


class _StubGliner(GlinerSemanticExtractor):
    def __init__(self, spans_by_field: dict[str, tuple[str, float]]) -> None:
        super().__init__(GlinerConfig(local_files_only=True))
        self._spans = spans_by_field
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


def _line(text: str, bbox: tuple[int, int, int, int], block_num: int = 1) -> OcrLine:
    return OcrLine(
        text=text,
        mean_conf=92.0,
        bbox=bbox,
        tokens=(),
        block_num=block_num,
        par_num=1,
        line_num=1,
    )


def test_p15_heldout_checksums_intact() -> None:
    checksum_file = Path("data/synthetic/heldout_resumes_p15/CHECKSUMS.sha256")
    assert checksum_file.exists()
    lines = [ln.strip() for ln in checksum_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 6
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        actual_hash = hashlib.sha256(Path(rel_path).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Prompt 15 held-out fixture modified: {rel_path}"


def test_section_isolation_blocks_projects_awards_and_non_dob_dates() -> None:
    text = (
        "Kavya Heldout\n"
        "Phone: +91 9811223344\n"
        "Email: kavya.heldout@example.org\n"
        "Document Updated: 10/11/2025\n"
        "WORK EXPERIENCE\n"
        "Lead ML Engineer\n"
        "Aravalli Data Labs Pvt Ltd\n"
        "2021 - 2025 (4 years)\n"
        "PROJECTS\n"
        "Invoice Audit Pipeline at Mewar Retail Systems\n"
        "Completed: 14/08/2023\n"
        "AWARDS\n"
        "Best Paper at Western Forum\n"
    )
    stub = _StubGliner(
        {
            "employment.company": ("Mewar Retail Systems", 0.90),
            "person.date_of_birth": ("14/08/2023", 0.85),
        }
    )
    out = CombinedSemanticExtractor(stub).extract(text, ocr_confidence=93.0)
    assert out.fields["employment.designation"].value == "Lead ML Engineer"
    assert out.fields["employment.company"].value == "Aravalli Data Labs Pvt Ltd"
    assert out.fields["employment.experience"].value == "4 years"
    assert out.fields["person.date_of_birth"].value is None


def test_date_prefixed_experience_rows_and_no_cross_row_duration_leak() -> None:
    for row1 in (
        "2022 - 2025 Software Engineer at Gujarat Demo Systems (3 years)",
        "2022–2025 Software Engineer at Gujarat Demo Systems (3 years)",
        "Jan 2022 - Dec 2025 Software Engineer at Gujarat Demo Systems (3 years)",
    ):
        text = (
            "Arjun Rowtest\n"
            "EXPERIENCE\n"
            f"{row1}\n"
            "2020 - 2022 Junior Developer at Web Corp (2 years)\n"
        )
        out = CombinedSemanticExtractor(_StubGliner({})).extract(text, ocr_confidence=92.0)
        assert out.fields["employment.designation"].value == "Software Engineer"
        assert out.fields["employment.company"].value == "Gujarat Demo Systems"
        assert out.fields["employment.experience"].value == "3 years"

    # Row 1 without duration must NOT inherit row 2's "(2 years)" semantically or deterministically
    no_dur_text = (
        "Arjun Rowtest\n"
        "EXPERIENCE\n"
        "2022 - 2025 Software Engineer at Gujarat Demo Systems\n"
        "2020 - 2022 Junior Developer at Web Corp (2 years)\n"
    )
    out_leak = CombinedSemanticExtractor(
        _StubGliner({"employment.experience": ("2 years", 0.91)})
    ).extract(no_dur_text, ocr_confidence=92.0)
    assert out_leak.fields["employment.experience"].value is None
    assert out_leak.fields["employment.experience"].reason == "secondary_experience_row_duration"


def test_table_layout_rejoins_date_column_with_same_row_description() -> None:
    table_lines = [
        _line("Arjun Tabletest", (36, 55, 240, 82), block_num=1),
        _line("EXPERIENCE", (36, 210, 165, 228), block_num=2),
        _line("2022 - 2025", (36, 255, 130, 273), block_num=3),
        _line("Backend Engineer at Sabarmati Tech Solutions (3 years)", (250, 254, 710, 273), block_num=4),
        _line("2020 - 2022", (36, 295, 130, 313), block_num=5),
        _line("Junior Developer at Gujarat Web Corp (2 years)", (250, 294, 620, 313), block_num=6),
        _line("EDUCATION", (36, 360, 155, 378), block_num=7),
        _line("2015 - 2019", (36, 405, 130, 423), block_num=8),
        _line("Gujarat Demo Engineering College", (250, 404, 540, 423), block_num=9),
    ]
    layout = reconstruct_resume_layout(table_lines)
    texts = [ln.text for ln in layout.lines]
    assert "2022 - 2025 Backend Engineer at Sabarmati Tech Solutions (3 years)" in texts
    assert "2020 - 2022 Junior Developer at Gujarat Web Corp (2 years)" in texts
    assert "2015 - 2019 Gujarat Demo Engineering College" in texts


def test_education_mtech_hyphen_synthetic_institute_and_department_anchor() -> None:
    text = (
        "Kavya Heldout\n"
        "EDUCATION\n"
        "M-Tech in Artificial Intelligence\n"
        "Department: Computer Science\n"
        "Jaipur Synthetic Institute\n"
        "2019 - 2021\n"
    )
    out = CombinedSemanticExtractor(_StubGliner({})).extract(text, ocr_confidence=92.0)
    assert out.fields["education.qualification"].value == "M.Tech"
    assert out.fields["education.department"].value == "Computer Science"
    assert out.fields["education.institution"].value == "Jaipur Synthetic Institute"


def test_ocr_spelling_not_silently_fuzzy_rewritten() -> None:
    text = (
        "Arjun Tabletest\n"
        "Address: 77 Riverfront Road, Anmedabad 380009\n"
        "EDUCATION\n"
        "Gujarat Demo Engineering College\n"
    )
    out = CombinedSemanticExtractor(_StubGliner({})).extract(text, ocr_confidence=91.0)
    assert out.fields["person.address"].value == "77 Riverfront Road, Anmedabad 380009"
