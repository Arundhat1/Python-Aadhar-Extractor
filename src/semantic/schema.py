"""Canonical semantic field extraction schema with span offsets and validation status."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

CANONICAL_FIELDS: tuple[str, ...] = (
    "person.name",
    "person.address",
    "person.date_of_birth",
    "person.gender",
    "person.phone",
    "person.email",
    "education.institution",
    "education.department",
    "education.qualification",
    "employment.company",
    "employment.designation",
    "employment.experience",
)


@dataclass(frozen=True)
class SemanticSpan:
    """Raw span candidate emitted by a semantic extractor before validation."""

    canonical_field: str
    original_span: str
    char_start: int
    char_end: int
    confidence: float
    raw_label: str


@dataclass(frozen=True)
class SemanticFieldResult:
    """Unified semantic output preserving raw span, offsets, separate confidence, and validation."""

    canonical_field: str
    value: str | None
    original_span: str | None
    char_start: int | None
    char_end: int | None
    extractor_confidence: float
    validation_status: str  # unvalidated | valid | invalid_format | rejected_policy | abstained_low_confidence | not_found
    manual_review_required: bool
    ocr_confidence: float | None = None
    reason: str = ""
    deterministic_candidate: str | None = None
    semantic_candidate: str | None = None
    selected_source: str = "none"  # deterministic | semantic | agreed | none
    disagreement: bool = False
    candidates: tuple[SemanticSpan, ...] = ()

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["candidates"] = [asdict(c) for c in self.candidates]
        return payload


@dataclass(frozen=True)
class SemanticExtractionOutput:
    """Document-level semantic extraction output across all canonical fields."""

    extractor_name: str
    fields: dict[str, SemanticFieldResult]
    manual_review_required: bool
    review_reasons: list[str] = field(default_factory=list)
    latency_sec: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "extractor_name": self.extractor_name,
            "manual_review_required": self.manual_review_required,
            "review_reasons": list(self.review_reasons),
            "latency_sec": self.latency_sec,
            "error": self.error,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
        }
