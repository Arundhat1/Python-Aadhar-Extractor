"""Shared extraction result types."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FieldExtraction:
    """Result for a single extracted document field."""

    value: str | None
    confidence: float
    status: str  # extracted | abstained | not_found | rejected_checksum
    reason: str = ""
    line_index: int | None = None
    verhoeff_valid: bool | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
