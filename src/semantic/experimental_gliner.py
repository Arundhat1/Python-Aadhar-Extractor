"""Experimental GLiNER multilingual v2.1 adapter for zero-shot semantic field extraction.

Runs strictly locally on CPU (or optional GPU) over OCR text, preserving exact
original text spans and character offsets without inventing or normalizing values.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.semantic.schema import (
    CANONICAL_FIELDS,
    SemanticExtractionOutput,
    SemanticFieldResult,
    SemanticSpan,
)

DEFAULT_GLINER_CHECKPOINT = "urchade/gliner_multi-v2.1"

# Descriptive labels passed to GLiNER paired one-to-one with canonical fields.
DEFAULT_LABEL_DESCRIPTIONS: dict[str, str] = {
    "person.name": "person full name",
    "person.address": "residential street address and postal code",
    "person.date_of_birth": "date of birth",
    "person.gender": "person gender",
    "person.phone": "telephone or mobile phone number",
    "person.email": "email address",
    "education.institution": "school, college, or university name",
    "education.department": "academic department or branch of study",
    "education.qualification": "academic degree, diploma, or qualification",
    "employment.company": "employer company or organization name",
    "employment.designation": "job title or role designation",
    "employment.experience": "years or duration of work experience",
}


@dataclass(frozen=True)
class GlinerConfig:
    checkpoint: str = DEFAULT_GLINER_CHECKPOINT
    device: str = "cpu"
    scan_threshold: float = 0.25
    accept_threshold: float = 0.45
    high_confidence_threshold: float = 0.70
    max_words_per_chunk: int = 280
    chunk_overlap_words: int = 40
    local_files_only: bool = False


def _word_chunks_with_char_offsets(
    text: str, max_words: int, overlap_words: int
) -> list[tuple[int, int, str]]:
    """Split text on word boundaries while preserving exact character offsets."""
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return []
    if len(matches) <= max_words:
        return [(0, len(text), text)]

    chunks: list[tuple[int, int, str]] = []
    step = max(1, max_words - overlap_words)
    idx = 0
    while idx < len(matches):
        end_idx = min(len(matches) - 1, idx + max_words - 1)
        char_start = matches[idx].start()
        char_end = matches[end_idx].end()
        chunks.append((char_start, char_end, text[char_start:char_end]))
        if end_idx == len(matches) - 1:
            break
        idx += step
    return chunks


def _dedupe_spans(spans: list[SemanticSpan]) -> list[SemanticSpan]:
    """Deduplicate overlapping chunk predictions, keeping the highest-confidence span."""
    kept: list[SemanticSpan] = []
    for cand in sorted(spans, key=lambda s: (-s.confidence, s.char_start, -len(s.original_span))):
        duplicate = False
        for prev in kept:
            if prev.canonical_field != cand.canonical_field:
                continue
            overlap = min(prev.char_end, cand.char_end) - max(prev.char_start, cand.char_start)
            if overlap > 0:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    kept.sort(key=lambda s: (s.char_start, s.canonical_field))
    return kept


class GlinerSemanticExtractor:
    """Zero-shot semantic extractor backed by ``urchade/gliner_multi-v2.1``."""

    name: str = "gliner_multi_v2_1"

    def __init__(
        self,
        config: GlinerConfig | None = None,
        label_descriptions: dict[str, str] | None = None,
    ) -> None:
        self.config = config or GlinerConfig()
        self.label_descriptions = dict(label_descriptions or DEFAULT_LABEL_DESCRIPTIONS)
        self._desc_to_canonical = {desc: field for field, desc in self.label_descriptions.items()}
        self._model: Any = None
        self.load_time_sec: float | None = None
        self.last_error: str | None = None

    @staticmethod
    def _resolve_model_source(checkpoint: str) -> str:
        """Return local HF snapshot path when cached with weights, else checkpoint id."""
        explicit = Path(checkpoint)
        if explicit.exists():
            return str(explicit)
        if "/" in checkpoint:
            hub_dir = Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub"
            snaps_dir = hub_dir / f"models--{checkpoint.replace('/', '--')}" / "snapshots"
            if snaps_dir.exists():
                for snap in sorted(snaps_dir.iterdir(), reverse=True):
                    if not snap.is_dir():
                        continue
                    has_cfg = (snap / "gliner_config.json").exists()
                    has_weights = (snap / "model.safetensors").exists() or (
                        snap / "pytorch_model.bin"
                    ).exists()
                    if has_cfg and has_weights:
                        return str(snap)
        return checkpoint

    def load(self) -> float:
        """Load GLiNER checkpoint onto CPU (or configured device) and return load time."""
        if self._model is not None and self.load_time_sec is not None:
            return self.load_time_sec

        # Guard against unintended HF telemetry or tokenizer parallelism spikes on Windows.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from gliner import GLiNER

        model_source = self._resolve_model_source(self.config.checkpoint)
        t0 = time.perf_counter()
        self._model = GLiNER.from_pretrained(
            model_source,
            map_location=self.config.device,
            local_files_only=self.config.local_files_only,
        )
        if hasattr(self._model, "to"):
            self._model.to(self.config.device)
        if hasattr(self._model, "eval"):
            self._model.eval()
        self.load_time_sec = time.perf_counter() - t0
        return self.load_time_sec

    def _ensure_model(self) -> Any:
        if self._model is None:
            self.load()
        return self._model

    def predict_raw_spans(self, text: str) -> list[SemanticSpan]:
        """Run GLiNER over OCR text and return exact-offset SemanticSpan candidates."""
        if not isinstance(text, str) or not text.strip():
            return []

        model = self._ensure_model()
        labels = list(self.label_descriptions.values())
        chunks = _word_chunks_with_char_offsets(
            text,
            max_words=self.config.max_words_per_chunk,
            overlap_words=self.config.chunk_overlap_words,
        )

        collected: list[SemanticSpan] = []
        for offset, _, chunk_text in chunks:
            preds = model.predict_entities(
                chunk_text,
                labels,
                flat_ner=True,
                threshold=self.config.scan_threshold,
            )
            for pred in preds:
                desc = str(pred.get("label", ""))
                canonical = self._desc_to_canonical.get(desc)
                if not canonical:
                    continue
                local_start = int(pred["start"])
                local_end = int(pred["end"])
                global_start = offset + local_start
                global_end = offset + local_end
                exact_span = text[global_start:global_end]
                if not exact_span.strip():
                    continue
                collected.append(
                    SemanticSpan(
                        canonical_field=canonical,
                        original_span=exact_span,
                        char_start=global_start,
                        char_end=global_end,
                        confidence=round(float(pred["score"]), 4),
                        raw_label=desc,
                    )
                )

        return _dedupe_spans(collected)

    def extract(
        self,
        text: str,
        ocr_confidence: float | None = None,
        active_fields: tuple[str, ...] = CANONICAL_FIELDS,
    ) -> SemanticExtractionOutput:
        """Extract canonical semantic fields with strict span/offset preservation and abstention."""
        self.last_error = None
        t0 = time.perf_counter()

        if not isinstance(text, str) or not text.strip():
            empty = {
                fld: SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=None,
                    char_start=None,
                    char_end=None,
                    extractor_confidence=0.0,
                    validation_status="not_found",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason="empty_ocr_text",
                )
                for fld in active_fields
            }
            return SemanticExtractionOutput(
                extractor_name=self.name,
                fields=empty,
                manual_review_required=True,
                review_reasons=["empty_ocr_text"],
                latency_sec=round(time.perf_counter() - t0, 4),
            )

        try:
            spans = self.predict_raw_spans(text)
        except Exception as exc:
            self.last_error = type(exc).__name__
            failed = {
                fld: SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=None,
                    char_start=None,
                    char_end=None,
                    extractor_confidence=0.0,
                    validation_status="abstained_low_confidence",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason=f"extractor_error:{type(exc).__name__}",
                )
                for fld in active_fields
            }
            return SemanticExtractionOutput(
                extractor_name=self.name,
                fields=failed,
                manual_review_required=True,
                review_reasons=[f"extractor_error:{type(exc).__name__}"],
                latency_sec=round(time.perf_counter() - t0, 4),
                error=type(exc).__name__,
            )

        by_field: dict[str, list[SemanticSpan]] = {f: [] for f in active_fields}
        for sp in spans:
            if sp.canonical_field in by_field:
                by_field[sp.canonical_field].append(sp)

        results: dict[str, SemanticFieldResult] = {}
        review_reasons: list[str] = []

        for fld in active_fields:
            cands = sorted(by_field[fld], key=lambda s: -s.confidence)
            if not cands:
                results[fld] = SemanticFieldResult(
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

            top = cands[0]
            if top.confidence < self.config.accept_threshold:
                reason = f"below_accept_threshold({top.confidence:.2f}<{self.config.accept_threshold:.2f})"
                review_reasons.append(f"{fld}:abstained")
                results[fld] = SemanticFieldResult(
                    canonical_field=fld,
                    value=None,
                    original_span=top.original_span,
                    char_start=top.char_start,
                    char_end=top.char_end,
                    extractor_confidence=top.confidence,
                    validation_status="abstained_low_confidence",
                    manual_review_required=True,
                    ocr_confidence=ocr_confidence,
                    reason=reason,
                    candidates=tuple(cands),
                )
                continue

            needs_review = top.confidence < self.config.high_confidence_threshold
            if needs_review:
                review_reasons.append(f"{fld}:low_confidence({top.confidence:.2f})")

            # Preserve original span verbatim without invention or normalization.
            results[fld] = SemanticFieldResult(
                canonical_field=fld,
                value=top.original_span,
                original_span=top.original_span,
                char_start=top.char_start,
                char_end=top.char_end,
                extractor_confidence=top.confidence,
                validation_status="unvalidated",
                manual_review_required=needs_review,
                ocr_confidence=ocr_confidence,
                reason="",
                candidates=tuple(cands),
            )

        return SemanticExtractionOutput(
            extractor_name=self.name,
            fields=results,
            manual_review_required=bool(review_reasons),
            review_reasons=review_reasons,
            latency_sec=round(time.perf_counter() - t0, 4),
        )
