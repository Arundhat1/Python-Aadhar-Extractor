"""Unified local multi-document extraction service (Aadhaar, PAN, Resume).

Runs 100% locally in memory using Tesseract OCR, deterministic Aadhaar/PAN
extractors, and a lazy-loaded GLiNER + deterministic guardrail runtime for
Resumes. Never writes temporary upload files or logs document content.
"""

from __future__ import annotations

import logging
import threading
from contextlib import closing
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from PIL import Image, UnidentifiedImageError

from src.classification import classify_document
from src.config import AppConfig, DEFAULT_CONFIG
from src.extraction.aadhaar import extract_aadhaar_from_lines
from src.extraction.certificate import extract_certificate_fields
from src.extraction.dob import extract_dob
from src.extraction.gender import extract_gender
from src.extraction.name import extract_name
from src.extraction.pan import extract_pan_fields
from src.extraction.passport import (
    MrzParseResult,
    _values_match,
    extract_passport_fields,
)
from src.extraction.types import FieldExtraction
from src.ocr.experimental_rapidocr import RapidOcrAdapter, RapidOcrConfig
from src.ocr.layout import reconstruct_resume_layout
from src.ocr.tesseract_engine import OcrBlock, OcrDocument, OcrLine, run_structured_ocr
from src.pipeline import ExtractionResult, _extract_from_bgr
from src.preprocessing.image_processing import (
    ImageQualityMetrics,
    ImageValidationError,
    load_image_from_bytes,
    preprocess_for_full_ocr,
)
from src.preprocessing.pdf_processing import (
    MAX_MULTIPAGE_PDF_PAGES,
    PdfPage1Result,
    PdfPageResult,
    PdfValidationError,
    is_pdf_signature,
    iter_pdf_pages,
)
from src.semantic.experimental_combined import (
    CombinedSemanticExtractor,
    DeterministicSemanticBaseline,
    _same_normalized_value,
    text_to_ocr_lines,
)
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor
from src.semantic.schema import CANONICAL_FIELDS

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG"}
ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/pdf",
    "application/octet-stream",
}

FIELD_LABELS: dict[str, str] = {
    "person.name": "Full Name",
    "person.fathers_name": "Father's Name",
    "person.date_of_birth": "Date of Birth",
    "person.gender": "Gender",
    "person.address": "Address",
    "person.phone": "Phone Number",
    "person.email": "Email Address",
    "identity.aadhaar_number": "Aadhaar Number",
    "identity.pan_number": "PAN Number",
    "education.institution": "Institution",
    "education.department": "Department / Branch",
    "education.qualification": "Qualification / Degree",
    "employment.company": "Company / Employer",
    "employment.designation": "Designation / Role",
    "employment.experience": "Experience",
    "certificate.date": "Certificate Issue / Completion Date",
    "certificate.number": "Certificate / Serial Number",
    "certificate.issuer": "Issuing Authority / Signatory",
    "identity.passport_number": "Passport Number",
    "identity.nationality": "Nationality",
    "identity.passport_expiry": "Passport Expiry Date",
    "identity.passport_issue_date": "Passport Issue Date",
    "identity.place_of_issue": "Place of Issue",
}

CERTIFICATE_FIELDS: tuple[str, ...] = (
    "person.name",
    "education.institution",
    "education.qualification",
    "education.department",
    "certificate.date",
    "certificate.number",
    "certificate.issuer",
    "person.date_of_birth",
)
CERTIFICATE_CORE_FIELDS = {"person.name", "education.qualification", "certificate.date"}

PASSPORT_FIELDS: tuple[str, ...] = (
    "identity.passport_number",
    "person.name",
    "person.date_of_birth",
    "person.gender",
    "identity.nationality",
    "identity.passport_expiry",
    "identity.passport_issue_date",
    "identity.place_of_issue",
    "person.address",
)
PASSPORT_CORE_FIELDS = {
    "identity.passport_number",
    "person.name",
    "person.date_of_birth",
    "identity.passport_expiry",
}

AADHAAR_FIELD_MAP = (
    ("name", "person.name"),
    ("dob", "person.date_of_birth"),
    ("gender", "person.gender"),
    ("aadhaar", "identity.aadhaar_number"),
)

PAN_FIELD_MAP = (
    ("pan_number", "identity.pan_number"),
    ("name", "person.name"),
    ("fathers_name", "person.fathers_name"),
    ("dob", "person.date_of_birth"),
    ("gender", "person.gender"),
)
PAN_REQUIRED_FIELDS = {"identity.pan_number", "person.name", "person.date_of_birth"}

RESUME_FIELDS: tuple[str, ...] = CANONICAL_FIELDS


class UploadFormatError(ValueError):
    """Raised when an uploaded file has an unsupported format."""


@dataclass(frozen=True)
class DocumentFieldView:
    field_name: str
    label: str
    value: str | None
    field_status: str  # extracted | uncertain | missing | invalid
    validation_status: str
    manual_review_required: bool
    confidence: float | None
    confidence_scale: str  # ocr_pct | rapidocr_pct | pdf_text | model_score | deterministic | none
    confidence_note: str
    reason: str = ""
    verhoeff_valid: bool | None = None
    deterministic_candidate: str | None = None
    semantic_candidate: str | None = None
    selected_source: str = "none"
    disagreement: bool = False
    source_page: int | None = None
    conflicting_candidates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentExtractionResult:
    filename: str
    status: str  # success | partial | abstained | invalid_image | invalid_pdf | semantic_unavailable
    document_type: str  # aadhaar | pan | resume | unknown
    classification_confidence: float
    classification_signals: list[str]
    extraction_method: str
    needs_manual_review: bool
    review_reasons: list[str]
    gliner_status: str  # not_required | loaded | unavailable
    gliner_error: str | None
    fields: dict[str, DocumentFieldView]
    quality: ImageQualityMetrics | None
    warnings: list[str]
    error: str | None = None
    input_format: str = "image"  # image | pdf_text | pdf_image
    page_count: int = 1
    pages_processed: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "status": self.status,
            "document_type": self.document_type,
            "classification_confidence": self.classification_confidence,
            "classification_signals": list(self.classification_signals),
            "extraction_method": self.extraction_method,
            "needs_manual_review": self.needs_manual_review,
            "review_reasons": list(self.review_reasons),
            "gliner_status": self.gliner_status,
            "gliner_error": self.gliner_error,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
            "quality": asdict(self.quality) if self.quality is not None else None,
            "warnings": list(self.warnings),
            "error": self.error,
            "input_format": self.input_format,
            "page_count": self.page_count,
            "pages_processed": self.pages_processed,
        }


class LazyGlinerManager:
    """Thread-safe lazy singleton loader for GLiNER resume extraction."""

    def __init__(
        self,
        factory: Callable[[], GlinerSemanticExtractor] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._factory = factory or (
            lambda: GlinerSemanticExtractor(
                GlinerConfig(device="cpu", local_files_only=True)
            )
        )
        self._extractor: GlinerSemanticExtractor | None = None
        self._combined: CombinedSemanticExtractor | None = None
        self._load_error: str | None = None
        self._attempted: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._combined is not None

    def get_combined(self) -> tuple[CombinedSemanticExtractor | None, str | None]:
        """Load GLiNER at most once when first required; reuse thereafter."""
        if self._combined is not None:
            return self._combined, None
        with self._lock:
            if self._combined is not None:
                return self._combined, None
            if self._attempted and self._load_error is not None:
                return None, self._load_error
            self._attempted = True
            try:
                extractor = self._factory()
                extractor.load()
                self._extractor = extractor
                self._combined = CombinedSemanticExtractor(extractor)
                self._load_error = None
                return self._combined, None
            except Exception as exc:  # noqa: BLE001 - report explicit unavailability to caller
                self._load_error = (
                    f"GLiNER semantic model could not be loaded locally ({type(exc).__name__}: {exc})."
                )
                logger.warning("GLiNER lazy load unavailable: %s", type(exc).__name__)
                return None, self._load_error


DEFAULT_GLINER_MANAGER = LazyGlinerManager()


class LazyRapidOcrManager:
    """Thread-safe lazy singleton loader for optional RapidOCR EN passport MRZ fallback."""

    def __init__(
        self,
        factory: Callable[[], RapidOcrAdapter] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._factory = factory or (lambda: RapidOcrAdapter(RapidOcrConfig(rec_lang="en")))
        self._adapter: RapidOcrAdapter | None = None
        self._load_error: str | None = None
        self._attempted: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._adapter is not None

    def get_adapter(self) -> tuple[RapidOcrAdapter | None, str | None]:
        if self._adapter is not None:
            return self._adapter, None
        with self._lock:
            if self._adapter is not None:
                return self._adapter, None
            if self._attempted and self._load_error is not None:
                return None, self._load_error
            self._attempted = True
            try:
                adapter = self._factory()
                adapter.load()
                self._adapter = adapter
                self._load_error = None
                return self._adapter, None
            except Exception as exc:  # noqa: BLE001
                self._load_error = (
                    f"RapidOCR MRZ fallback could not be loaded locally ({type(exc).__name__})."
                )
                logger.warning("RapidOCR MRZ fallback unavailable: %s", type(exc).__name__)
                return None, self._load_error


DEFAULT_RAPIDOCR_MANAGER = LazyRapidOcrManager()


def validate_upload_format(
    filename: str | None,
    content_type: str | None,
    payload: bytes,
) -> None:
    """Strictly allow PNG, JPG, JPEG, and PDF uploads with magic-byte consistency."""
    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise UploadFormatError(
            f"Unsupported file extension '{ext}'. Supported formats: PNG, JPG, JPEG, PDF."
        )
    ct = content_type.split(";")[0].strip().lower() if content_type else ""
    if ct and ct not in ALLOWED_CONTENT_TYPES:
        raise UploadFormatError(
            f"Unsupported content type '{ct}'. Supported formats: PNG, JPG, JPEG, PDF."
        )
    if ext == ".pdf" and ct in ("image/png", "image/jpeg", "image/jpg"):
        raise UploadFormatError(
            f"Extension '.pdf' is inconsistent with image content type '{ct}'."
        )
    if ext in (".png", ".jpg", ".jpeg") and ct == "application/pdf":
        raise UploadFormatError(
            f"Extension '{ext}' is inconsistent with 'application/pdf' content type."
        )

    if not payload:
        return

    pdf_magic = is_pdf_signature(payload)
    pil_fmt: str | None = None
    try:
        with Image.open(BytesIO(payload)) as img:
            pil_fmt = (img.format or "").upper() or None
    except (UnidentifiedImageError, OSError, ValueError):
        pil_fmt = None

    expects_pdf = (ext == ".pdf") or (ct == "application/pdf")
    if expects_pdf:
        if pil_fmt is not None:
            raise UploadFormatError(
                f"Uploaded '{ext or ct}' file contains image bytes ('{pil_fmt}'), not a PDF."
            )
        return

    if pdf_magic:
        raise UploadFormatError("PDF content cannot be uploaded as an image file.")
    if pil_fmt is not None and pil_fmt not in ALLOWED_PIL_FORMATS:
        raise UploadFormatError(
            f"Unsupported image format '{pil_fmt}'. Supported formats: PNG, JPG, JPEG, PDF."
        )


def _map_deterministic_field(
    canonical_name: str,
    res: FieldExtraction,
    *,
    required: bool,
    is_text_layer: bool = False,
) -> DocumentFieldView:
    label = FIELD_LABELS.get(canonical_name, canonical_name)
    conf: float | None = None if is_text_layer else round(float(res.confidence), 1)
    if res.status in ("rejected_checksum", "rejected_format"):
        return DocumentFieldView(
            field_name=canonical_name,
            label=label,
            value=None,
            field_status="invalid",
            validation_status=res.status,
            manual_review_required=True,
            confidence=conf,
            confidence_scale="pdf_text" if is_text_layer else "ocr_pct",
            confidence_note=(
                f"Embedded PDF text failed validation ({res.reason})"
                if is_text_layer
                else f"OCR score {conf:.1f}% - failed validation ({res.reason})"
            ),
            reason=res.reason,
            verhoeff_valid=res.verhoeff_valid,
        )
    if res.status == "abstained":
        return DocumentFieldView(
            field_name=canonical_name,
            label=label,
            value=None,
            field_status="uncertain",
            validation_status="abstained_low_confidence",
            manual_review_required=True,
            confidence=conf,
            confidence_scale="pdf_text" if is_text_layer else "ocr_pct",
            confidence_note=(
                "Embedded PDF text below threshold (manual entry needed)"
                if is_text_layer
                else f"OCR score {conf:.1f}% below threshold (manual entry needed)"
            ),
            reason=res.reason,
            verhoeff_valid=res.verhoeff_valid,
        )
    if res.status == "not_found" or res.value is None:
        return DocumentFieldView(
            field_name=canonical_name,
            label=label,
            value=None,
            field_status="missing",
            validation_status="not_found",
            manual_review_required=required,
            confidence=0.0 if not is_text_layer else None,
            confidence_scale="pdf_text" if is_text_layer else "ocr_pct",
            confidence_note="Not found in embedded PDF text" if is_text_layer else "Not found in OCR output",
            reason=res.reason,
            verhoeff_valid=res.verhoeff_valid,
        )

    low_conf = False if is_text_layer else (float(conf or 0.0) < 70.0)
    if canonical_name == "identity.aadhaar_number":
        val_status = "verhoeff_valid" if res.verhoeff_valid else "extracted"
    elif canonical_name == "identity.pan_number":
        val_status = "pan_format_valid"
    else:
        val_status = "valid"

    return DocumentFieldView(
        field_name=canonical_name,
        label=label,
        value=res.value,
        field_status="uncertain" if low_conf else "extracted",
        validation_status=val_status,
        manual_review_required=low_conf,
        confidence=conf,
        confidence_scale="pdf_text" if is_text_layer else "ocr_pct",
        confidence_note=(
            "Embedded PDF text layer (no OCR score - verify value)"
            if is_text_layer
            else f"OCR token mean {conf:.1f}% (indicator only, verify value)"
        ),
        reason=res.reason,
        verhoeff_valid=res.verhoeff_valid,
        deterministic_candidate=res.value,
        semantic_candidate=None,
        selected_source="deterministic",
        disagreement=False,
    )


def _process_aadhaar(
    filename: str,
    bgr,
    class_conf: float,
    class_signals: list[str],
    config: AppConfig,
) -> DocumentExtractionResult:
    legacy: ExtractionResult = _extract_from_bgr(bgr, config=config)
    fields: dict[str, DocumentFieldView] = {}
    for legacy_key, canonical in AADHAAR_FIELD_MAP:
        fields[canonical] = _map_deterministic_field(
            canonical, legacy.fields[legacy_key], required=True
        )
    return DocumentExtractionResult(
        filename=filename,
        status=legacy.status,
        document_type="aadhaar",
        classification_confidence=class_conf,
        classification_signals=class_signals,
        extraction_method="deterministic_aadhaar",
        needs_manual_review=legacy.needs_manual_review,
        review_reasons=list(legacy.review_reasons or []),
        gliner_status="not_required",
        gliner_error=None,
        fields=fields,
        quality=legacy.quality,
        warnings=list(legacy.warnings),
        error=legacy.error,
    )


def _process_aadhaar_from_lines(
    filename: str,
    lines: list[OcrLine],
    class_conf: float,
    class_signals: list[str],
    config: AppConfig,
) -> DocumentExtractionResult:
    """Run deterministic Aadhaar extractors and Verhoeff validation on text-layer lines."""
    dob_res = extract_dob(lines, min_confidence=config.min_field_confidence)
    gender_res = extract_gender(
        lines,
        dob_line_index=dob_res.line_index,
        min_confidence=config.min_field_confidence,
    )
    name_res = extract_name(
        lines,
        dob_line_index=dob_res.line_index,
        min_confidence=config.min_field_confidence,
    )
    aadhaar_res = extract_aadhaar_from_lines(lines, config=config)

    raw_fields = {
        "name": name_res,
        "dob": dob_res,
        "gender": gender_res,
        "aadhaar": aadhaar_res,
    }
    fields: dict[str, DocumentFieldView] = {}
    for legacy_key, canonical in AADHAAR_FIELD_MAP:
        fields[canonical] = _map_deterministic_field(
            canonical, raw_fields[legacy_key], required=True, is_text_layer=True
        )

    extracted_count = sum(1 for f in raw_fields.values() if f.status == "extracted")
    if extracted_count == len(raw_fields):
        doc_status = "success"
    elif extracted_count > 0:
        doc_status = "partial"
    else:
        doc_status = "abstained"

    review_reasons: list[str] = []
    for fname, fval in raw_fields.items():
        if fval.status != "extracted":
            review_reasons.append(f"{fname}:{fval.status}")
    if raw_fields["aadhaar"].verhoeff_valid is False:
        review_reasons.append("aadhaar:verhoeff_invalid")

    return DocumentExtractionResult(
        filename=filename,
        status=doc_status,
        document_type="aadhaar",
        classification_confidence=class_conf,
        classification_signals=class_signals,
        extraction_method="deterministic_aadhaar",
        needs_manual_review=bool(review_reasons),
        review_reasons=review_reasons,
        gliner_status="not_required",
        gliner_error=None,
        fields=fields,
        quality=None,
        warnings=[],
    )


def _process_pan(
    filename: str,
    gray_ocr,
    lines: list[OcrLine],
    quality: ImageQualityMetrics | None,
    warnings: list[str],
    class_conf: float,
    class_signals: list[str],
    config: AppConfig,
) -> DocumentExtractionResult:
    is_text_layer = gray_ocr is None
    pan_raw = extract_pan_fields(
        lines,
        min_field_confidence=config.min_field_confidence,
        min_pan_confidence=config.min_aadhaar_confidence,
    )
    # Retry sparse OCR if key PAN fields are missing (only when a raster OCR image is present)
    if gray_ocr is not None and any(pan_raw[k].value is None for k in ("pan_number", "name", "dob")):
        alt_doc = run_structured_ocr(gray_ocr, config=config, psm=11)
        if alt_doc.lines:
            alt_pan = extract_pan_fields(
                alt_doc.lines,
                min_field_confidence=config.min_field_confidence,
                min_pan_confidence=config.min_aadhaar_confidence,
            )
            for key in pan_raw:
                if pan_raw[key].value is None and alt_pan[key].value is not None:
                    pan_raw[key] = alt_pan[key]

    fields: dict[str, DocumentFieldView] = {}
    for pan_key, canonical in PAN_FIELD_MAP:
        fields[canonical] = _map_deterministic_field(
            canonical,
            pan_raw[pan_key],
            required=(canonical in PAN_REQUIRED_FIELDS),
            is_text_layer=is_text_layer,
        )

    review_reasons: list[str] = []
    if quality is not None and quality.is_low_sharpness:
        review_reasons.append("low_image_sharpness")
    for canonical, fview in fields.items():
        if fview.field_status == "invalid":
            review_reasons.append(f"{canonical}:{fview.validation_status}")
        elif fview.field_status == "uncertain":
            review_reasons.append(f"{canonical}:uncertain")
        elif fview.field_status == "missing" and canonical in PAN_REQUIRED_FIELDS:
            review_reasons.append(f"{canonical}:missing")

    req_extracted = sum(
        1 for c in PAN_REQUIRED_FIELDS if fields[c].value is not None and fields[c].field_status != "invalid"
    )
    if req_extracted == len(PAN_REQUIRED_FIELDS):
        doc_status = "success"
    elif req_extracted > 0:
        doc_status = "partial"
    else:
        doc_status = "abstained"

    return DocumentExtractionResult(
        filename=filename,
        status=doc_status,
        document_type="pan",
        classification_confidence=class_conf,
        classification_signals=class_signals,
        extraction_method="deterministic_pan",
        needs_manual_review=bool(review_reasons),
        review_reasons=review_reasons,
        gliner_status="not_required",
        gliner_error=None,
        fields=fields,
        quality=quality,
        warnings=warnings,
    )


def _is_mrz_strictly_valid(mrz: MrzParseResult) -> bool:
    return (
        mrz.detected
        and mrz.structural_valid
        and bool(mrz.passport_check_valid)
        and bool(mrz.dob_check_valid)
        and bool(mrz.expiry_check_valid)
        and bool(mrz.composite_check_valid)
    )


def _process_passport(
    filename: str,
    lines: list[OcrLine],
    mean_ocr_conf: float | None,
    quality: ImageQualityMetrics | None,
    warnings: list[str],
    class_conf: float,
    class_signals: list[str],
    *,
    gray_ocr: Any = None,
    rapidocr_manager: LazyRapidOcrManager | None = None,
) -> DocumentExtractionResult:
    """Extract Indian passport fields deterministically with narrowly scoped RapidOCR MRZ fallback."""
    is_text_layer = mean_ocr_conf is None
    pp_res = extract_passport_fields(lines)
    review_reasons = list(pp_res.review_reasons)
    all_warnings = list(warnings) + list(pp_res.warnings)

    if quality is not None and quality.is_low_sharpness and "low_image_sharpness" not in review_reasons:
        review_reasons.insert(0, "low_image_sharpness")

    extraction_method = "deterministic_passport_td3"
    active_res = pp_res
    used_fallback = False
    tesseract_preserved_fields: set[str] = set()
    ocr_engine_conflicts: dict[str, list[dict[str, object]]] = {}

    tess_mrz_ok = _is_mrz_strictly_valid(pp_res.mrz)
    if not is_text_layer and gray_ocr is not None and not tess_mrz_ok and rapidocr_manager is not None:
        adapter, load_err = rapidocr_manager.get_adapter()
        if adapter is None:
            if "rapidocr_mrz_fallback_unavailable" not in review_reasons:
                review_reasons.append("rapidocr_mrz_fallback_unavailable")
            if load_err:
                all_warnings.append(load_err)
        else:
            fb_lines, _ = adapter.run_full_ocr(gray_ocr, psm=3)
            fb_res = extract_passport_fields(fb_lines)
            if _is_mrz_strictly_valid(fb_res.mrz):
                used_fallback = True
                extraction_method = "tesseract_plus_rapidocr_mrz_fallback"
                active_res = fb_res
                review_reasons = list(fb_res.review_reasons)
                all_warnings = list(warnings) + list(fb_res.warnings)
                all_warnings.append(
                    "Tesseract MRZ validation failed; recovered verified TD3 MRZ via RapidOCR EN fallback."
                )
                if quality is not None and quality.is_low_sharpness and "low_image_sharpness" not in review_reasons:
                    review_reasons.insert(0, "low_image_sharpness")

                # Reconcile non-conflicting Tesseract VIZ candidates & preserve any OCR disagreements
                for canonical in PASSPORT_FIELDS:
                    t_fe = pp_res.fields[canonical]
                    f_fe = fb_res.fields[canonical]
                    if t_fe.status == "extracted" and t_fe.value is not None:
                        if f_fe.status == "extracted" and f_fe.value is not None:
                            if not _values_match(canonical, t_fe.value, f_fe.value):
                                ocr_engine_conflicts[canonical] = [
                                    {"value": t_fe.value, "source": "tesseract_ocr"},
                                    {"value": f_fe.value, "source": "rapidocr_en_fallback"},
                                ]
                                tag = f"{canonical}:ocr_engine_conflict"
                                if tag not in review_reasons:
                                    review_reasons.append(tag)
                        elif f_fe.status == "not_found":
                            # Preserve Tesseract VIZ extraction if RapidOCR missed an optional label
                            active_res.fields[canonical] = t_fe
                            tesseract_preserved_fields.add(canonical)
            else:
                if "passport_mrz_fallback_failed" not in review_reasons:
                    review_reasons.append("passport_mrz_fallback_failed")
                all_warnings.append(
                    "Both Tesseract and RapidOCR EN fallback failed TD3 MRZ validation; manual review required."
                )
                for canonical in PASSPORT_FIELDS:
                    t_fe = pp_res.fields[canonical]
                    f_fe = fb_res.fields[canonical]
                    if (
                        t_fe.status == "extracted"
                        and t_fe.value is not None
                        and f_fe.status == "extracted"
                        and f_fe.value is not None
                        and not _values_match(canonical, t_fe.value, f_fe.value)
                    ):
                        ocr_engine_conflicts[canonical] = [
                            {"value": f_fe.value, "source": "rapidocr_en_fallback"},
                        ]
                        tag = f"{canonical}:ocr_engine_conflict"
                        if tag not in review_reasons:
                            review_reasons.append(tag)

    mrz_verified = (
        active_res.mrz.detected
        and active_res.mrz.structural_valid
        and bool(active_res.mrz.composite_check_valid)
    )
    fields: dict[str, DocumentFieldView] = {}
    for canonical in PASSPORT_FIELDS:
        fe = active_res.fields[canonical]
        fconflicts = list(active_res.conflicting_candidates.get(canonical, [])) + ocr_engine_conflicts.get(canonical, [])
        has_conflict = bool(ocr_engine_conflicts.get(canonical)) or bool(active_res.conflicting_candidates.get(canonical))
        conf = None if is_text_layer else round(float(fe.confidence), 1)
        field_from_rapidocr = (
            not is_text_layer and used_fallback and canonical not in tesseract_preserved_fields
        )
        scale = (
            "pdf_text"
            if is_text_layer
            else ("rapidocr_pct" if field_from_rapidocr else "ocr_pct")
        )

        if fe.status == "rejected_checksum":
            fields[canonical] = DocumentFieldView(
                field_name=canonical,
                label=FIELD_LABELS.get(canonical, canonical),
                value=None,
                field_status="invalid",
                validation_status="rejected_mrz_checksum",
                manual_review_required=True,
                confidence=conf,
                confidence_scale=scale,
                confidence_note=f"MRZ validation rejected field ({fe.reason})",
                reason=fe.reason,
                deterministic_candidate=None,
                selected_source="none",
                disagreement=has_conflict,
                conflicting_candidates=fconflicts,
            )
        elif fe.status == "abstained" or canonical in ocr_engine_conflicts:
            fields[canonical] = DocumentFieldView(
                field_name=canonical,
                label=FIELD_LABELS.get(canonical, canonical),
                value=fe.value,
                field_status="uncertain",
                validation_status="abstained_ambiguous" if fe.status == "abstained" else "ocr_engine_conflict",
                manual_review_required=True,
                confidence=conf,
                confidence_scale=scale,
                confidence_note=(
                    "OCR engine conflict between Tesseract and RapidOCR fallback - manual review required"
                    if canonical in ocr_engine_conflicts
                    else f"Conflict or ambiguous century ({fe.reason}) - manual review required"
                ),
                reason="ocr_engine_conflict" if canonical in ocr_engine_conflicts else fe.reason,
                deterministic_candidate=fe.value,
                selected_source="deterministic" if fe.value is not None else "none",
                disagreement=True,
                conflicting_candidates=fconflicts,
            )
        elif fe.status == "not_found" or fe.value is None:
            req = canonical in PASSPORT_CORE_FIELDS
            fields[canonical] = DocumentFieldView(
                field_name=canonical,
                label=FIELD_LABELS.get(canonical, canonical),
                value=None,
                field_status="missing",
                validation_status="not_found",
                manual_review_required=req,
                confidence=0.0 if not is_text_layer else None,
                confidence_scale=scale,
                confidence_note="Not found in passport document",
                reason=fe.reason,
            )
        else:
            val_status = "valid"
            if canonical == "identity.passport_expiry" and active_res.is_expired is True:
                val_status = "expired"
            elif mrz_verified and fe.reason == "td3_mrz_verified":
                val_status = "mrz_verified"
            # Keep RapidOCR fallback confidence uncalibrated (acceptance relies on strict TD3 check digits,
            # not Tesseract's 70% threshold).
            needs_field_rev = (fe.reason == "viz_label_unverified_by_mrz") or (
                not is_text_layer and not field_from_rapidocr and float(conf or 0.0) < 70.0
            )
            src_suffix = " (RapidOCR EN fallback; uncalibrated score)" if field_from_rapidocr else ""
            fields[canonical] = DocumentFieldView(
                field_name=canonical,
                label=FIELD_LABELS.get(canonical, canonical),
                value=fe.value,
                field_status="uncertain" if needs_field_rev else "extracted",
                validation_status=val_status,
                manual_review_required=needs_field_rev,
                confidence=conf,
                confidence_scale=scale,
                confidence_note=(
                    f"TD3 MRZ check-digit verified{src_suffix}"
                    if val_status == "mrz_verified"
                    else (
                        f"Passport is expired (verified){src_suffix}"
                        if val_status == "expired"
                        else f"Extracted via {fe.reason}{src_suffix}"
                    )
                ),
                reason=fe.reason,
                deterministic_candidate=fe.value,
                selected_source="deterministic",
                disagreement=has_conflict,
                conflicting_candidates=fconflicts,
            )

    for canonical in PASSPORT_CORE_FIELDS:
        if fields[canonical].field_status == "missing":
            tag = f"{canonical}:missing"
            if tag not in review_reasons:
                review_reasons.append(tag)
        elif fields[canonical].field_status == "invalid":
            tag = f"{canonical}:{fields[canonical].reason or 'rejected_mrz_checksum'}"
            if tag not in review_reasons:
                review_reasons.append(tag)

    valid_core = sum(
        1
        for c in PASSPORT_CORE_FIELDS
        if fields[c].value is not None and fields[c].field_status != "invalid"
    )
    any_valid = sum(
        1 for v in fields.values() if v.value is not None and v.field_status != "invalid"
    )
    if valid_core == len(PASSPORT_CORE_FIELDS) and not review_reasons:
        doc_status = "success"
    elif any_valid > 0:
        doc_status = "partial"
    else:
        doc_status = "abstained"

    return DocumentExtractionResult(
        filename=filename,
        status=doc_status,
        document_type="passport",
        classification_confidence=class_conf,
        classification_signals=class_signals,
        extraction_method=extraction_method,
        needs_manual_review=bool(review_reasons) or any(f.manual_review_required for f in fields.values()),
        review_reasons=review_reasons,
        gliner_status="not_required",
        gliner_error=None,
        fields=fields,
        quality=quality,
        warnings=list(dict.fromkeys(all_warnings)),
    )


def _process_certificate(
    filename: str,
    lines: list[OcrLine],
    mean_ocr_conf: float | None,
    quality: ImageQualityMetrics | None,
    warnings: list[str],
    class_conf: float,
    class_signals: list[str],
    *,
    gliner_manager: LazyGlinerManager | None = None,
) -> DocumentExtractionResult:
    """Extract certificate fields deterministically, with strictly guarded optional GLiNER fallback."""
    is_text_layer = mean_ocr_conf is None
    cert_res = extract_certificate_fields(lines)
    raw_fields = dict(cert_res.fields)
    review_reasons = list(cert_res.review_reasons)
    conflicts_map = {k: list(v) for k, v in cert_res.conflicting_candidates.items()}

    if quality is not None and quality.is_low_sharpness:
        review_reasons.insert(0, "low_image_sharpness")

    gliner_status = "not_required"
    gliner_error: str | None = None
    extraction_method = "deterministic_certificate"

    fields: dict[str, DocumentFieldView] = {}
    for canonical in CERTIFICATE_FIELDS:
        fe = raw_fields[canonical]
        fconflicts = conflicts_map.get(canonical, [])
        if fe.status == "abstained":
            conf = None if is_text_layer else round(float(fe.confidence), 1)
            fields[canonical] = DocumentFieldView(
                field_name=canonical,
                label=FIELD_LABELS.get(canonical, canonical),
                value=fe.value,
                field_status="uncertain",
                validation_status="abstained_ambiguous",
                manual_review_required=True,
                confidence=conf,
                confidence_scale="pdf_text" if is_text_layer else "ocr_pct",
                confidence_note=f"Ambiguous or unlabelled candidate ({fe.reason}) - manual review required",
                reason=fe.reason,
                deterministic_candidate=fe.value,
                selected_source="deterministic" if fe.value is not None else "none",
                disagreement=bool(fconflicts),
                conflicting_candidates=fconflicts,
            )
            tag = f"{canonical}:{fe.reason}"
            if tag not in review_reasons and not any(r.endswith(fe.reason) for r in review_reasons):
                review_reasons.append(tag)
        else:
            fview = _map_deterministic_field(
                canonical,
                fe,
                required=(canonical in CERTIFICATE_CORE_FIELDS),
                is_text_layer=is_text_layer,
            )
            if fconflicts:
                fview = replace(fview, conflicting_candidates=fconflicts, disagreement=True, manual_review_required=True)
            fields[canonical] = fview

    # Optional GLiNER fallback ONLY when deterministic extraction misses recipient, qualification, or org/issuer
    has_org = bool(fields["education.institution"].value or fields["certificate.issuer"].value)
    needs_semantic_fallback = (
        fields["person.name"].value is None
        or fields["education.qualification"].value is None
        or not has_org
    )
    if gliner_manager is not None and needs_semantic_fallback and not is_text_layer:
        # Avoid spinning up GLiNER unless deterministic extraction left a core semantic slot blank
        combined, load_err = gliner_manager.get_combined()
        if combined is None:
            gliner_status = "unavailable"
            gliner_error = load_err
        else:
            gliner_status = "loaded"
            extraction_method = "gliner_combined_certificate"
            full_text = "\n".join(ln.text for ln in lines)
            sem_out = combined.extract(
                full_text,
                ocr_confidence=mean_ocr_conf,
                active_fields=("person.name", "education.institution", "education.qualification", "education.department"),
            )
            for canonical in ("person.name", "education.institution", "education.qualification", "education.department"):
                cur = fields[canonical]
                sem_res = sem_out.fields.get(canonical)
                if sem_res is None or not sem_res.semantic_candidate:
                    continue
                if cur.value is None and sem_res.value is not None:
                    # Never let semantic fallback surface signatory titles as recipient name
                    if canonical == "person.name" and cur.reason == "ambiguous_recipient_name":
                        continue
                    fields[canonical] = DocumentFieldView(
                        field_name=canonical,
                        label=FIELD_LABELS.get(canonical, canonical),
                        value=sem_res.value,
                        field_status="uncertain",
                        validation_status=sem_res.validation_status,
                        manual_review_required=True,
                        confidence=round(sem_res.extractor_confidence, 3),
                        confidence_scale="model_score",
                        confidence_note=f"Optional GLiNER fallback score {sem_res.extractor_confidence:.2f} (verify value)",
                        reason="gliner_certificate_fallback",
                        deterministic_candidate=None,
                        semantic_candidate=sem_res.semantic_candidate,
                        selected_source="semantic",
                        disagreement=False,
                    )
                elif cur.value is not None and not _same_normalized_value(cur.value, sem_res.semantic_candidate):
                    # Deterministic stays authoritative; record semantic as advisory conflict if meaningfully different
                    fields[canonical] = replace(
                        cur,
                        semantic_candidate=sem_res.semantic_candidate,
                        disagreement=True,
                    )

    for canonical in CERTIFICATE_CORE_FIELDS:
        if fields[canonical].field_status == "missing":
            tag = f"{canonical}:missing"
            if tag not in review_reasons:
                review_reasons.append(tag)

    core_extracted = sum(
        1 for c in CERTIFICATE_CORE_FIELDS if fields[c].value is not None and fields[c].field_status != "invalid"
    )
    if core_extracted == len(CERTIFICATE_CORE_FIELDS) and not review_reasons:
        doc_status = "success"
    elif sum(1 for v in fields.values() if v.value is not None) > 0:
        doc_status = "partial" if review_reasons or core_extracted < len(CERTIFICATE_CORE_FIELDS) else "success"
    else:
        doc_status = "abstained"

    return DocumentExtractionResult(
        filename=filename,
        status=doc_status,
        document_type="certificate",
        classification_confidence=class_conf,
        classification_signals=class_signals,
        extraction_method=extraction_method,
        needs_manual_review=bool(review_reasons) or any(f.manual_review_required for f in fields.values()),
        review_reasons=review_reasons,
        gliner_status=gliner_status,
        gliner_error=gliner_error,
        fields=fields,
        quality=quality,
        warnings=list(warnings),
    )


def _process_resume(
    filename: str,
    ocr_doc: OcrDocument,
    mean_ocr_conf: float | None,
    quality: ImageQualityMetrics | None,
    warnings: list[str],
    class_conf: float,
    class_signals: list[str],
    gliner_manager: LazyGlinerManager,
) -> DocumentExtractionResult:
    layout = reconstruct_resume_layout(ocr_doc)
    ocr_text = layout.text
    combined, load_error = gliner_manager.get_combined()
    is_text_layer = mean_ocr_conf is None

    if combined is None:
        # Honest fallback: run deterministic contact/name/dob baseline and flag semantic unavailability.
        det_out = DeterministicSemanticBaseline().extract(
            ocr_text, ocr_confidence=mean_ocr_conf, active_fields=RESUME_FIELDS
        )
        fields: dict[str, DocumentFieldView] = {}
        for fld in RESUME_FIELDS:
            res = det_out.fields[fld]
            if res.value is not None:
                fields[fld] = DocumentFieldView(
                    field_name=fld,
                    label=FIELD_LABELS.get(fld, fld),
                    value=res.value,
                    field_status="uncertain",
                    validation_status="deterministic_only_gliner_unavailable",
                    manual_review_required=True,
                    confidence=None if is_text_layer else round(float(mean_ocr_conf or 0.0), 1),
                    confidence_scale="pdf_text" if is_text_layer else "ocr_pct",
                    confidence_note=(
                        "Embedded PDF text (deterministic fallback only; GLiNER unavailable)"
                        if is_text_layer
                        else f"OCR mean {mean_ocr_conf:.1f}% (deterministic fallback only; GLiNER unavailable)"
                    ),
                    reason=res.reason or "gliner_unavailable",
                    deterministic_candidate=res.value,
                    semantic_candidate=None,
                    selected_source="deterministic",
                    disagreement=False,
                )
            else:
                fields[fld] = DocumentFieldView(
                    field_name=fld,
                    label=FIELD_LABELS.get(fld, fld),
                    value=None,
                    field_status="missing",
                    validation_status="gliner_unavailable",
                    manual_review_required=True,
                    confidence=0.0,
                    confidence_scale="none",
                    confidence_note="Semantic extraction unavailable (GLiNER failed to load)",
                    reason="gliner_unavailable",
                )

        return DocumentExtractionResult(
            filename=filename,
            status="semantic_unavailable",
            document_type="resume",
            classification_confidence=class_conf,
            classification_signals=class_signals,
            extraction_method="resume_gliner_unavailable",
            needs_manual_review=True,
            review_reasons=["gliner_semantic_model_unavailable"],
            gliner_status="unavailable",
            gliner_error=load_error,
            fields=fields,
            quality=quality,
            warnings=warnings + ["GLiNER semantic model unavailable; semantic fields were not extracted."],
            error=load_error,
        )

    sem_out = combined.extract(
        ocr_text, ocr_confidence=mean_ocr_conf, active_fields=RESUME_FIELDS
    )
    fields = {}
    for fld in RESUME_FIELDS:
        res = sem_out.fields[fld]
        label = FIELD_LABELS.get(fld, fld)
        if res.validation_status == "invalid_format":
            fields[fld] = DocumentFieldView(
                field_name=fld,
                label=label,
                value=None,
                field_status="invalid",
                validation_status="invalid_format",
                manual_review_required=True,
                confidence=round(res.extractor_confidence, 3),
                confidence_scale="model_score",
                confidence_note=(
                    f"Model score {res.extractor_confidence:.2f} rejected by validator ({res.reason})"
                ),
                reason=res.reason,
                deterministic_candidate=res.deterministic_candidate,
                semantic_candidate=res.semantic_candidate,
                selected_source=res.selected_source,
                disagreement=res.disagreement,
            )
        elif res.validation_status == "abstained_low_confidence":
            fields[fld] = DocumentFieldView(
                field_name=fld,
                label=label,
                value=None,
                field_status="uncertain",
                validation_status="abstained_low_confidence",
                manual_review_required=True,
                confidence=round(res.extractor_confidence, 3),
                confidence_scale="model_score",
                confidence_note=(
                    f"Model score {res.extractor_confidence:.2f} too low - abstained (manual review)"
                ),
                reason=res.reason,
                deterministic_candidate=res.deterministic_candidate,
                semantic_candidate=res.semantic_candidate,
                selected_source=res.selected_source,
                disagreement=res.disagreement,
            )
        elif res.value is None:
            fields[fld] = DocumentFieldView(
                field_name=fld,
                label=label,
                value=None,
                field_status="missing",
                validation_status="not_found",
                manual_review_required=False,
                confidence=0.0,
                confidence_scale="none",
                confidence_note="Not found in document",
                reason=res.reason,
                deterministic_candidate=res.deterministic_candidate,
                semantic_candidate=res.semantic_candidate,
                selected_source=res.selected_source,
                disagreement=res.disagreement,
            )
        else:
            is_uncertain = (
                res.manual_review_required
                or res.disagreement
                or "fallback" in res.reason
                or "override" in res.reason
            )
            is_det_selected = (
                res.selected_source == "deterministic"
                or "fallback" in res.reason
                or (
                    res.reason.startswith(("anchored_", "section_", "header_"))
                    and res.extractor_confidence in (0.0, 1.0)
                )
            )
            if is_det_selected:
                if is_text_layer:
                    score = None
                    scale = "pdf_text"
                    if res.disagreement:
                        note = (
                            f"Deterministic/layout rule kept over GLiNER score {res.extractor_confidence:.2f} "
                            f"(embedded PDF text - verify value)"
                        )
                    else:
                        note = f"Deterministic/layout rule ({res.reason}; embedded PDF text - verify value)"
                else:
                    score = round(float(mean_ocr_conf or 0.0), 1)
                    scale = "ocr_pct"
                    if res.disagreement:
                        note = (
                            f"Deterministic/layout rule kept over GLiNER score {res.extractor_confidence:.2f}; "
                            f"OCR mean {mean_ocr_conf:.1f}% - verify value"
                        )
                    else:
                        note = f"Deterministic/layout rule ({res.reason}; OCR mean {mean_ocr_conf:.1f}% - verify value)"
            else:
                score = round(res.extractor_confidence, 3)
                scale = "model_score"
                note = (
                    f"Model score {res.extractor_confidence:.2f} on embedded PDF text (heuristic only, not a guarantee)"
                    if is_text_layer
                    else f"Model score {res.extractor_confidence:.2f}, OCR mean {mean_ocr_conf:.1f}% (heuristic only, not a guarantee)"
                )
            fields[fld] = DocumentFieldView(
                field_name=fld,
                label=label,
                value=res.value,
                field_status="uncertain" if is_uncertain else "extracted",
                validation_status=res.validation_status,
                manual_review_required=is_uncertain,
                confidence=score,
                confidence_scale=scale,
                confidence_note=note,
                reason=res.reason,
                deterministic_candidate=res.deterministic_candidate,
                semantic_candidate=res.semantic_candidate,
                selected_source=res.selected_source,
                disagreement=res.disagreement,
            )

    extracted_non_empty = sum(1 for v in fields.values() if v.value is not None)
    review_reasons = list(sem_out.review_reasons)
    is_low_sharpness = bool(quality is not None and quality.is_low_sharpness)
    if is_low_sharpness and "low_image_sharpness" not in review_reasons:
        review_reasons.insert(0, "low_image_sharpness")
    if extracted_non_empty == 0:
        doc_status = "abstained"
    elif review_reasons or extracted_non_empty < 4:
        doc_status = "partial"
    else:
        doc_status = "success"

    return DocumentExtractionResult(
        filename=filename,
        status=doc_status,
        document_type="resume",
        classification_confidence=class_conf,
        classification_signals=class_signals,
        extraction_method="gliner_combined_resume",
        needs_manual_review=bool(review_reasons) or sem_out.manual_review_required or is_low_sharpness,
        review_reasons=review_reasons,
        gliner_status="loaded",
        gliner_error=None,
        fields=fields,
        quality=quality,
        warnings=warnings,
    )


def _tag_fields_source_page(
    fields: dict[str, DocumentFieldView],
    page_num: int,
) -> dict[str, DocumentFieldView]:
    """Attach 1-based source_page when a field value or candidate was observed on page_num."""
    tagged: dict[str, DocumentFieldView] = {}
    for k, fv in fields.items():
        has_evidence = (
            fv.value is not None
            or fv.deterministic_candidate is not None
            or fv.semantic_candidate is not None
        )
        tagged[k] = replace(fv, source_page=page_num if has_evidence else None)
    return tagged


def _extract_from_bgr_document(
    bgr,
    *,
    filename: str,
    config: AppConfig,
    gliner_manager: LazyGlinerManager,
    rapidocr_manager: LazyRapidOcrManager | None = None,
    page_num: int = 1,
) -> DocumentExtractionResult:
    """Classify and extract Aadhaar, PAN, or Resume from an in-memory BGR image array."""
    gray_ocr, quality = preprocess_for_full_ocr(bgr, config=config)
    warnings: list[str] = []
    if quality.is_low_sharpness:
        warnings.append(
            f"low_image_sharpness (laplacian_variance={quality.laplacian_variance})"
        )

    ocr_doc = run_structured_ocr(gray_ocr, config=config, psm=3)
    if not ocr_doc.lines:
        ocr_doc = run_structured_ocr(gray_ocr, config=config, psm=6)
    lines = ocr_doc.lines
    tokens = ocr_doc.tokens
    valid_confs = [t.conf for t in tokens if t.conf >= 0.0]
    mean_conf = round(sum(valid_confs) / len(valid_confs), 2) if valid_confs else 0.0

    if not lines:
        return DocumentExtractionResult(
            filename=filename,
            status="abstained",
            document_type="unknown",
            classification_confidence=0.0,
            classification_signals=["no_ocr_text"],
            extraction_method="none",
            needs_manual_review=True,
            review_reasons=["no_ocr_text_detected"],
            gliner_status="not_required",
            gliner_error=None,
            fields={},
            quality=quality,
            warnings=warnings + ["no_ocr_text_detected"],
        )

    classification = classify_document(lines)
    doc_type = classification.document_type
    signals = list(classification.signals)

    if doc_type == "aadhaar":
        res = _process_aadhaar(
            filename, bgr, classification.confidence, signals, config=config
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_num))
    if doc_type == "pan":
        res = _process_pan(
            filename,
            gray_ocr,
            lines,
            quality,
            warnings,
            classification.confidence,
            signals,
            config=config,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_num))
    if doc_type == "resume":
        res = _process_resume(
            filename,
            ocr_doc,
            mean_conf,
            quality,
            warnings,
            classification.confidence,
            signals,
            gliner_manager=gliner_manager,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_num))
    if doc_type == "certificate":
        res = _process_certificate(
            filename,
            ocr_doc.lines,
            mean_conf,
            quality,
            warnings,
            classification.confidence,
            signals,
            gliner_manager=gliner_manager,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_num))
    if doc_type == "passport":
        res = _process_passport(
            filename,
            ocr_doc.lines,
            mean_conf,
            quality,
            warnings,
            classification.confidence,
            signals,
            gray_ocr=gray_ocr,
            rapidocr_manager=rapidocr_manager or DEFAULT_RAPIDOCR_MANAGER,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_num))

    return DocumentExtractionResult(
        filename=filename,
        status="abstained",
        document_type="unknown",
        classification_confidence=0.0,
        classification_signals=signals,
        extraction_method="none",
        needs_manual_review=True,
        review_reasons=["unrecognized_document_type"],
        gliner_status="not_required",
        gliner_error=None,
        fields={},
        quality=quality,
        warnings=warnings + ["Could not deterministically classify document as Aadhaar, PAN, or Resume."],
    )


def _finalize_pdf_result(
    res: DocumentExtractionResult,
    *,
    input_format: str,
    page_count: int,
    pages_processed: int,
    extra_review_reasons: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    force_partial: bool = False,
) -> DocumentExtractionResult:
    review_reasons = list(res.review_reasons)
    warnings = list(res.warnings)
    needs_review = res.needs_manual_review
    status = res.status

    for rr in extra_review_reasons or ():
        if rr not in review_reasons:
            review_reasons.append(rr)
    for w in extra_warnings or ():
        if w not in warnings:
            warnings.append(w)

    if page_count > 1 and res.document_type in ("aadhaar", "pan", "certificate", "passport"):
        if "multipage_pdf_page1_only" not in review_reasons:
            review_reasons.append("multipage_pdf_page1_only")
        msg = f"Multi-page PDF detected ({page_count} pages); only page 1 was processed."
        if msg not in warnings:
            warnings.append(msg)
        needs_review = True
        if status == "success":
            status = "partial"

    if force_partial:
        needs_review = True
        if status == "success":
            status = "partial"

    return replace(
        res,
        status=status,
        needs_manual_review=needs_review,
        review_reasons=review_reasons,
        warnings=warnings,
        input_format=input_format,
        page_count=page_count,
        pages_processed=pages_processed,
    )


def _extract_single_pdf_page(
    page_res: PdfPageResult,
    *,
    filename: str,
    config: AppConfig,
    gliner_manager: LazyGlinerManager,
    rapidocr_manager: LazyRapidOcrManager | None = None,
) -> DocumentExtractionResult:
    """Classify and extract a single non-empty, non-failed PDF page preserving 1-based source_page."""
    if page_res.mode == "pdf_image" and page_res.bgr_image is not None:
        return _extract_from_bgr_document(
            page_res.bgr_image,
            filename=filename,
            config=config,
            gliner_manager=gliner_manager,
            rapidocr_manager=rapidocr_manager,
            page_num=page_res.page_number,
        )

    lines = text_to_ocr_lines(page_res.raw_text, default_conf=100.0)
    if not lines:
        return DocumentExtractionResult(
            filename=filename,
            status="abstained",
            document_type="unknown",
            classification_confidence=0.0,
            classification_signals=["no_pdf_text"],
            extraction_method="none",
            needs_manual_review=True,
            review_reasons=["no_pdf_text_detected"],
            gliner_status="not_required",
            gliner_error=None,
            fields={},
            quality=None,
            warnings=[f"No text could be extracted from PDF page {page_res.page_number}."],
        )

    classification = classify_document(lines)
    doc_type = classification.document_type
    signals = list(classification.signals)

    if doc_type == "aadhaar":
        res = _process_aadhaar_from_lines(
            filename, lines, classification.confidence, signals, config=config
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_res.page_number))
    if doc_type == "pan":
        res = _process_pan(
            filename,
            None,
            lines,
            None,
            [],
            classification.confidence,
            signals,
            config=config,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_res.page_number))
    if doc_type == "resume":
        blocks = [
            OcrBlock(
                block_num=idx + 1,
                bbox=ln.bbox,
                lines=(ln,),
                mean_conf=ln.mean_conf,
                text=ln.text,
            )
            for idx, ln in enumerate(lines)
        ]
        tokens = [tok for ln in lines for tok in ln.tokens]
        ocr_doc = OcrDocument(
            lines=lines,
            tokens=tokens,
            blocks=blocks,
            image_width=1000,
            image_height=max(800, len(lines) * 35),
        )
        res = _process_resume(
            filename,
            ocr_doc,
            None,
            None,
            [],
            classification.confidence,
            signals,
            gliner_manager=gliner_manager,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_res.page_number))
    if doc_type == "certificate":
        res = _process_certificate(
            filename,
            lines,
            None,
            None,
            [],
            classification.confidence,
            signals,
            gliner_manager=gliner_manager,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_res.page_number))
    if doc_type == "passport":
        res = _process_passport(
            filename,
            lines,
            None,
            None,
            [],
            classification.confidence,
            signals,
        )
        return replace(res, fields=_tag_fields_source_page(res.fields, page_res.page_number))

    return DocumentExtractionResult(
        filename=filename,
        status="abstained",
        document_type="unknown",
        classification_confidence=0.0,
        classification_signals=signals,
        extraction_method="none",
        needs_manual_review=True,
        review_reasons=["unrecognized_document_type"],
        gliner_status="not_required",
        gliner_error=None,
        fields={},
        quality=None,
        warnings=[
            f"Could not deterministically classify PDF page {page_res.page_number} as Aadhaar, PAN, or Resume."
        ],
    )


def _merge_resume_page_fields(
    agg_fields: dict[str, DocumentFieldView],
    page_fields: dict[str, DocumentFieldView],
    page_num: int,
    review_reasons: list[str],
    warnings: list[str],
) -> None:
    """Aggregate per-page Resume fields without silently overwriting conflicts."""
    for fld in RESUME_FIELDS:
        cand = page_fields[fld]
        if cand.value is not None and cand.source_page is None:
            cand = replace(cand, source_page=page_num)

        cur = agg_fields.get(fld)
        if cur is None:
            agg_fields[fld] = cand
            continue

        if cur.value is None:
            if cand.value is not None:
                # Preserve earlier page invalid/abstained observation as provenance if helpful.
                agg_fields[fld] = cand
            elif cur.field_status == "missing" and cand.field_status != "missing":
                agg_fields[fld] = cand
            continue

        if cand.value is None:
            continue

        # Both pages yielded non-empty values for the same field.
        if _same_normalized_value(fld, cur.value, cand.value):
            if cur.selected_source == "semantic" and cand.selected_source in ("deterministic", "agreed"):
                agg_fields[fld] = cand
            continue

        # Distinct conflicting values across pages: never silently overwrite.
        cur_is_det = cur.selected_source in ("deterministic", "agreed")
        cand_is_det = cand.selected_source in ("deterministic", "agreed")
        cur_page = cur.source_page or 1
        conflict_tag = f"{fld}:multipage_conflict(p{cur_page}_vs_p{page_num})"

        if not cur_is_det and cand_is_det:
            # Cross-page deterministic-vs-semantic precedence: deterministic overrides semantic advisory.
            displaced_entry = {
                "value": cur.value,
                "source_page": cur.source_page,
                "selected_source": cur.selected_source,
                "reason": cur.reason,
            }
            new_conflicts = list(cur.conflicting_candidates)
            if displaced_entry not in new_conflicts:
                new_conflicts.append(displaced_entry)
            agg_fields[fld] = replace(
                cand,
                field_status="uncertain",
                manual_review_required=True,
                deterministic_candidate=cand.deterministic_candidate or cand.value,
                semantic_candidate=cand.semantic_candidate or cur.semantic_candidate or cur.value,
                selected_source="deterministic",
                disagreement=True,
                reason="deterministic_semantic_disagreement",
                conflicting_candidates=new_conflicts,
            )
            for rr in (f"{fld}:deterministic_semantic_disagreement", conflict_tag):
                if rr not in review_reasons:
                    review_reasons.append(rr)
            warnings.append(
                f"Conflicting values for {fld} across pages {cur_page} and {page_num}; "
                f"deterministic page {page_num} candidate took precedence pending review."
            )
        else:
            # Keep earlier page value in page order and preserve the conflicting candidate.
            cand_entry = {
                "value": cand.value,
                "source_page": page_num,
                "selected_source": cand.selected_source,
                "reason": cand.reason,
            }
            new_conflicts = list(cur.conflicting_candidates)
            if cand_entry not in new_conflicts:
                new_conflicts.append(cand_entry)

            is_det_sem_conflict = cur_is_det and cand.selected_source == "semantic"
            sem_cand = (
                cur.semantic_candidate or cand.value
                if is_det_sem_conflict
                else cur.semantic_candidate
            )
            new_reason = (
                cur.reason
                if "multipage_conflict" in cur.reason
                else (f"{cur.reason}; multipage_conflict(p{cur_page}_vs_p{page_num})" if cur.reason else f"multipage_conflict(p{cur_page}_vs_p{page_num})")
            )
            agg_fields[fld] = replace(
                cur,
                field_status="uncertain",
                manual_review_required=True,
                disagreement=cur.disagreement or is_det_sem_conflict,
                semantic_candidate=sem_cand,
                reason=new_reason,
                conflicting_candidates=new_conflicts,
            )
            if conflict_tag not in review_reasons:
                review_reasons.append(conflict_tag)
            warnings.append(
                f"Conflicting values for {fld} across pages {cur_page} and {page_num}; "
                f"retained page {cur_page} candidate pending manual review."
            )


def _aggregate_resume_pages(
    page_results: list[tuple[int, DocumentExtractionResult]],
    *,
    filename: str,
    input_format: str,
    page_count: int,
    pages_processed: int,
    first_quality: ImageQualityMetrics | None,
    empty_pages: list[int],
    failed_pages: list[int],
    skipped_pages: list[tuple[int, str]],
    extra_warnings: list[str],
) -> DocumentExtractionResult:
    agg_fields: dict[str, DocumentFieldView] = {}
    review_reasons: list[str] = []
    warnings: list[str] = list(extra_warnings)
    gliner_loaded = False
    gliner_unavailable = False
    gliner_error: str | None = None
    best_conf = 0.0
    signals: list[str] = []

    for page_num, p_res in page_results:
        if p_res.gliner_status == "loaded":
            gliner_loaded = True
        elif p_res.gliner_status == "unavailable":
            gliner_unavailable = True
            gliner_error = gliner_error or p_res.gliner_error
        if p_res.classification_confidence > best_conf:
            best_conf = p_res.classification_confidence
        for sig in p_res.classification_signals:
            if sig not in signals:
                signals.append(sig)
        for w in p_res.warnings:
            if w not in warnings:
                warnings.append(w)

        _merge_resume_page_fields(agg_fields, p_res.fields, page_num, review_reasons, warnings)
        for rr in p_res.review_reasons:
            if rr not in review_reasons:
                review_reasons.append(rr)

    if empty_pages:
        if "empty_pdf_page" not in review_reasons:
            review_reasons.append("empty_pdf_page")
        warnings.append(f"Empty PDF page(s) skipped: {empty_pages}.")
    if failed_pages:
        if "partial_pdf_page_failure" not in review_reasons:
            review_reasons.append("partial_pdf_page_failure")
        warnings.append(f"PDF page extraction/rendering failed on page(s): {failed_pages}.")
    if skipped_pages:
        warnings.append(
            "Skipped non-resume/unrecognized page(s): "
            + ", ".join(f"page {p} ({cls})" for p, cls in skipped_pages)
            + "."
        )
    if page_count > MAX_MULTIPAGE_PDF_PAGES:
        if "pdf_page_limit_exceeded" not in review_reasons:
            review_reasons.append("pdf_page_limit_exceeded")
        warnings.append(
            f"PDF has {page_count} pages; capped processing at {MAX_MULTIPAGE_PDF_PAGES} pages."
        )

    extracted_non_empty = sum(1 for v in agg_fields.values() if v.value is not None)
    if gliner_unavailable and not gliner_loaded:
        gliner_status = "unavailable"
        extraction_method = "resume_gliner_unavailable"
    elif gliner_loaded:
        gliner_status = "loaded"
        extraction_method = "gliner_combined_resume"
    else:
        gliner_status = "not_required"
        extraction_method = "deterministic_resume"

    if extracted_non_empty == 0:
        doc_status = "abstained"
    elif gliner_unavailable and not gliner_loaded:
        doc_status = "semantic_unavailable"
    elif (
        failed_pages
        or page_count > MAX_MULTIPAGE_PDF_PAGES
        or review_reasons
        or extracted_non_empty < 4
    ):
        doc_status = "partial"
    else:
        doc_status = "success"

    return DocumentExtractionResult(
        filename=filename,
        status=doc_status,
        document_type="resume",
        classification_confidence=best_conf,
        classification_signals=signals,
        extraction_method=extraction_method,
        needs_manual_review=bool(review_reasons) or bool(failed_pages) or bool(empty_pages),
        review_reasons=review_reasons,
        gliner_status=gliner_status,
        gliner_error=gliner_error,
        fields=agg_fields,
        quality=first_quality,
        warnings=warnings,
        input_format=input_format,
        page_count=page_count,
        pages_processed=pages_processed,
    )


def _extract_pdf_from_bytes(
    pdf_bytes: bytes,
    *,
    filename: str,
    config: AppConfig,
    gliner_manager: LazyGlinerManager,
    rapidocr_manager: LazyRapidOcrManager | None = None,
) -> DocumentExtractionResult:
    """Stream PDF pages with Aadhaar/PAN page-1-only guardrails and all-page Resume aggregation."""
    doc_type_locked: str | None = None
    first_id_res: tuple[int, PdfPageResult, DocumentExtractionResult] | None = None
    resume_pages: list[tuple[int, DocumentExtractionResult]] = []
    processed_modes: set[str] = set()
    empty_pages: list[int] = []
    failed_pages: list[int] = []
    skipped_pages: list[tuple[int, str]] = []
    first_quality: ImageQualityMetrics | None = None
    extra_warnings: list[str] = []
    pages_processed_ok = 0
    page_count = 0

    try:
        with closing(
            iter_pdf_pages(pdf_bytes, config=config, max_pages=MAX_MULTIPAGE_PDF_PAGES)
        ) as page_stream:
            for page_res in page_stream:
                page_count = page_res.page_count
                if page_res.mode == "failed":
                    failed_pages.append(page_res.page_number)
                    extra_warnings.append(page_res.error or f"Page {page_res.page_number} failed.")
                    continue
                if page_res.mode == "empty":
                    empty_pages.append(page_res.page_number)
                    continue

                try:
                    page_out = _extract_single_pdf_page(
                        page_res,
                        filename=filename,
                        config=config,
                        gliner_manager=gliner_manager,
                        rapidocr_manager=rapidocr_manager,
                    )
                except Exception as exc:  # noqa: BLE001
                    failed_pages.append(page_res.page_number)
                    extra_warnings.append(
                        f"PDF page {page_res.page_number} extraction failed: {type(exc).__name__}"
                    )
                    continue
                if first_quality is None and page_out.quality is not None:
                    first_quality = page_out.quality

                if doc_type_locked is None:
                    if page_out.document_type in ("aadhaar", "pan", "certificate", "passport"):
                        doc_type_locked = page_out.document_type
                        processed_modes.add(page_res.mode)
                        pages_processed_ok += 1
                        first_id_res = (page_res.page_number, page_res, page_out)
                        break
                    if page_out.document_type == "resume":
                        doc_type_locked = "resume"
                        processed_modes.add(page_res.mode)
                        pages_processed_ok += 1
                        resume_pages.append((page_res.page_number, page_out))
                        continue
                    skipped_pages.append((page_res.page_number, page_out.document_type))
                    pages_processed_ok += 1
                    continue

                # Subsequent pages when locked to Resume
                if page_out.document_type == "resume":
                    processed_modes.add(page_res.mode)
                    pages_processed_ok += 1
                    resume_pages.append((page_res.page_number, page_out))
                else:
                    skipped_pages.append((page_res.page_number, page_out.document_type))
                    pages_processed_ok += 1
    except PdfValidationError as exc:
        return DocumentExtractionResult(
            filename=filename,
            status="invalid_pdf",
            document_type="unknown",
            classification_confidence=0.0,
            classification_signals=[],
            extraction_method="none",
            needs_manual_review=True,
            review_reasons=["invalid_pdf"],
            gliner_status="not_required",
            gliner_error=None,
            fields={},
            quality=None,
            warnings=[],
            error=str(exc),
            input_format="pdf_text",
            page_count=0,
            pages_processed=0,
        )

    if first_id_res is not None:
        _, page_res, page_out = first_id_res
        extra_reasons: list[str] = []
        id_warnings: list[str] = list(extra_warnings)
        force_partial = False
        if failed_pages:
            extra_reasons.append("partial_pdf_page_failure")
            force_partial = True
        if empty_pages:
            extra_reasons.append("empty_pdf_page")
            id_warnings.append(f"Empty PDF page(s) before page {page_res.page_number}: {empty_pages}.")
            force_partial = True
        return _finalize_pdf_result(
            page_out,
            input_format=page_res.mode,
            page_count=page_count,
            pages_processed=pages_processed_ok,
            extra_review_reasons=extra_reasons,
            extra_warnings=id_warnings,
            force_partial=force_partial,
        )

    if resume_pages:
        if len(processed_modes) > 1:
            inp_fmt = "pdf_mixed"
        elif processed_modes:
            inp_fmt = next(iter(processed_modes))
        else:
            inp_fmt = "pdf_text"
        return _aggregate_resume_pages(
            resume_pages,
            filename=filename,
            input_format=inp_fmt,
            page_count=page_count,
            pages_processed=pages_processed_ok,
            first_quality=first_quality,
            empty_pages=empty_pages,
            failed_pages=failed_pages,
            skipped_pages=skipped_pages,
            extra_warnings=extra_warnings,
        )

    # No pages classified as Aadhaar, PAN, or Resume
    review_reasons: list[str] = []
    if failed_pages:
        review_reasons.append("partial_pdf_page_failure" if pages_processed_ok > 0 else "invalid_pdf_pages")
    if empty_pages:
        review_reasons.append("empty_pdf_page")
    if skipped_pages:
        review_reasons.append("unrecognized_document_type")
    if page_count > MAX_MULTIPAGE_PDF_PAGES:
        review_reasons.append("pdf_page_limit_exceeded")
        extra_warnings.append(
            f"PDF has {page_count} pages; capped processing at {MAX_MULTIPAGE_PDF_PAGES} pages."
        )
    if not review_reasons:
        review_reasons.append("no_pdf_text_detected")

    return DocumentExtractionResult(
        filename=filename,
        status="abstained",
        document_type="unknown",
        classification_confidence=0.0,
        classification_signals=["no_supported_document_detected"],
        extraction_method="none",
        needs_manual_review=True,
        review_reasons=review_reasons,
        gliner_status="not_required",
        gliner_error=None,
        fields={},
        quality=first_quality,
        warnings=extra_warnings + ["Could not extract a valid Aadhaar, PAN, or Resume from PDF."],
        input_format="pdf_text",
        page_count=page_count,
        pages_processed=pages_processed_ok,
    )


def extract_document_from_bytes(
    image_bytes: bytes,
    *,
    filename: str = "uploaded_document",
    config: AppConfig = DEFAULT_CONFIG,
    gliner_manager: LazyGlinerManager | None = None,
    rapidocr_manager: LazyRapidOcrManager | None = None,
) -> DocumentExtractionResult:
    """Classify and extract supported document bytes purely locally."""
    manager = gliner_manager or DEFAULT_GLINER_MANAGER
    ro_manager = rapidocr_manager or DEFAULT_RAPIDOCR_MANAGER
    if Path(filename).suffix.lower() == ".pdf" or is_pdf_signature(image_bytes):
        return _extract_pdf_from_bytes(
            image_bytes,
            filename=filename,
            config=config,
            gliner_manager=manager,
            rapidocr_manager=ro_manager,
        )

    try:
        bgr = load_image_from_bytes(image_bytes, config=config)
    except ImageValidationError as exc:
        return DocumentExtractionResult(
            filename=filename,
            status="invalid_image",
            document_type="unknown",
            classification_confidence=0.0,
            classification_signals=[],
            extraction_method="none",
            needs_manual_review=True,
            review_reasons=["invalid_image"],
            gliner_status="not_required",
            gliner_error=None,
            fields={},
            quality=None,
            warnings=[],
            error=str(exc),
        )

    return _extract_from_bgr_document(
        bgr,
        filename=filename,
        config=config,
        gliner_manager=manager,
        rapidocr_manager=ro_manager,
    )
