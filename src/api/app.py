"""FastAPI application for local privacy-first multi-document extraction."""

from __future__ import annotations

import hmac
import logging
import re
import sys
from pathlib import Path

from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.config import AppConfig, DEFAULT_CONFIG
from src.document_ai import (
    LazyGlinerManager,
    LazyRapidOcrManager,
    UploadFormatError,
    extract_document_from_bytes,
    validate_upload_format,
)
from src.pipeline import extract_from_bytes

logger = logging.getLogger(__name__)
_RAW_UI_PATH = Path(__file__).resolve().parent / "ui.html"
_MEIPASS_UI_PATH = (
    Path(getattr(sys, "_MEIPASS", "")) / "src" / "api" / "ui.html"
    if getattr(sys, "_MEIPASS", None)
    else _RAW_UI_PATH
)
_UI_HTML_PATH = _RAW_UI_PATH if _RAW_UI_PATH.exists() else _MEIPASS_UI_PATH
_HOST_ALLOW_RE = re.compile(r"^(?:127\.0\.0\.1(?::\d+)?|testserver)$", re.IGNORECASE)


def _build_origin_regex(allowed_extension_ids: tuple[str, ...]) -> re.Pattern[str]:
    if allowed_extension_ids:
        escaped = "|".join(re.escape(ext_id) for ext_id in allowed_extension_ids)
        return re.compile(rf"^(?:http://127\.0\.0\.1(?::\d+)?|chrome-extension://(?:{escaped}))$")
    return re.compile(r"^(?:http://127\.0\.0\.1(?::\d+)?|chrome-extension://[a-p]{32})$")

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/bmp",
    "image/webp",
    "application/octet-stream",
}


class FieldResponse(BaseModel):
    value: str | None
    confidence: float
    status: str
    reason: str = ""
    line_index: int | None = None
    verhoeff_valid: bool | None = None


class QualityResponse(BaseModel):
    width: int
    height: int
    laplacian_variance: float
    mean_brightness: float
    contrast_std: float
    skew_angle_deg: float
    is_low_sharpness: bool


class ExtractionResponse(BaseModel):
    filename: str
    status: str
    needs_manual_review: bool
    review_reasons: list[str]
    fields: dict[str, FieldResponse]
    quality: QualityResponse | None = None
    warnings: list[str]
    error: str | None = None
    input_format: str = "image"
    page_count: int = 1
    pages_processed: int = 1


class DocumentFieldResponse(BaseModel):
    field_name: str
    label: str
    value: str | None
    field_status: str
    validation_status: str
    manual_review_required: bool
    confidence: float | None = None
    confidence_scale: str
    confidence_note: str
    reason: str = ""
    verhoeff_valid: bool | None = None
    deterministic_candidate: str | None = None
    semantic_candidate: str | None = None
    selected_source: str = "none"
    disagreement: bool = False
    source_page: int | None = None
    conflicting_candidates: list[dict[str, Any]] = Field(default_factory=list)


class DocumentExtractionResponse(BaseModel):
    filename: str
    status: str
    document_type: str
    classification_confidence: float
    classification_signals: list[str]
    extraction_method: str
    needs_manual_review: bool
    review_reasons: list[str]
    gliner_status: str
    gliner_error: str | None = None
    fields: dict[str, DocumentFieldResponse]
    quality: QualityResponse | None = None
    warnings: list[str]
    error: str | None = None
    input_format: str = "image"
    page_count: int = 1
    pages_processed: int = 1


def create_app(
    config: AppConfig = DEFAULT_CONFIG,
    gliner_manager: LazyGlinerManager | None = None,
    rapidocr_manager: LazyRapidOcrManager | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Local Document AI Extractor",
        version="2.0.0",
        description="Privacy-first local multi-document extraction (Aadhaar, PAN, Resume).",
    )
    runtime_gliner = gliner_manager or LazyGlinerManager()
    runtime_rapidocr = rapidocr_manager or LazyRapidOcrManager()
    origin_regex = _build_origin_regex(config.allowed_extension_ids)

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=origin_regex.pattern,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["X-Local-Token", "Content-Type"],
    )

    def _verify_host_and_origin(request: Request) -> None:
        host = (request.headers.get("host") or "").strip()
        if not host or not _HOST_ALLOW_RE.fullmatch(host):
            raise HTTPException(status_code=403, detail="Disallowed Host header; bind to 127.0.0.1 only.")
        origin = (request.headers.get("origin") or "").strip()
        if origin and not origin_regex.fullmatch(origin):
            raise HTTPException(
                status_code=403,
                detail="Disallowed request origin; only 127.0.0.1 and permitted Chrome extension origins are allowed.",
            )

    def _verify_local_request(
        request: Request,
        x_local_token: str | None = Header(default=None, alias="X-Local-Token"),
    ) -> None:
        _verify_host_and_origin(request)
        if not x_local_token or not hmac.compare_digest(x_local_token, config.local_api_token):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid X-Local-Token for local extraction API.",
            )

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        _verify_host_and_origin(request)
        return {
            "status": "ok",
            "env": config.app_env,
            "tesseract_configured": str(bool(config.tesseract_cmd)).lower(),
            "gliner_loaded": str(runtime_gliner.is_loaded).lower(),
        }

    @app.get("/", response_class=HTMLResponse)
    def upload_form(request: Request) -> str:
        _verify_host_and_origin(request)
        return _UI_HTML_PATH.read_text(encoding="utf-8")

    @app.post(
        "/extract",
        response_model=ExtractionResponse,
        dependencies=[Depends(_verify_host_and_origin)],
    )
    async def extract_endpoint(file: UploadFile = File(...)) -> ExtractionResponse:
        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported content type: {file.content_type}",
            )

        try:
            payload = await file.read()
        finally:
            await file.close()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(payload) > config.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds max size of {config.max_upload_bytes} bytes.",
            )

        result = extract_from_bytes(payload, config=config)
        if result.status == "invalid_image":
            raise HTTPException(status_code=422, detail=result.error or "Invalid image.")

        data = result.to_dict()
        return ExtractionResponse(
            filename=file.filename or "uploaded_image",
            status=str(data["status"]),
            needs_manual_review=bool(data["needs_manual_review"]),
            review_reasons=list(data["review_reasons"]),
            fields={k: FieldResponse(**v) for k, v in data["fields"].items()},
            quality=QualityResponse(**data["quality"]) if data["quality"] else None,
            warnings=list(data["warnings"]),
            error=data["error"],
        )

    @app.post(
        "/extract-document",
        response_model=DocumentExtractionResponse,
        dependencies=[Depends(_verify_local_request)],
    )
    async def extract_document_endpoint(
        file: UploadFile = File(...),
    ) -> DocumentExtractionResponse:
        try:
            payload = await file.read()
        finally:
            await file.close()

        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(payload) > config.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds max size of {config.max_upload_bytes} bytes.",
            )
        try:
            validate_upload_format(file.filename, file.content_type, payload)
        except UploadFormatError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        result = extract_document_from_bytes(
            payload,
            filename=file.filename or "uploaded_document",
            config=config,
            gliner_manager=runtime_gliner,
            rapidocr_manager=runtime_rapidocr,
        )
        if result.status in ("invalid_image", "invalid_pdf"):
            raise HTTPException(
                status_code=422,
                detail=result.error or "Invalid image or PDF document.",
            )

        data = result.to_dict()
        return DocumentExtractionResponse(
            filename=str(data["filename"]),
            status=str(data["status"]),
            document_type=str(data["document_type"]),
            classification_confidence=float(data["classification_confidence"]),
            classification_signals=list(data["classification_signals"]),
            extraction_method=str(data["extraction_method"]),
            needs_manual_review=bool(data["needs_manual_review"]),
            review_reasons=list(data["review_reasons"]),
            gliner_status=str(data["gliner_status"]),
            gliner_error=data["gliner_error"],
            fields={k: DocumentFieldResponse(**v) for k, v in data["fields"].items()},
            quality=QualityResponse(**data["quality"]) if data["quality"] else None,
            warnings=list(data["warnings"]),
            error=data["error"],
            input_format=str(data.get("input_format", "image")),
            page_count=int(data.get("page_count", 1)),
            pages_processed=int(data.get("pages_processed", 1)),
        )

    return app


app = create_app()

