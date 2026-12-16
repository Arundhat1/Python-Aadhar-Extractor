"""Privacy-first single-page PDF validation, text-layer extraction, and bounded rasterization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from typing import Iterator

import cv2
import numpy as np
import pypdf
import pypdfium2 as pdfium
from pypdf.errors import PdfReadError

from src.config import AppConfig, DEFAULT_CONFIG
from src.preprocessing.image_processing import ImageValidationError, validate_image_array

_PDF_SIGNATURE_PREFIX = b"%PDF-"
MAX_MULTIPAGE_PDF_PAGES = 20


class PdfValidationError(ValueError):
    """Raised when a PDF is corrupt, encrypted, zero-page, or fails rendering limits."""


@dataclass(frozen=True)
class PdfPage1Result:
    """Result of inspecting a PDF upload and preparing page 1 for downstream extraction."""

    page_count: int
    pages_processed: int
    mode: str  # pdf_text | pdf_image
    raw_text: str
    normalized_lines: tuple[str, ...]
    bgr_image: np.ndarray | None
    rendered_width: int | None
    rendered_height: int | None


@dataclass(frozen=True)
class PdfPageResult:
    """Per-page streaming result preserving 1-based page number and partial failure status."""

    page_number: int
    page_count: int
    mode: str  # pdf_text | pdf_image | empty | failed
    raw_text: str
    normalized_lines: tuple[str, ...]
    bgr_image: np.ndarray | None
    rendered_width: int | None
    rendered_height: int | None
    error: str | None = None


def is_pdf_signature(payload: bytes) -> bool:
    """Return True when payload begins with a valid %PDF- magic signature."""
    if not payload:
        return False
    head = payload[:1024].lstrip(b"\xef\xbb\xbf \t\r\n\x00")
    return head.startswith(_PDF_SIGNATURE_PREFIX)


def _normalize_pdf_lines(raw_text: str) -> tuple[str, ...]:
    lines: list[str] = []
    for raw in raw_text.splitlines():
        cleaned = re.sub(r"[ \t\r\f\v]+", " ", raw.replace("\xa0", " ")).strip()
        if cleaned:
            lines.append(cleaned)
    return tuple(lines)


def _has_meaningful_text_layer(lines: tuple[str, ...], has_embedded_images: bool) -> bool:
    if not lines:
        return False
    joined = " ".join(lines)
    alnum_count = sum(ch.isalnum() for ch in joined)
    nonspace_count = sum(not ch.isspace() for ch in joined)
    if has_embedded_images:
        # Image-backed scans with small header/footer banners must still go through OCR.
        return len(lines) >= 4 and alnum_count >= 70
    return alnum_count >= 12 and nonspace_count >= 20


def _rasterize_pdfium_page(
    pdf_doc,
    page_index: int,
    *,
    config: AppConfig,
    render_dpi: int,
    max_render_dim: int,
) -> np.ndarray:
    """Rasterize one 0-based page from an open PdfDocument with bounded dimensions."""
    page_num = page_index + 1
    page = None
    bitmap = None
    try:
        page = pdf_doc[page_index]
        w_pt, h_pt = page.get_size()
        if w_pt <= 0 or h_pt <= 0:
            raise PdfValidationError(f"PDF page {page_num} has invalid dimensions.")

        scale = float(render_dpi) / 72.0
        est_max = max(float(w_pt) * scale, float(h_pt) * scale)
        if est_max > float(max_render_dim):
            scale = float(max_render_dim) / max(float(w_pt), float(h_pt))
        if scale <= 0:
            raise PdfValidationError(f"PDF page {page_num} computed non-positive render scale.")

        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil().convert("RGB")
        rgb = np.asarray(pil_img, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except PdfValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PdfValidationError(f"Failed to rasterize PDF page {page_num}: {type(exc).__name__}") from exc
    finally:
        if bitmap is not None:
            try:
                bitmap.close()
            except Exception:  # noqa: BLE001
                pass
        if page is not None:
            try:
                page.close()
            except Exception:  # noqa: BLE001
                pass

    try:
        validate_image_array(bgr, config=config)
    except ImageValidationError as exc:
        raise PdfValidationError(f"Rendered PDF page {page_num} is unusable: {exc}") from exc
    return bgr


def _rasterize_page1_bgr(
    payload: bytes,
    *,
    config: AppConfig,
    render_dpi: int,
    max_render_dim: int,
) -> np.ndarray:
    pdf_doc = None
    try:
        try:
            pdf_doc = pdfium.PdfDocument(payload)
        except Exception as exc:  # noqa: BLE001 - wrap pypdfium2 native errors safely
            raise PdfValidationError(f"Failed to open PDF for page rasterization: {type(exc).__name__}") from exc

        if len(pdf_doc) == 0:
            raise PdfValidationError("PDF contains zero pages.")
        return _rasterize_pdfium_page(
            pdf_doc, 0, config=config, render_dpi=render_dpi, max_render_dim=max_render_dim
        )
    finally:
        if pdf_doc is not None:
            try:
                pdf_doc.close()
            except Exception:  # noqa: BLE001
                pass


def open_validated_pdf_reader(
    payload: bytes,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[pypdf.PdfReader, int]:
    """Validate PDF bytes and return (PdfReader, page_count) without rendering pages."""
    if not payload:
        raise PdfValidationError("Uploaded PDF payload is empty.")
    if len(payload) > config.max_upload_bytes:
        raise PdfValidationError(
            f"PDF size ({len(payload)} bytes) exceeds limit ({config.max_upload_bytes} bytes)."
        )
    if not is_pdf_signature(payload):
        raise PdfValidationError("Invalid PDF file: missing %PDF- header signature.")

    try:
        reader = pypdf.PdfReader(BytesIO(payload), strict=False)
    except (PdfReadError, Exception) as exc:  # noqa: BLE001
        raise PdfValidationError(f"Malformed or corrupt PDF file: {type(exc).__name__}") from exc

    if getattr(reader, "is_encrypted", False):
        raise PdfValidationError("Encrypted or password-protected PDFs are not supported.")

    try:
        page_count = len(reader.pages)
    except (PdfReadError, Exception) as exc:  # noqa: BLE001
        raise PdfValidationError(f"Unable to read PDF page catalog: {type(exc).__name__}") from exc

    if page_count <= 0:
        raise PdfValidationError("PDF contains zero pages.")
    return reader, page_count


def iter_pdf_pages(
    payload: bytes,
    config: AppConfig = DEFAULT_CONFIG,
    *,
    max_pages: int = MAX_MULTIPAGE_PDF_PAGES,
    render_dpi: int = 200,
    max_render_dim: int = 3600,
) -> Iterator[PdfPageResult]:
    """Stream PDF pages 1..min(page_count, max_pages) one at a time with per-page error isolation."""
    reader, page_count = open_validated_pdf_reader(payload, config=config)
    limit = min(page_count, max(1, int(max_pages)))
    pdf_doc = None

    try:
        for page_index in range(limit):
            page_num = page_index + 1
            raw_text = ""
            has_images = False
            text_err: str | None = None

            try:
                page_obj = reader.pages[page_index]
                raw_text = page_obj.extract_text() or ""
                try:
                    has_images = len(page_obj.images) > 0
                except Exception:  # noqa: BLE001
                    has_images = False
            except (PdfReadError, Exception) as exc:  # noqa: BLE001
                text_err = f"{type(exc).__name__}: {exc}"

            norm_lines = _normalize_pdf_lines(raw_text)
            if text_err is None and _has_meaningful_text_layer(norm_lines, has_embedded_images=has_images):
                yield PdfPageResult(
                    page_number=page_num,
                    page_count=page_count,
                    mode="pdf_text",
                    raw_text="\n".join(norm_lines),
                    normalized_lines=norm_lines,
                    bgr_image=None,
                    rendered_width=None,
                    rendered_height=None,
                )
                continue

            # No usable text layer (or text extraction failed); attempt single-page rasterization.
            try:
                if text_err is None:
                    mb = getattr(page_obj, "mediabox", None)
                    if mb is not None and (float(mb.width) <= 0 or float(mb.height) <= 0):
                        raise PdfValidationError(
                            f"PDF page {page_num} has invalid dimensions ({float(mb.width):g}x{float(mb.height):g})."
                        )
                if pdf_doc is None:
                    pdf_doc = pdfium.PdfDocument(payload)
                if len(pdf_doc) <= page_index:
                    raise PdfValidationError(f"PDF page {page_num} missing during rasterization.")
                bgr = _rasterize_pdfium_page(
                    pdf_doc,
                    page_index,
                    config=config,
                    render_dpi=render_dpi,
                    max_render_dim=max_render_dim,
                )
                h, w = bgr.shape[:2]
                yield PdfPageResult(
                    page_number=page_num,
                    page_count=page_count,
                    mode="pdf_image",
                    raw_text="",
                    normalized_lines=(),
                    bgr_image=bgr,
                    rendered_width=int(w),
                    rendered_height=int(h),
                )
            except PdfValidationError as exc:
                msg = str(exc)
                # Empty whitespace page (valid dimensions, no text, no images, blank white bitmap) -> empty.
                if (
                    text_err is None
                    and not norm_lines
                    and not has_images
                    and "blank or uniform" in msg.lower()
                ):
                    yield PdfPageResult(
                        page_number=page_num,
                        page_count=page_count,
                        mode="empty",
                        raw_text="",
                        normalized_lines=(),
                        bgr_image=None,
                        rendered_width=None,
                        rendered_height=None,
                        error=msg,
                    )
                else:
                    combined_err = msg if text_err is None else f"text={text_err}; render={msg}"
                    yield PdfPageResult(
                        page_number=page_num,
                        page_count=page_count,
                        mode="failed",
                        raw_text="",
                        normalized_lines=(),
                        bgr_image=None,
                        rendered_width=None,
                        rendered_height=None,
                        error=combined_err,
                    )
            except Exception as exc:  # noqa: BLE001
                yield PdfPageResult(
                    page_number=page_num,
                    page_count=page_count,
                    mode="failed",
                    raw_text="",
                    normalized_lines=(),
                    bgr_image=None,
                    rendered_width=None,
                    rendered_height=None,
                    error=f"Page {page_num} rasterization error: {type(exc).__name__}",
                )
    finally:
        if pdf_doc is not None:
            try:
                pdf_doc.close()
            except Exception:  # noqa: BLE001
                pass


def inspect_and_extract_pdf_page1(
    payload: bytes,
    config: AppConfig = DEFAULT_CONFIG,
    *,
    render_dpi: int = 200,
    max_render_dim: int = 3600,
) -> PdfPage1Result:
    """Validate PDF bytes locally and return page 1 text layer or bounded BGR raster."""
    reader, page_count = open_validated_pdf_reader(payload, config=config)

    try:
        page1 = reader.pages[0]
        raw_text = page1.extract_text() or ""
        try:
            has_images = len(page1.images) > 0
        except Exception:  # noqa: BLE001
            has_images = False
    except (PdfReadError, Exception) as exc:  # noqa: BLE001
        raise PdfValidationError(f"Unable to read PDF page 1: {type(exc).__name__}") from exc

    norm_lines = _normalize_pdf_lines(raw_text)
    if _has_meaningful_text_layer(norm_lines, has_embedded_images=has_images):
        return PdfPage1Result(
            page_count=page_count,
            pages_processed=1,
            mode="pdf_text",
            raw_text="\n".join(norm_lines),
            normalized_lines=norm_lines,
            bgr_image=None,
            rendered_width=None,
            rendered_height=None,
        )

    bgr = _rasterize_page1_bgr(
        payload,
        config=config,
        render_dpi=render_dpi,
        max_render_dim=max_render_dim,
    )
    h, w = bgr.shape[:2]
    return PdfPage1Result(
        page_count=page_count,
        pages_processed=1,
        mode="pdf_image",
        raw_text="",
        normalized_lines=(),
        bgr_image=bgr,
        rendered_width=int(w),
        rendered_height=int(h),
    )
