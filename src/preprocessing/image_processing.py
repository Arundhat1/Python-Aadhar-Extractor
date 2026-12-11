"""Image loading, validation, quality assessment, deskewing, and OCR preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import AppConfig, DEFAULT_CONFIG


class ImageValidationError(ValueError):
    """Raised when an input image is missing, corrupted, or fails basic sanity checks."""


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Lightweight quality diagnostics computed prior to OCR."""

    width: int
    height: int
    laplacian_variance: float
    mean_brightness: float
    contrast_std: float
    skew_angle_deg: float
    is_low_sharpness: bool


def load_image_from_bytes(data: bytes, config: AppConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Decode raw image bytes with EXIF orientation normalization into a BGR numpy array."""
    if not data:
        raise ImageValidationError("Uploaded image payload is empty.")
    if len(data) > config.max_upload_bytes:
        raise ImageValidationError(
            f"Image size ({len(data)} bytes) exceeds limit ({config.max_upload_bytes} bytes)."
        )

    try:
        with Image.open(BytesIO(data)) as pil_img:
            pil_img.load()
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode not in ("RGB", "L"):
                pil_img = pil_img.convert("RGB")
            elif pil_img.mode == "L":
                pil_img = pil_img.convert("RGB")
            rgb = np.asarray(pil_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    validate_image_array(bgr, config=config)
    return bgr


def load_image_from_path(path: str | Path, config: AppConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Read an image file from disk and validate it."""
    img_path = Path(path)
    if not img_path.exists() or not img_path.is_file():
        raise ImageValidationError(f"Image file not found: {img_path}")
    return load_image_from_bytes(img_path.read_bytes(), config=config)


def validate_image_array(img: np.ndarray, config: AppConfig = DEFAULT_CONFIG) -> None:
    """Ensure image dimensions and pixel variance are viable for OCR."""
    if img is None or img.size == 0:
        raise ImageValidationError("Decoded image is empty.")
    h, w = img.shape[:2]
    if w < config.min_image_width or h < config.min_image_height:
        raise ImageValidationError(
            f"Image dimensions {w}x{h} below minimum {config.min_image_width}x{config.min_image_height}."
        )
    if float(np.std(img)) < 2.0:
        raise ImageValidationError("Image appears blank or uniform.")


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document skew in degrees in [-25, 25] from dominant line segments."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_line_len = max(40, gray.shape[1] // 10)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=min_line_len,
        maxLineGap=15,
    )
    if lines is None:
        return 0.0

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if -25.0 <= angle <= 25.0:
            angles.append(angle)

    if len(angles) < 3:
        return 0.0
    return float(np.median(angles))


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image around center to correct skew without clipping corners."""
    if abs(angle_deg) < 2.0:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    border_val = 245 if image.ndim == 2 else (245, 245, 245)
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def preprocess_for_full_ocr(
    bgr_img: np.ndarray, config: AppConfig = DEFAULT_CONFIG
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Prepare a deskewed, contrast-normalized grayscale image for full-card LSTM OCR."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # Upscale low-resolution images so small text reaches OCR-friendly pixel heights.
    if min(h, w) < 600:
        scale = min(2.5, 650.0 / float(min(h, w)))
        gray = cv2.resize(
            gray,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )

    skew_angle = estimate_skew_angle(gray)
    if 2.0 <= abs(skew_angle) <= 22.0:
        gray = rotate_image(gray, skew_angle)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_bright = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # Denoise high-noise images before contrast enhancement to avoid amplifying speckles.
    denoised = gray
    if lap_var > 4000.0:
        denoised = cv2.medianBlur(gray, 3)
    elif lap_var > 1800.0:
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)

    # Apply CLAHE only when contrast is subdued or brightness is uneven, preserving clean scans.
    if contrast_std < 55.0 or mean_bright < 130.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
    else:
        enhanced = denoised

    metrics = ImageQualityMetrics(
        width=int(enhanced.shape[1]),
        height=int(enhanced.shape[0]),
        laplacian_variance=round(lap_var, 2),
        mean_brightness=round(mean_bright, 2),
        contrast_std=round(contrast_std, 2),
        skew_angle_deg=round(skew_angle, 2),
        is_low_sharpness=lap_var < config.min_blur_variance,
    )
    return enhanced, metrics


def preprocess_for_digits(img: np.ndarray) -> np.ndarray:
    """Preprocess an ID crop for digit OCR, upscaling based on text height rather than max dim."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    h, w = gray.shape[:2]
    if h < 80:
        scale = 3 if h < 40 else 2
        gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure dark foreground digits on white background for Tesseract.
    if float(np.mean(thresh)) < 127.0:
        thresh = cv2.bitwise_not(thresh)
    return thresh
