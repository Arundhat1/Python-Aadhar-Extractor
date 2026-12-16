"""Independent, deterministic Aadhaar preprocessing variants for controlled A/B benchmarking."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from src.config import AppConfig, DEFAULT_CONFIG
from src.preprocessing.image_processing import (
    ImageQualityMetrics,
    ImageValidationError,
    estimate_skew_angle,
    preprocess_for_full_ocr,
    rotate_image,
    validate_image_array,
)

PreprocessorFn = Callable[[np.ndarray, AppConfig], tuple[np.ndarray, ImageQualityMetrics]]

VARIANT_DESCRIPTIONS: dict[str, str] = {
    "A": "Existing production preprocessing (conditional upscale, deskew, denoise, CLAHE)",
    "B": "Resolution normalization / cubic upscaling (min side -> 900px, max scale 3.0x)",
    "C": "CLAHE local contrast enhancement (clipLimit=2.0, tileGridSize=8x8)",
    "D": "Edge-preserving denoising (bilateralFilter d=5, sigma=35)",
    "E": "Deskew correction only (Hough median angle >= 2.0 deg)",
    "F": "Adaptive Gaussian thresholding (blockSize=31, C=11)",
    "G1": "Combined 1: Variant B resolution (900px) + Variant A deskew & conditional denoise/CLAHE",
    "G2": "Combined 2: Variant B resolution (900px) + Variant E deskew + gentle bilateral denoise",
}


def _ensure_valid_bgr(bgr_img: np.ndarray, config: AppConfig) -> np.ndarray:
    """Validate input array and return a read-safe BGR copy without mutating caller input."""
    if bgr_img is None or not isinstance(bgr_img, np.ndarray):
        raise ImageValidationError("Input image must be a numpy ndarray.")
    if bgr_img.ndim == 2:
        validate_image_array(bgr_img, config=config)
        return cv2.cvtColor(bgr_img.copy(), cv2.COLOR_GRAY2BGR)
    if bgr_img.ndim != 3 or bgr_img.shape[2] not in (3, 4):
        raise ImageValidationError(f"Unsupported image array shape: {bgr_img.shape}.")
    validate_image_array(bgr_img, config=config)
    if bgr_img.shape[2] == 4:
        return cv2.cvtColor(bgr_img.copy(), cv2.COLOR_BGRA2BGR)
    return bgr_img.copy()


def _compute_metrics(
    img: np.ndarray,
    *,
    skew_angle: float = 0.0,
    config: AppConfig = DEFAULT_CONFIG,
) -> ImageQualityMetrics:
    lap_var = float(cv2.Laplacian(img, cv2.CV_64F).var())
    mean_bright = float(np.mean(img))
    contrast_std = float(np.std(img))
    return ImageQualityMetrics(
        width=int(img.shape[1]),
        height=int(img.shape[0]),
        laplacian_variance=round(lap_var, 2),
        mean_brightness=round(mean_bright, 2),
        contrast_std=round(contrast_std, 2),
        skew_angle_deg=round(float(skew_angle), 2),
        is_low_sharpness=lap_var < config.min_blur_variance,
    )


def preprocess_variant_a(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Variant A: Existing production preprocessing (baseline)."""
    safe_bgr = _ensure_valid_bgr(bgr_img, config)
    return preprocess_for_full_ocr(safe_bgr, config=config)


def preprocess_variant_b(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Variant B: Deterministic resolution normalization / cubic upscaling only."""
    safe_bgr = _ensure_valid_bgr(bgr_img, config)
    gray = cv2.cvtColor(safe_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    max_dim = max(h, w)
    if min_dim < 900 and max_dim > 0:
        scale = min(3.0, 900.0 / float(min_dim), 2800.0 / float(max_dim))
        if scale > 1.05:
            gray = cv2.resize(
                gray,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
    return gray, _compute_metrics(gray, config=config)


def preprocess_variant_c(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Variant C: Unconditional CLAHE local contrast enhancement only."""
    safe_bgr = _ensure_valid_bgr(bgr_img, config)
    gray = cv2.cvtColor(safe_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced, _compute_metrics(enhanced, config=config)


def preprocess_variant_d(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Variant D: Non-destructive edge-preserving bilateral denoising only."""
    safe_bgr = _ensure_valid_bgr(bgr_img, config)
    gray = cv2.cvtColor(safe_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    return denoised, _compute_metrics(denoised, config=config)


def preprocess_variant_e(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Variant E: Deterministic Hough skew estimation and rotation correction only."""
    safe_bgr = _ensure_valid_bgr(bgr_img, config)
    gray = cv2.cvtColor(safe_bgr, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew_angle(gray)
    if 2.0 <= abs(angle) <= 22.0:
        gray = rotate_image(gray, angle)
    return gray, _compute_metrics(gray, skew_angle=angle, config=config)


def preprocess_variant_f(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Variant F: Adaptive Gaussian thresholding only."""
    safe_bgr = _ensure_valid_bgr(bgr_img, config)
    gray = cv2.cvtColor(safe_bgr, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return thresh, _compute_metrics(thresh, config=config)


def preprocess_variant_g1(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Combined 1: B resolution normalization (900px) + A deskew and conditional denoise/CLAHE."""
    gray, _ = preprocess_variant_b(bgr_img, config=config)

    skew_angle = estimate_skew_angle(gray)
    if 2.0 <= abs(skew_angle) <= 22.0:
        gray = rotate_image(gray, skew_angle)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_bright = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    denoised = gray
    if lap_var > 4000.0:
        denoised = cv2.medianBlur(gray, 3)
    elif lap_var > 1800.0:
        denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=40, sigmaSpace=40)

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
        skew_angle_deg=round(float(skew_angle), 2),
        is_low_sharpness=lap_var < config.min_blur_variance,
    )
    return enhanced, metrics


def preprocess_variant_g2(
    bgr_img: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Combined 2: B resolution (900px) + E deskew + gentle bilateral denoise after upscaling."""
    gray, _ = preprocess_variant_b(bgr_img, config=config)
    skew_angle = estimate_skew_angle(gray)
    if 2.0 <= abs(skew_angle) <= 22.0:
        gray = rotate_image(gray, skew_angle)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=30, sigmaSpace=30)
    return denoised, _compute_metrics(denoised, skew_angle=skew_angle, config=config)


VARIANT_REGISTRY: dict[str, PreprocessorFn] = {
    "A": preprocess_variant_a,
    "B": preprocess_variant_b,
    "C": preprocess_variant_c,
    "D": preprocess_variant_d,
    "E": preprocess_variant_e,
    "F": preprocess_variant_f,
    "G1": preprocess_variant_g1,
    "G2": preprocess_variant_g2,
}


def available_variants() -> tuple[str, ...]:
    return tuple(VARIANT_REGISTRY.keys())


def preprocess_with_variant(
    bgr_img: np.ndarray,
    variant: str = "A",
    config: AppConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ImageQualityMetrics]:
    """Run a named independent preprocessing variant without modifying the input array."""
    key = variant.strip().upper()
    fn = VARIANT_REGISTRY.get(key)
    if fn is None:
        raise ValueError(f"Unknown preprocessing variant '{variant}'. Available: {available_variants()}")
    return fn(bgr_img, config)
