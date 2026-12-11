"""Preprocessing variants. Nothing here is assumed to help: the pipeline tries several
and votes; tools/ experiments should decide which to keep."""
import cv2
import numpy as np

from .config import DIGIT_TARGET_HEIGHT, MIN_WORKING_WIDTH


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def upscale_to_width(img, min_width: int = MIN_WORKING_WIDTH):
    """Upscale whole image if narrow (based on width, not max(h,w))."""
    h, w = img.shape[:2]
    if w >= min_width:
        return img
    s = min_width / w
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)


def upscale_crop(gray, target_h: int = DIGIT_TARGET_HEIGHT, max_scale: float = 4.0):
    """Scale by height so short-but-wide crops are also enlarged."""
    h = gray.shape[0]
    s = min(max(target_h / max(h, 1), 1.0), max_scale)
    if s == 1.0:
        return gray
    return cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def _border(img, px: int = 12):
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_CONSTANT, value=255)


def v_gray(g):
    return g


def v_clahe(g):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def v_otsu(g):
    g = cv2.GaussianBlur(g, (3, 3), 0)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def v_adaptive(g):
    # large block, mild constant, NO morphological opening (it erodes thin strokes)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 10)


DIGIT_VARIANTS = {"gray": v_gray, "clahe": v_clahe, "otsu": v_otsu, "adaptive": v_adaptive}


def digit_variants(crop_bgr_or_gray) -> dict:
    """Return {name: preprocessed image} for digit re-OCR."""
    g = upscale_crop(to_gray(crop_bgr_or_gray))
    return {name: _border(fn(g)) for name, fn in DIGIT_VARIANTS.items()}
