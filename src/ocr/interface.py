"""Unified OCR engine interface allowing interchangeable OCR backends."""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable

import numpy as np

from src.config import AppConfig, DEFAULT_CONFIG
from src.ocr.tesseract_engine import (
    OcrLine,
    OcrToken,
    run_digit_ocr as tesseract_run_digit_ocr,
    run_full_ocr as tesseract_run_full_ocr,
)


@runtime_checkable
class OcrEngine(Protocol):
    """Protocol implemented by both production Tesseract and experimental OCR adapters."""

    name: str
    confidence_scale: str

    def load(self) -> float:
        """Eagerly initialize underlying OCR resources and return load time in seconds."""
        ...

    def run_full_ocr(
        self, image: np.ndarray, psm: int = 3
    ) -> tuple[list[OcrLine], list[OcrToken]]:
        """Run layout/line OCR and return reading-order lines and tokens."""
        ...

    def run_digit_ocr(self, crop: np.ndarray, psm: int = 7) -> tuple[str, float]:
        """Run digit-focused OCR on a preprocessed crop and return (digits, conf_0_100)."""
        ...


class TesseractOcrAdapter:
    """Adapter wrapping the existing Tesseract OCR implementation unchanged."""

    name: str = "tesseract"
    confidence_scale: str = "0-100"

    def __init__(self, config: AppConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.last_raw_confidences: list[float] = []
        self.last_error: str | None = None

    def load(self) -> float:
        t0 = time.perf_counter()
        # Tesseract runs as an external CLI process per invocation; no in-process weights.
        return time.perf_counter() - t0

    def run_full_ocr(
        self, image: np.ndarray, psm: int = 3
    ) -> tuple[list[OcrLine], list[OcrToken]]:
        self.last_error = None
        if image is None or getattr(image, "size", 0) == 0:
            self.last_raw_confidences = []
            self.last_error = "empty_image"
            return [], []
        try:
            lines, tokens = tesseract_run_full_ocr(image, config=self.config, psm=psm)
            self.last_raw_confidences = [ln.mean_conf for ln in lines]
            return lines, tokens
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            self.last_raw_confidences = []
            self.last_error = type(exc).__name__
            return [], []

    def run_digit_ocr(self, crop: np.ndarray, psm: int = 7) -> tuple[str, float]:
        if crop is None or getattr(crop, "size", 0) == 0:
            return "", 0.0
        try:
            return tesseract_run_digit_ocr(crop, config=self.config, psm=psm)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            self.last_error = type(exc).__name__
            return "", 0.0
