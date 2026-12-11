"""Experimental RapidOCR (PP-OCRv5 ONNX) adapter with explicit checkpoint configuration."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.ocr.tesseract_engine import OcrLine, OcrToken

# Explicit RapidOCR 3.x PP-OCRv5 ONNX checkpoint mapping (Apache-2.0).
# Reference: rapidocr/default_models.yaml (rapidocr==3.10.1)
PPOCRV5_DET_CHECKPOINTS = {
    "mobile": "ch_PP-OCRv5_det_mobile.onnx",
    "server": "ch_PP-OCRv5_det_server.onnx",
}

PPOCRV5_CLS_CHECKPOINTS = {
    "mobile": "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
    "server": "ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx",
}

# Recognition language -> (RapidOCR LangRec value, PP-OCRv5 ONNX model filename)
PPOCRV5_REC_MODELS: dict[str, tuple[str, str]] = {
    "en": ("en", "en_PP-OCRv5_rec_mobile.onnx"),
    # Devanagari covers Hindi, Marathi, Sanskrit, Nepali, Konkani, Bhojpuri, etc.
    "devanagari": ("devanagari", "devanagari_PP-OCRv5_rec_mobile.onnx"),
    "ta": ("ta", "ta_PP-OCRv5_rec_mobile.onnx"),
    "te": ("te", "te_PP-OCRv5_rec_mobile.onnx"),
    "latin": ("latin", "latin_PP-OCRv5_rec_mobile.onnx"),
}


@dataclass(frozen=True)
class RapidOcrConfig:
    """Explicit PP-OCRv5 ONNX configuration for experimental RapidOCR inference."""

    rec_lang: str = "en"
    det_model_type: str = "mobile"
    cls_model_type: str = "mobile"
    use_cls: bool = True
    text_score: float = 0.25
    box_thresh: float = 0.45
    use_cuda: bool = False
    log_level: str = "error"


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _poly_to_bbox(poly: Any) -> tuple[int, int, int, int]:
    pts = np.asarray(poly, dtype=np.float32)
    xs = pts[:, 0]
    ys = pts[:, 1]
    return (
        int(round(float(xs.min()))),
        int(round(float(ys.min()))),
        int(round(float(xs.max()))),
        int(round(float(ys.max()))),
    )


def _sort_reading_order(items: list[tuple[tuple[int, int, int, int], str, float]]) -> list[tuple[tuple[int, int, int, int], str, float]]:
    """Cluster lines into visual rows by vertical overlap/center, then sort left-to-right."""
    if not items:
        return []
    heights = [max(1, b[3] - b[1]) for b, _, _ in items]
    med_h = float(np.median(heights))
    row_tol = max(6.0, 0.55 * med_h)

    by_y = sorted(items, key=lambda it: ((it[0][1] + it[0][3]) * 0.5, it[0][0]))
    rows: list[list[tuple[tuple[int, int, int, int], str, float]]] = []
    row_centers: list[float] = []

    for item in by_y:
        cy = (item[0][1] + item[0][3]) * 0.5
        if rows and abs(cy - row_centers[-1]) <= row_tol:
            rows[-1].append(item)
            row_centers[-1] = sum((r[0][1] + r[0][3]) * 0.5 for r in rows[-1]) / len(rows[-1])
        else:
            rows.append([item])
            row_centers.append(cy)

    ordered: list[tuple[tuple[int, int, int, int], str, float]] = []
    for row in rows:
        row.sort(key=lambda it: it[0][0])
        ordered.extend(row)
    return ordered


def _split_line_tokens(
    line_text: str,
    bbox: tuple[int, int, int, int],
    conf_100: float,
    block_idx: int,
) -> tuple[OcrToken, ...]:
    words = [w for w in re.sub(r"\s+", " ", line_text).strip().split(" ") if w]
    if not words:
        return ()
    x1, y1, x2, y2 = bbox
    total_w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    total_chars = max(1, sum(len(w) for w in words))
    tokens: list[OcrToken] = []
    cursor_x = float(x1)

    for w_idx, word in enumerate(words, start=1):
        frac = len(word) / total_chars
        w_px = max(1, int(round(total_w * frac)))
        left = int(round(cursor_x))
        tokens.append(
            OcrToken(
                text=word,
                conf=conf_100,
                left=left,
                top=y1,
                width=w_px,
                height=h,
                block_num=block_idx,
                par_num=1,
                line_num=1,
                word_num=w_idx,
            )
        )
        cursor_x += total_w * frac
    return tuple(tokens)


class RapidOcrAdapter:
    """Experimental RapidOCR (PP-OCRv5 ONNX) adapter implementing OcrEngine."""

    confidence_scale: str = "0-100 (normalized from RapidOCR 0.0-1.0)"

    def __init__(self, config: RapidOcrConfig | None = None) -> None:
        self.config = config or RapidOcrConfig()
        if self.config.rec_lang not in PPOCRV5_REC_MODELS:
            supported = ", ".join(sorted(PPOCRV5_REC_MODELS))
            raise ValueError(f"Unsupported PP-OCRv5 rec_lang={self.config.rec_lang!r}; expected one of: {supported}")
        if self.config.det_model_type not in PPOCRV5_DET_CHECKPOINTS:
            raise ValueError(f"Unsupported det_model_type={self.config.det_model_type!r}")
        if self.config.cls_model_type not in PPOCRV5_CLS_CHECKPOINTS:
            raise ValueError(f"Unsupported cls_model_type={self.config.cls_model_type!r}")

        self.name = f"rapidocr_ppocrv5_{self.config.rec_lang}"
        self._engine: Any = None
        self.load_time_sec: float | None = None
        self.last_raw_confidences: list[float] = []
        self.last_elapse: Any = None
        self.last_error: str | None = None

    def model_metadata(self) -> dict[str, str]:
        _, rec_ckpt = PPOCRV5_REC_MODELS[self.config.rec_lang]
        return {
            "det_checkpoint": PPOCRV5_DET_CHECKPOINTS[self.config.det_model_type],
            "cls_checkpoint": PPOCRV5_CLS_CHECKPOINTS[self.config.cls_model_type],
            "rec_checkpoint": rec_ckpt,
            "ocr_version": "PP-OCRv5",
            "inference_backend": "onnxruntime",
            "license": "Apache-2.0",
        }

    def _build_params(self) -> dict[str, Any]:
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion

        lang_rec_str, _ = PPOCRV5_REC_MODELS[self.config.rec_lang]
        lang_rec_enum = LangRec(lang_rec_str)
        det_type = ModelType.SERVER if self.config.det_model_type == "server" else ModelType.MOBILE
        cls_type = ModelType.SERVER if self.config.cls_model_type == "server" else ModelType.MOBILE

        return {
            "Global.text_score": self.config.text_score,
            "Global.use_det": True,
            "Global.use_cls": self.config.use_cls,
            "Global.use_rec": True,
            "Global.log_level": self.config.log_level,
            "EngineConfig.onnxruntime.use_cuda": self.config.use_cuda,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.ocr_version": OCRVersion.PPOCRV5,
            "Det.lang_type": LangDet.MULTI,
            "Det.model_type": det_type,
            "Det.box_thresh": self.config.box_thresh,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Cls.ocr_version": OCRVersion.PPOCRV5,
            "Cls.model_type": cls_type,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.lang_type": lang_rec_enum,
            "Rec.model_type": ModelType.MOBILE,
        }

    def load(self) -> float:
        """Instantiate RapidOCR and force ONNX model sessions to initialize eagerly."""
        if self._engine is not None and self.load_time_sec is not None:
            return self.load_time_sec
        from rapidocr import RapidOCR

        t0 = time.perf_counter()
        self._engine = RapidOCR(params=self._build_params())
        # RapidOCR lazy-loads ONNX sessions on first inference; run tiny blank warmup.
        warmup = np.full((64, 160, 3), 255, dtype=np.uint8)
        self._engine(warmup)
        self.load_time_sec = time.perf_counter() - t0
        return self.load_time_sec

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            self.load()
        return self._engine

    def run_full_ocr(
        self, image: np.ndarray, psm: int = 3
    ) -> tuple[list[OcrLine], list[OcrToken]]:
        self.last_error = None
        self.last_raw_confidences = []
        self.last_elapse = None

        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            self.last_error = "empty_image"
            return [], []
        if image.ndim not in (2, 3):
            self.last_error = f"invalid_ndim_{image.ndim}"
            return [], []

        try:
            engine = self._ensure_engine()
            bgr = _ensure_bgr(image)
            # For sparse-text fallback (psm=11), use standard det+rec; RapidOCR handles sparse boxes natively.
            out = engine(bgr, use_det=True, use_cls=self.config.use_cls, use_rec=True)
            self.last_elapse = getattr(out, "elapse", None)
        except Exception as exc:
            self.last_error = type(exc).__name__
            return [], []

        txts = getattr(out, "txts", None) or ()
        scores = getattr(out, "scores", None) or ()
        boxes = getattr(out, "boxes", None)
        if boxes is None or len(txts) == 0:
            return [], []

        raw_items: list[tuple[tuple[int, int, int, int], str, float]] = []
        for poly, txt, score in zip(boxes, txts, scores):
            clean = re.sub(r"\s+", " ", str(txt)).strip()
            if not clean:
                continue
            bbox = _poly_to_bbox(poly)
            raw_items.append((bbox, clean, float(score)))

        ordered = _sort_reading_order(raw_items)
        lines: list[OcrLine] = []
        all_tokens: list[OcrToken] = []

        for idx, (bbox, clean, raw_score) in enumerate(ordered, start=1):
            self.last_raw_confidences.append(raw_score)
            conf_100 = round(max(0.0, min(1.0, raw_score)) * 100.0, 2)
            toks = _split_line_tokens(clean, bbox, conf_100, block_idx=idx)
            all_tokens.extend(toks)
            lines.append(
                OcrLine(
                    text=clean,
                    mean_conf=conf_100,
                    bbox=bbox,
                    tokens=toks,
                    block_num=idx,
                    par_num=1,
                    line_num=1,
                )
            )

        return lines, all_tokens

    def run_digit_ocr(self, crop: np.ndarray, psm: int = 7) -> tuple[str, float]:
        self.last_error = None
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            self.last_error = "empty_crop"
            return "", 0.0

        try:
            engine = self._ensure_engine()
            bgr = _ensure_bgr(crop)
            # Detection + recognition avoids squashing padded crops into fixed 320px width.
            out = engine(bgr, use_det=True, use_cls=False, use_rec=True)
        except Exception as exc:
            self.last_error = type(exc).__name__
            return "", 0.0

        txts = getattr(out, "txts", None) or ()
        scores = getattr(out, "scores", None) or ()
        boxes = getattr(out, "boxes", None)
        if boxes is None or len(txts) == 0:
            return "", 0.0

        items = [(_poly_to_bbox(poly), str(txt), float(score)) for poly, txt, score in zip(boxes, txts, scores)]
        ordered = _sort_reading_order(items)
        joined_digits = "".join(re.sub(r"\D", "", txt) for _, txt, _ in ordered)
        if not joined_digits:
            return "", 0.0
        digit_scores = [sc for _, txt, sc in ordered if re.search(r"\d", txt)]
        mean_conf = (sum(digit_scores) / len(digit_scores) * 100.0) if digit_scores else 0.0
        return joined_digits, round(mean_conf, 2)
