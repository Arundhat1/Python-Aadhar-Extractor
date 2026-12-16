"""Tesseract OCR wrapper with proper (block, paragraph, line) token grouping."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pytesseract
from pytesseract import Output

from src.config import AppConfig, DEFAULT_CONFIG


@dataclass(frozen=True)
class OcrToken:
    """Single recognized word token with geometry and Tesseract confidence."""

    text: str
    conf: float
    left: int
    top: int
    width: int
    height: int
    block_num: int
    par_num: int
    line_num: int
    word_num: int


@dataclass(frozen=True)
class OcrLine:
    """Tokens grouped by (block_num, par_num, line_num) to prevent cross-block merging."""

    text: str
    mean_conf: float
    bbox: tuple[int, int, int, int]
    tokens: tuple[OcrToken, ...]
    block_num: int
    par_num: int
    line_num: int


@dataclass(frozen=True)
class OcrBlock:
    """Ordered OCR block preserving Tesseract block boundaries and geometry."""

    block_num: int
    bbox: tuple[int, int, int, int]
    lines: tuple[OcrLine, ...]
    mean_conf: float
    text: str


@dataclass(frozen=True)
class OcrDocument:
    """Full structured OCR output preserving image bounds, blocks, lines, and tokens."""

    lines: list[OcrLine]
    tokens: list[OcrToken]
    blocks: list[OcrBlock]
    image_width: int
    image_height: int


def configure_pytesseract(config: AppConfig = DEFAULT_CONFIG) -> None:
    """Configure pytesseract binary path if resolved outside system PATH."""
    if config.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd


def _parse_conf(raw_conf: object) -> float:
    try:
        val = float(raw_conf)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1.0
    return val if val >= 0.0 else -1.0


def _clean_token(text: object) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _build_line(tokens: tuple[OcrToken, ...], block_num: int, par_num: int, line_num: int) -> OcrLine:
    joined = " ".join(t.text for t in tokens)
    valid_confs = [t.conf for t in tokens if t.conf >= 0.0]
    mean_conf = sum(valid_confs) / len(valid_confs) if valid_confs else 0.0
    x1 = min(t.left for t in tokens)
    y1 = min(t.top for t in tokens)
    x2 = max(t.left + t.width for t in tokens)
    y2 = max(t.top + t.height for t in tokens)
    return OcrLine(
        text=joined,
        mean_conf=round(mean_conf, 2),
        bbox=(x1, y1, x2, y2),
        tokens=tokens,
        block_num=block_num,
        par_num=par_num,
        line_num=line_num,
    )


def run_structured_ocr(
    image: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
    psm: int = 3,
) -> OcrDocument:
    """Run Tesseract image_to_data and preserve word/line/block geometry."""
    configure_pytesseract(config)
    tess_cfg = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(
        image,
        lang=config.tesseract_lang,
        config=tess_cfg,
        output_type=Output.DICT,
    )

    tokens: list[OcrToken] = []
    line_buckets: dict[tuple[int, int, int], list[OcrToken]] = {}

    n = len(data.get("text", []))
    for i in range(n):
        txt = _clean_token(data["text"][i])
        if not txt:
            continue
        token = OcrToken(
            text=txt,
            conf=_parse_conf(data["conf"][i]),
            left=int(data["left"][i]),
            top=int(data["top"][i]),
            width=int(data["width"][i]),
            height=int(data["height"][i]),
            block_num=int(data["block_num"][i]),
            par_num=int(data["par_num"][i]),
            line_num=int(data["line_num"][i]),
            word_num=int(data["word_num"][i]),
        )
        tokens.append(token)
        key = (token.block_num, token.par_num, token.line_num)
        line_buckets.setdefault(key, []).append(token)

    lines: list[OcrLine] = []
    block_buckets: dict[int, list[OcrLine]] = {}
    for key, grp in line_buckets.items():
        grp_sorted = tuple(sorted(grp, key=lambda t: (t.left, t.word_num)))
        ocr_line = _build_line(grp_sorted, key[0], key[1], key[2])
        lines.append(ocr_line)
        block_buckets.setdefault(key[0], []).append(ocr_line)

    # Default top-to-bottom, left-to-right ordering for backward compatibility.
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))

    blocks: list[OcrBlock] = []
    for block_num, b_lines in block_buckets.items():
        b_sorted = tuple(sorted(b_lines, key=lambda ln: (ln.bbox[1], ln.bbox[0])))
        bx1 = min(ln.bbox[0] for ln in b_sorted)
        by1 = min(ln.bbox[1] for ln in b_sorted)
        bx2 = max(ln.bbox[2] for ln in b_sorted)
        by2 = max(ln.bbox[3] for ln in b_sorted)
        confs = [ln.mean_conf for ln in b_sorted if ln.mean_conf > 0.0]
        b_conf = round(sum(confs) / len(confs), 2) if confs else 0.0
        blocks.append(
            OcrBlock(
                block_num=block_num,
                bbox=(bx1, by1, bx2, by2),
                lines=b_sorted,
                mean_conf=b_conf,
                text="\n".join(ln.text for ln in b_sorted),
            )
        )
    blocks.sort(key=lambda blk: (blk.bbox[1], blk.bbox[0]))

    img_h, img_w = image.shape[:2]
    return OcrDocument(
        lines=lines,
        tokens=tokens,
        blocks=blocks,
        image_width=int(img_w),
        image_height=int(img_h),
    )


def run_full_ocr(
    image: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
    psm: int = 3,
) -> tuple[list[OcrLine], list[OcrToken]]:
    """Run Tesseract word-level OCR and group tokens into reading-order lines."""
    doc = run_structured_ocr(image, config=config, psm=psm)
    return doc.lines, doc.tokens


def run_digit_ocr(
    crop: np.ndarray,
    config: AppConfig = DEFAULT_CONFIG,
    psm: int = 7,
) -> tuple[str, float]:
    """Run digit-whitelisted Tesseract OCR on a preprocessed crop."""
    configure_pytesseract(config)
    tess_cfg = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789"
    data = pytesseract.image_to_data(
        crop,
        lang=config.tesseract_lang,
        config=tess_cfg,
        output_type=Output.DICT,
    )

    digits_parts: list[str] = []
    confs: list[float] = []
    for i, raw in enumerate(data.get("text", [])):
        txt = _clean_token(raw)
        if txt and re.fullmatch(r"\d+", txt):
            digits_parts.append(txt)
            c = _parse_conf(data["conf"][i])
            if c >= 0.0:
                confs.append(c)

    if digits_parts:
        mean_conf = sum(confs) / len(confs) if confs else 0.0
        return "".join(digits_parts), round(mean_conf, 2)

    raw_text = pytesseract.image_to_string(crop, lang=config.tesseract_lang, config=tess_cfg)
    digits = re.sub(r"\D", "", raw_text)
    return digits, 0.0
