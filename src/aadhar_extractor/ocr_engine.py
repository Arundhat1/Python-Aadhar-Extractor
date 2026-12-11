"""OCR engine wrapper. Engines expose image_data() in Tesseract's dict format so a future
EasyOCR adapter can plug into layout.build_lines unchanged."""
import re
from typing import Protocol

import pytesseract
from pytesseract import Output

from . import config
from .layout import build_lines


class OCREngine(Protocol):
    def image_data(self, img) -> dict: ...
    def digits(self, img, psm: int = 7) -> tuple: ...


class TesseractEngine:
    name = "tesseract"

    def __init__(self, lang: str = "eng"):
        cmd = config.tesseract_cmd()
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        self.lang = lang

    def version(self) -> str:
        return str(pytesseract.get_tesseract_version())

    def image_data(self, img, psm: int = 3) -> dict:
        return pytesseract.image_to_data(img, lang=self.lang, config=f"--oem 3 --psm {psm}",
                                         output_type=Output.DICT)

    def digits(self, img, psm: int = 7) -> tuple:
        """Digit-whitelisted OCR. Returns (digit_string, mean_conf or None)."""
        cfg = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789"
        data = pytesseract.image_to_data(img, config=cfg, output_type=Output.DICT)
        lines = build_lines(data)
        words = [w for ln in lines for w in ln.words]
        digits = re.sub(r"\D", "", "".join(w.text for w in words))
        confs = [w.conf for w in words if w.conf is not None]
        return digits, (sum(confs) / len(confs) if confs else None)
