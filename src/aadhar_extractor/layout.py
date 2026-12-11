"""Rebuild OCR lines using the full Tesseract hierarchy (page, block, par, line)."""
from dataclasses import dataclass, field


@dataclass
class Word:
    text: str
    conf: float | None  # None = no confidence reported (Tesseract's -1)
    left: int
    top: int
    width: int
    height: int


@dataclass
class Line:
    key: tuple
    words: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def mean_conf(self):
        c = [w.conf for w in self.words if w.conf is not None]
        return sum(c) / len(c) if c else None


def parse_conf(value) -> float | None:
    """Tesseract may return int, float, or str ('-1', '96.5'). -1 means 'not a word'."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if v < 0 else v


def build_lines(data: dict) -> list:
    """data: pytesseract.image_to_data(..., output_type=DICT). Returns Lines in reading order."""
    lines: dict = {}
    for i, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        if not text:
            continue
        key = (data["page_num"][i], data["block_num"][i], data["par_num"][i], data["line_num"][i])
        w = Word(text, parse_conf(data["conf"][i]), int(data["left"][i]),
                 int(data["top"][i]), int(data["width"][i]), int(data["height"][i]))
        lines.setdefault(key, Line(key)).words.append(w)
    for ln in lines.values():
        ln.words.sort(key=lambda w: w.left)
    return sorted(lines.values(), key=lambda l: (l.key[0], l.key[1], l.key[2], l.key[3]))
