import os
import shutil

WIN_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def tesseract_cmd() -> str | None:
    """TESSERACT_CMD env var > PATH > default Windows install > None (pytesseract default)."""
    env = os.environ.get("TESSERACT_CMD")
    if env:
        return env
    found = shutil.which("tesseract")
    if found:
        return found
    return WIN_DEFAULT if os.path.exists(WIN_DEFAULT) else None


PROTECTED_OUTPUTS = ("extracted_data_historical.csv", "extracted_data.csv")
MIN_WORKING_WIDTH = 1000      # upscale small images before layout OCR
DIGIT_TARGET_HEIGHT = 64      # crops are upscaled so text height is near this
