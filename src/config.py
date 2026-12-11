"""Environment-driven runtime configuration for the extraction pipeline and API."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def resolve_tesseract_cmd() -> str | None:
    """Resolve the Tesseract binary path from env var, PATH, or default Windows install."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd:
        return env_cmd
    in_path = shutil.which("tesseract")
    if in_path:
        return in_path
    win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if win_default.exists():
        return str(win_default)
    return None


@dataclass(frozen=True)
class AppConfig:
    """Application and pipeline thresholds configurable via environment variables."""

    tesseract_cmd: str | None = resolve_tesseract_cmd()
    tesseract_lang: str = os.environ.get("TESSERACT_LANG", "eng")
    max_upload_bytes: int = int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    min_image_width: int = int(os.environ.get("MIN_IMAGE_WIDTH", "120"))
    min_image_height: int = int(os.environ.get("MIN_IMAGE_HEIGHT", "80"))
    min_blur_variance: float = float(os.environ.get("MIN_BLUR_VARIANCE", "35.0"))
    min_field_confidence: float = float(os.environ.get("MIN_FIELD_CONFIDENCE", "40.0"))
    min_aadhaar_confidence: float = float(os.environ.get("MIN_AADHAAR_CONFIDENCE", "45.0"))
    allow_unverified_aadhaar: bool = (
        os.environ.get("ALLOW_UNVERIFIED_AADHAAR", "false").lower() == "true"
    )
    app_env: str = os.environ.get("APP_ENV", "development")
    log_level: str = os.environ.get("LOG_LEVEL", "INFO")


DEFAULT_CONFIG = AppConfig()
