"""Environment-driven runtime configuration for the extraction pipeline and API."""

from __future__ import annotations

import os
import secrets
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

_PLACEHOLDER_TOKENS = {"", "replace-with-local-secret", "changeme"}


def resolve_app_dir() -> Path:
    """Return runtime root (directory beside frozen executable, or current working dir)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def resolve_env_file_path(env_path: Path | None = None) -> Path:
    """Resolve the local .env file path without writing inside temporary PyInstaller bundles."""
    if env_path is not None:
        return Path(env_path)
    return resolve_app_dir() / ".env"


def _strip_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1]
    return val


def load_dotenv_file(
    env_path: Path | None = None,
    *,
    override: bool = False,
) -> dict[str, str]:
    """Load KEY=VALUE pairs from .env using stdlib only; preserves existing env vars by default."""
    target = resolve_env_file_path(env_path)
    parsed: dict[str, str] = {}
    if not target.is_file():
        return parsed

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not key:
            continue
        clean_val = _strip_quotes(val.strip())
        parsed[key] = clean_val
        if override or not os.environ.get(key, "").strip():
            os.environ[key] = clean_val
    return parsed


def ensure_persistent_local_token(env_path: Path | None = None) -> tuple[str, Path, bool]:
    """Load existing LOCAL_API_TOKEN from env/.env or generate and persist one once.

    Returns ``(token, env_file_path, generated_new)``. Never overwrites an existing token.
    """
    target = resolve_env_file_path(env_path)
    load_dotenv_file(target, override=False)

    existing = os.environ.get("LOCAL_API_TOKEN", "").strip()
    if existing and existing not in _PLACEHOLDER_TOKENS:
        return existing, target, False

    token = secrets.token_urlsafe(32)
    os.environ["LOCAL_API_TOKEN"] = token

    lines: list[str] = []
    if target.is_file():
        lines = target.read_text(encoding="utf-8").splitlines()

    new_lines: list[str] = []
    replaced = False
    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k == "LOCAL_API_TOKEN":
                if not replaced:
                    new_lines.append(f"LOCAL_API_TOKEN={token}")
                    replaced = True
                continue
        new_lines.append(raw)

    if not replaced:
        if not new_lines:
            new_lines.append("# Auto-generated local backend API token (never share or commit)")
            new_lines.append("APP_HOST=127.0.0.1")
            new_lines.append("APP_PORT=8008")
        new_lines.append(f"LOCAL_API_TOKEN={token}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return token, target, True


def resolve_local_api_token() -> str:
    """Return configured LOCAL_API_TOKEN or generate an ephemeral local session token."""
    env_tok = os.environ.get("LOCAL_API_TOKEN", "").strip()
    return env_tok if env_tok and env_tok not in _PLACEHOLDER_TOKENS else secrets.token_urlsafe(24)


def resolve_allowed_extension_ids() -> tuple[str, ...]:
    """Return optional pinned Chrome extension IDs from ALLOWED_EXTENSION_IDS."""
    raw = os.environ.get("ALLOWED_EXTENSION_IDS", "").strip()
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def resolve_app_port() -> int:
    """Return configured backend port from APP_PORT or PORT, defaulting to 8008."""
    raw = (os.environ.get("APP_PORT") or os.environ.get("PORT") or "8008").strip()
    try:
        port = int(raw)
    except ValueError:
        return 8008
    return port if 1 <= port <= 65535 else 8008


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
    win_x86 = Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")
    if win_x86.exists():
        return str(win_x86)
    return None


@dataclass(frozen=True)
class AppConfig:
    """Application and pipeline thresholds configurable via environment variables."""

    tesseract_cmd: str | None = field(default_factory=resolve_tesseract_cmd)
    tesseract_lang: str = field(default_factory=lambda: os.environ.get("TESSERACT_LANG", "eng"))
    max_upload_bytes: int = field(default_factory=lambda: int(os.environ.get("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))))
    min_image_width: int = field(default_factory=lambda: int(os.environ.get("MIN_IMAGE_WIDTH", "120")))
    min_image_height: int = field(default_factory=lambda: int(os.environ.get("MIN_IMAGE_HEIGHT", "80")))
    min_blur_variance: float = field(default_factory=lambda: float(os.environ.get("MIN_BLUR_VARIANCE", "35.0")))
    min_field_confidence: float = field(default_factory=lambda: float(os.environ.get("MIN_FIELD_CONFIDENCE", "40.0")))
    min_aadhaar_confidence: float = field(default_factory=lambda: float(os.environ.get("MIN_AADHAAR_CONFIDENCE", "45.0")))
    allow_unverified_aadhaar: bool = field(
        default_factory=lambda: os.environ.get("ALLOW_UNVERIFIED_AADHAAR", "false").lower() == "true"
    )
    app_env: str = field(default_factory=lambda: os.environ.get("APP_ENV", "development"))
    app_port: int = field(default_factory=resolve_app_port)
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))
    local_api_token: str = field(default_factory=resolve_local_api_token)
    allowed_extension_ids: tuple[str, ...] = field(default_factory=resolve_allowed_extension_ids)

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> AppConfig:
        """Load .env (non-overriding) and build an AppConfig from current environment variables."""
        load_dotenv_file(env_path, override=False)
        return cls()


DEFAULT_CONFIG = AppConfig()
