"""Reliable local startup entrypoint for Native Windows and Docker execution.

Validates LOCAL_API_TOKEN presence and checks port availability before starting
uvicorn, without ever logging secrets or terminating existing host processes.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

import uvicorn

from src.api.app import create_app
from src.config import (
    AppConfig,
    ensure_persistent_local_token,
    load_dotenv_file,
    resolve_app_port,
    resolve_env_file_path,
)

_PLACEHOLDER_TOKENS = {"", "replace-with-local-secret", "changeme"}


def is_port_available(host: str, port: int) -> bool:
    """Return True if binding (host, port) succeeds; never terminates existing processes."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def main(argv: list[str] | None = None) -> int:
    load_dotenv_file(override=False)

    parser = argparse.ArgumentParser(description="Start the Local Document AI backend.")
    parser.add_argument(
        "--host",
        default=os.environ.get("APP_HOST", "127.0.0.1"),
        help="Bind host (127.0.0.1 for native local runs; 0.0.0.0 inside Docker).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=resolve_app_port(),
        help="TCP port to bind (default from APP_PORT/PORT, or 8008).",
    )
    parser.add_argument(
        "--ensure-token",
        action="store_true",
        default=bool(getattr(sys, "frozen", False)),
        help="Auto-generate and persist a local API token in .env if missing.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional explicit .env path for loading/persisting LOCAL_API_TOKEN.",
    )
    args = parser.parse_args(argv)

    env_path = resolve_env_file_path(args.env_file)
    load_dotenv_file(env_path, override=False)

    if args.ensure_token:
        token, actual_env_path, created = ensure_persistent_local_token(env_path)
        if created:
            print(
                f"[Document AI] Generated persistent local API token in: {actual_env_path}\n"
                "[Document AI] Copy the LOCAL_API_TOKEN value from that .env file once into the Chrome extension popup (token never printed here).",
                flush=True,
            )
    else:
        token = os.environ.get("LOCAL_API_TOKEN", "").strip()

    if not token or token in _PLACEHOLDER_TOKENS:
        print(
            "ERROR: LOCAL_API_TOKEN environment variable (or .env entry) is required to start the backend.\n"
            "Use --ensure-token (used by start.bat / start.sh) or set LOCAL_API_TOKEN in your shell:\n"
            '  PowerShell: $env:LOCAL_API_TOKEN="replace-with-local-secret"; '
            ".\\.venv\\Scripts\\python.exe -m src.server",
            file=sys.stderr,
        )
        return 2

    if not (1 <= args.port <= 65535):
        print(f"ERROR: Invalid port {args.port}; must be between 1 and 65535.", file=sys.stderr)
        return 2

    if not is_port_available(args.host, args.port):
        print(
            f"ERROR: Cannot start backend because {args.host}:{args.port} is already occupied by "
            "another process or container.\n"
            "Existing processes are never terminated automatically. Stop the conflicting listener "
            f"or choose a free port via APP_PORT=<port> (or --port <port>).",
            file=sys.stderr,
        )
        return 1

    runtime_cfg = AppConfig.from_env(env_path)
    print(
        f"[Document AI] Starting local backend on http://{args.host}:{args.port} "
        f"(LOCAL_API_TOKEN configured from env/.env; tesseract_configured={bool(runtime_cfg.tesseract_cmd)}; token not logged).",
        flush=True,
    )
    fastapi_app = create_app(config=runtime_cfg)
    uvicorn.run(
        fastapi_app,
        host=args.host,
        port=args.port,
        log_level=runtime_cfg.log_level.lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
