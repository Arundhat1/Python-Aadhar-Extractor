"""Integration, security, and workflow tests for the local multi-document extension backend."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.api.app import create_app
from src.config import AppConfig
from src.document_ai import LazyGlinerManager
from src.extraction.pan import extract_pan_number
from src.ocr.tesseract_engine import OcrLine
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor

_EXT_ID = "abcdefghijklmnopabcdefghijklmnop"
_EXT_ORIGIN = f"chrome-extension://{_EXT_ID}"
_TEST_TOKEN = "test-local-token-123"
_EXT_HEADERS = {"X-Local-Token": _TEST_TOKEN, "Origin": _EXT_ORIGIN}


def _test_config(**overrides) -> AppConfig:
    return AppConfig(local_api_token=_TEST_TOKEN, **overrides)


def test_ui_serves_upload_edit_and_download_controls() -> None:
    app = create_app(config=_test_config())
    client = TestClient(app)
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    assert 'accept=".png,.jpg,.jpeg,image/png,image/jpeg"' in html
    assert 'id="downloadJsonBtn"' in html
    assert 'id="apiTokenInput"' in html
    assert "/extract-document" in html
    # Secret API token must never be exposed in GET / HTML response.
    assert _TEST_TOKEN not in html


def test_chrome_extension_manifest_and_popup_assets_valid() -> None:
    manifest_path = Path("extension/manifest.json")
    popup_html = Path("extension/popup.html").read_text(encoding="utf-8")
    popup_js = Path("extension/popup.js").read_text(encoding="utf-8")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert len(manifest["description"]) <= 132
    assert manifest["permissions"] == []
    assert manifest["host_permissions"] == ["http://127.0.0.1/*"]
    assert manifest["action"]["default_popup"] == "popup.html"
    icons = manifest.get("icons") or {}
    assert "128" in icons
    for rel_icon in icons.values():
        assert (Path("extension") / rel_icon).is_file()

    # MV3 forbids inline <script> bodies inside popup HTML.
    assert '<script src="popup.js"></script>' in popup_html
    assert 'id="portInput"' in popup_html
    assert 'value="8008"' in popup_html
    assert 'const DEFAULT_PORT = "8008";' in popup_js
    assert "/extract-document" in popup_js
    assert "X-Local-Token" in popup_js
    assert 'id="downloadJsonBtn"' in popup_html


def test_local_security_token_origin_and_host_enforcement() -> None:
    app = create_app(
        config=_test_config(allowed_extension_ids=(_EXT_ID,))
    )
    client = TestClient(app)
    img_bytes = Path("data/synthetic/images/synth_002.png").read_bytes()

    # 1. Missing or wrong token rejected even without Origin header (not relying on CORS alone).
    no_tok = client.post(
        "/extract-document",
        files={"file": ("synth_002.png", img_bytes, "image/png")},
    )
    assert no_tok.status_code == 401

    bad_tok = client.post(
        "/extract-document",
        headers={"X-Local-Token": "wrong-token", "Origin": _EXT_ORIGIN},
        files={"file": ("synth_002.png", img_bytes, "image/png")},
    )
    assert bad_tok.status_code == 401
    assert bad_tok.headers.get("access-control-allow-origin") == _EXT_ORIGIN

    # 2. Disallowed web Origin and unpinned Chrome extension Origin rejected with 403.
    evil_origin = client.post(
        "/extract-document",
        headers={"X-Local-Token": _TEST_TOKEN, "Origin": "https://evil.example"},
        files={"file": ("synth_002.png", img_bytes, "image/png")},
    )
    assert evil_origin.status_code == 403
    assert "access-control-allow-origin" not in evil_origin.headers

    other_ext = client.post(
        "/extract-document",
        headers={
            "X-Local-Token": _TEST_TOKEN,
            "Origin": "chrome-extension://pppppppppppppppppppppppppppppppp",
        },
        files={"file": ("synth_002.png", img_bytes, "image/png")},
    )
    assert other_ext.status_code == 403

    # 3. Disallowed Host header rejected against DNS rebinding.
    evil_host = client.post(
        "/extract-document",
        headers={"X-Local-Token": _TEST_TOKEN, "Host": "evil.example:8000"},
        files={"file": ("synth_002.png", img_bytes, "image/png")},
    )
    assert evil_host.status_code == 403

    # 4. Pinned extension origin + valid token succeeds with matching CORS header.
    ok_res = client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("synth_002.png", img_bytes, "image/png")},
    )
    assert ok_res.status_code == 200
    assert ok_res.headers.get("access-control-allow-origin") == _EXT_ORIGIN


def test_aadhaar_workflow_reuses_verhoeff_without_loading_gliner() -> None:
    app = create_app(config=_test_config())
    client = TestClient(app)

    clean_path = Path("data/synthetic/images/synth_002.png")
    with clean_path.open("rb") as f:
        res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": ("synth_002.png", f, "image/png")},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["document_type"] == "aadhaar"
    assert body["extraction_method"] == "deterministic_aadhaar"
    assert body["gliner_status"] == "not_required"
    assert body["needs_manual_review"] is False
    assert body["fields"]["person.name"]["value"] == "Priya Demofixture"
    assert body["fields"]["person.date_of_birth"]["value"] == "22/11/1988"
    assert body["fields"]["person.gender"]["value"] == "Female"
    assert body["fields"]["identity.aadhaar_number"]["value"] == "999000000024"
    assert body["fields"]["identity.aadhaar_number"]["verhoeff_valid"] is True
    assert body["fields"]["identity.aadhaar_number"]["field_status"] == "extracted"

    # Bad Verhoeff checksum fixture must remain flagged invalid & manual review.
    bad_path = Path("data/synthetic/images/synth_017.png")
    with bad_path.open("rb") as f:
        bad_res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": ("synth_017.png", f, "image/png")},
        )
    assert bad_res.status_code == 200
    bad_body = bad_res.json()
    assert bad_body["document_type"] == "aadhaar"
    assert bad_body["needs_manual_review"] is True
    assert bad_body["fields"]["identity.aadhaar_number"]["field_status"] == "invalid"
    assert bad_body["fields"]["identity.aadhaar_number"]["verhoeff_valid"] is False

    # GLiNER must not have been loaded for Aadhaar documents.
    assert client.get("/health").json()["gliner_loaded"] == "false"


def test_pan_workflow_deterministic_extraction_and_validation() -> None:
    app = create_app(config=_test_config())
    client = TestClient(app)

    pan_path = Path("data/synthetic/multidoc/images/pan_001.png")
    with pan_path.open("rb") as f:
        res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": ("pan_001.png", f, "image/png")},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["document_type"] == "pan"
    assert body["extraction_method"] == "deterministic_pan"
    assert body["gliner_status"] == "not_required"
    assert body["fields"]["identity.pan_number"]["value"] == "ABCDE1234F"
    assert body["fields"]["identity.pan_number"]["field_status"] == "extracted"
    assert body["fields"]["person.name"]["value"] == "Rohan Demoplayer"
    assert body["fields"]["person.fathers_name"]["value"] == "Suresh Demoplayer"
    assert body["fields"]["person.date_of_birth"]["value"] == "18/07/1991"

    assert client.get("/health").json()["gliner_loaded"] == "false"

    invalid_pan = extract_pan_number(
        [OcrLine(text="PAN: INVALID12", mean_conf=90.0, bbox=(0, 0, 100, 20), tokens=(), block_num=1, par_num=1, line_num=1)]
    )
    assert invalid_pan.status == "rejected_format"
    assert invalid_pan.value is None


def test_resume_workflow_lazy_loads_gliner_once_and_reuses_instance() -> None:
    load_count = 0

    class CountingGliner(GlinerSemanticExtractor):
        def load(self) -> float:
            nonlocal load_count
            if self._model is None:
                load_count += 1
            return super().load()

    manager = LazyGlinerManager(
        factory=lambda: CountingGliner(GlinerConfig(device="cpu", local_files_only=True))
    )
    app = create_app(config=_test_config(), gliner_manager=manager)
    client = TestClient(app)

    assert client.get("/health").json()["gliner_loaded"] == "false"

    for fname in ("resume_001.png", "resume_002.png"):
        rpath = Path("data/synthetic/multidoc/images") / fname
        with rpath.open("rb") as f:
            res = client.post(
                "/extract-document",
                headers=_EXT_HEADERS,
                files={"file": (fname, f, "image/png")},
            )
        assert res.status_code == 200
        body = res.json()
        assert body["document_type"] == "resume"
        assert body["extraction_method"] == "gliner_combined_resume"
        assert body["gliner_status"] == "loaded"
        assert body["fields"]["education.institution"]["value"] is not None

    assert load_count == 1
    assert client.get("/health").json()["gliner_loaded"] == "true"


def test_resume_reports_explicit_error_when_gliner_unavailable() -> None:
    class FailingExtractor(GlinerSemanticExtractor):
        def load(self) -> float:
            raise FileNotFoundError("Missing local GLiNER snapshot")

    manager = LazyGlinerManager(factory=lambda: FailingExtractor())
    app = create_app(config=_test_config(), gliner_manager=manager)
    client = TestClient(app)

    rpath = Path("data/synthetic/multidoc/images/resume_001.png")
    with rpath.open("rb") as f:
        res = client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": ("resume_001.png", f, "image/png")},
        )
    assert res.status_code == 200
    body = res.json()
    assert body["document_type"] == "resume"
    assert body["status"] == "semantic_unavailable"
    assert body["extraction_method"] == "resume_gliner_unavailable"
    assert body["gliner_status"] == "unavailable"
    assert body["gliner_error"]
    assert body["needs_manual_review"] is True
    assert "gliner_semantic_model_unavailable" in body["review_reasons"]
    assert body["fields"]["education.institution"]["validation_status"] == "gliner_unavailable"
    assert body["fields"]["education.institution"]["field_status"] == "missing"

    # Deterministic fallback still preserves available Name, Phone, and Email when GLiNER is unavailable
    for fld in ("person.name", "person.phone", "person.email"):
        fview = body["fields"][fld]
        assert fview["value"], f"Expected deterministic fallback for {fld}"
        assert fview["selected_source"] == "deterministic"
        assert fview["validation_status"] == "deterministic_only_gliner_unavailable"
        assert fview["manual_review_required"] is True
    assert "+91" in body["fields"]["person.phone"]["value"]
    assert "@" in body["fields"]["person.email"]["value"]


def test_upload_validation_jpeg_supported_and_unsupported_rejected() -> None:
    # Convert a synthetic PNG in memory to JPEG and verify JPG upload succeeds.
    img = Image.open("data/synthetic/multidoc/images/pan_001.png").convert("RGB")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    app = create_app(config=_test_config())
    client = TestClient(app)
    jpg_res = client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("pan_001.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert jpg_res.status_code == 200
    assert jpg_res.json()["document_type"] == "pan"

    # Valid single-page PDF succeeds; corrupt PDF fails cleanly with 422.
    valid_pdf_bytes = Path("data/synthetic/pdf/files/pdf_text_aadhaar.pdf").read_bytes()
    ok_pdf = client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("pdf_text_aadhaar.pdf", valid_pdf_bytes, "application/pdf")},
    )
    assert ok_pdf.status_code == 200
    assert ok_pdf.json()["document_type"] == "aadhaar"
    assert ok_pdf.json()["input_format"] == "pdf_text"

    corrupt_pdf = client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("corrupt.pdf", b"%PDF-1.4\ncorrupt", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 422

    # Reject unsupported formats (BMP, TXT).
    bmp_buf = BytesIO()
    img.save(bmp_buf, format="BMP")
    bmp_res = client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("pan.bmp", bmp_buf.getvalue(), "image/bmp")},
    )
    assert bmp_res.status_code == 415

    txt_res = client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert txt_res.status_code == 415

    # Reject oversized upload cleanly.
    small_app = create_app(config=_test_config(max_upload_bytes=100))
    small_client = TestClient(small_app)
    big_res = small_client.post(
        "/extract-document",
        headers=_EXT_HEADERS,
        files={"file": ("pan_001.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert big_res.status_code == 413

    # Reject empty and corrupt payloads.
    assert (
        client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": ("empty.png", b"", "image/png")},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/extract-document",
            headers=_EXT_HEADERS,
            files={"file": ("corrupt.png", b"badbytes", "image/png")},
        ).status_code
        == 422
    )


def test_server_startup_checks_token_and_occupied_port(monkeypatch, capsys, tmp_path) -> None:
    import socket
    from src import server

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOCAL_API_TOKEN", raising=False)
    assert server.main(["--port", "8008"]) == 2
    err = capsys.readouterr().err
    assert "LOCAL_API_TOKEN" in err

    # With --ensure-token, creates a persistent .env token once and reuses it across invocations
    from src.config import ensure_persistent_local_token, load_dotenv_file

    tok1, env_file, created1 = ensure_persistent_local_token(tmp_path / ".env")
    assert created1 is True
    assert env_file.is_file()
    assert tok1 not in capsys.readouterr().out
    monkeypatch.delenv("LOCAL_API_TOKEN", raising=False)
    tok2, _, created2 = ensure_persistent_local_token(tmp_path / ".env")
    assert created2 is False
    assert tok2 == tok1
    # Explicit env override wins over .env
    monkeypatch.setenv("LOCAL_API_TOKEN", "explicit-override-token")
    load_dotenv_file(tmp_path / ".env", override=False)
    import os
    assert os.environ["LOCAL_API_TOKEN"] == "explicit-override-token"

    monkeypatch.setenv("LOCAL_API_TOKEN", "test-secret-do-not-print")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
        bound.bind(("127.0.0.1", 0))
        busy_port = bound.getsockname()[1]
        assert server.main(["--host", "127.0.0.1", "--port", str(busy_port)]) == 1
        busy_err = capsys.readouterr().err
        assert "already occupied" in busy_err
        assert "test-secret-do-not-print" not in busy_err
