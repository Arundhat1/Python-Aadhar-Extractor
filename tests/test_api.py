"""API and end-to-end synthetic fixture integration tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_extract_clean_synthetic_image() -> None:
    img_path = Path("data/synthetic/images/synth_002.png")
    with img_path.open("rb") as f:
        res = client.post("/extract", files={"file": ("synth_002.png", f, "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert body["needs_manual_review"] is False
    assert body["review_reasons"] == []
    assert body["fields"]["name"]["value"] == "Priya Demofixture"
    assert body["fields"]["dob"]["value"] == "22/11/1988"
    assert body["fields"]["gender"]["value"] == "Female"
    assert body["fields"]["aadhaar"]["value"] == "999000000024"
    assert body["fields"]["aadhaar"]["verhoeff_valid"] is True


def test_extract_flags_manual_review_on_invalid_checksum_and_blur() -> None:
    bad_chk = Path("data/synthetic/images/synth_017.png")
    with bad_chk.open("rb") as f:
        res = client.post("/extract", files={"file": ("synth_017.png", f, "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["needs_manual_review"] is True
    assert body["fields"]["aadhaar"]["status"] == "rejected_checksum"
    assert body["fields"]["aadhaar"]["verhoeff_valid"] is False

    blur = Path("data/synthetic/images/synth_015.png")
    with blur.open("rb") as f:
        res_blur = client.post("/extract", files={"file": ("synth_015.png", f, "image/png")})
    assert res_blur.status_code == 200
    blur_body = res_blur.json()
    assert blur_body["status"] == "abstained"
    assert blur_body["needs_manual_review"] is True


def test_extract_rejects_empty_and_invalid_payloads() -> None:
    empty_res = client.post("/extract", files={"file": ("empty.png", b"", "image/png")})
    assert empty_res.status_code == 400

    bad_res = client.post("/extract", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert bad_res.status_code == 422

    bad_type = client.post("/extract", files={"file": ("doc.txt", b"hello", "text/plain")})
    assert bad_type.status_code == 415
