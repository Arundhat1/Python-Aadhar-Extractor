"""Generate and freeze 4 diverse image-only Indian Passport MRZ fixtures for Prompt 25 Phase A.

Uses identical synthetic identity and ICAO TD3 MRZ data as `passport_valid_mrz_image.pdf`
while varying skew, resolution, blur/JPEG compression, and perspective.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from scripts.generate_passport_fixtures import build_td3_mrz

OUT_DIR = Path("data/synthetic/passport_mrz_scans")
FILES_DIR = OUT_DIR / "files"

MRZ_L1, MRZ_L2 = build_td3_mrz("RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114")
PASSPORT_LINES = [
    "SYNTHETIC INDIAN PASSPORT - TEST DATA ONLY",
    "REPUBLIC OF INDIA",
    "Passport No.: K1234567",
    "Surname: RAO",
    "Given Name(s): PRIYA DEVI",
    "Nationality: IND",
    "Sex: F",
    "Date of Birth: 22/11/1988",
    "Date of Issue: 15/01/2020",
    "Date of Expiry: 14/01/2030",
    "Place of Issue: MUMBAI",
    "Address: 18 Worli Sea Face, Mumbai 400018",
    MRZ_L1,
    MRZ_L2,
]


def _load_font(candidates: tuple[str, ...], size: int):
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def _render_base_canvas() -> Image.Image:
    im = Image.new("RGB", (1750, 1100), "white")
    draw = ImageDraw.Draw(im)
    f_body = _load_font((r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), 28)
    f_mrz = _load_font((r"C:\Windows\Fonts\cour.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"), 34)
    draw.rectangle([(36, 36), (1714, 1064)], outline="black", width=3)
    y = 75
    for ln in PASSPORT_LINES:
        is_mrz = ln.startswith("P<") or (len(ln) == 44 and "<" in ln)
        draw.text((70, y), ln, font=(f_mrz if is_mrz else f_body), fill="black")
        y += 66 if not is_mrz else 58
    return im


def _pil_to_pdf_bytes(im: Image.Image, *, resolution: float = 150.0) -> bytes:
    buf = BytesIO()
    im.convert("RGB").save(buf, format="PDF", resolution=resolution)
    return buf.getvalue()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    base = _render_base_canvas()

    # 1. Skew (~3.8 deg)
    skewed = base.rotate(3.8, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    p_skew = FILES_DIR / "passport_mrz_skew_4deg.pdf"
    p_skew.write_bytes(_pil_to_pdf_bytes(skewed, resolution=150.0))

    # 2. Low resolution (~70% scale, saved at 150 DPI equivalent -> smaller raster size)
    lowres = base.resize((int(base.width * 0.70), int(base.height * 0.70)), Image.Resampling.BICUBIC)
    p_lowres = FILES_DIR / "passport_mrz_lowres.pdf"
    p_lowres.write_bytes(_pil_to_pdf_bytes(lowres, resolution=110.0))

    # 3. Blur + JPEG compression artifacts
    blurred = base.filter(ImageFilter.GaussianBlur(radius=0.8))
    jpg_buf = BytesIO()
    blurred.save(jpg_buf, format="JPEG", quality=62)
    jpg_buf.seek(0)
    blur_jpg_im = Image.open(jpg_buf).convert("RGB")
    p_blur_jpg = FILES_DIR / "passport_mrz_blur_jpeg.pdf"
    p_blur_jpg.write_bytes(_pil_to_pdf_bytes(blur_jpg_im, resolution=150.0))

    # 4. Mild perspective variation (trapezoidal camera tilt)
    arr = np.asarray(base, dtype=np.uint8)
    h, w = arr.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[32, 18], [w - 36, 26], [w - 8, h - 16], [10, h - 10]])
    mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    p_persp = FILES_DIR / "passport_mrz_perspective.pdf"
    p_persp.write_bytes(_pil_to_pdf_bytes(Image.fromarray(warped), resolution=150.0))

    expected_fields = {
        "identity.passport_number": "K1234567",
        "person.name": "PRIYA DEVI RAO",
        "person.date_of_birth": "22/11/1988",
        "person.gender": "Female",
        "identity.nationality": "IND",
        "identity.passport_expiry": "14/01/2030",
        "identity.passport_issue_date": "15/01/2020",
        "identity.place_of_issue": "MUMBAI",
        "person.address": "18 Worli Sea Face, Mumbai 400018",
    }

    gt = [
        {
            "doc_id": "passport_valid_mrz_image",
            "path": "data/synthetic/passport/files/passport_valid_mrz_image.pdf",
            "variation": "clean_baseline",
            "expected_mrz_lines": [MRZ_L1, MRZ_L2],
            "expected_fields": expected_fields,
        },
        {
            "doc_id": "passport_mrz_skew_4deg",
            "path": p_skew.as_posix(),
            "variation": "skew_3.8deg_counterclockwise",
            "expected_mrz_lines": [MRZ_L1, MRZ_L2],
            "expected_fields": expected_fields,
        },
        {
            "doc_id": "passport_mrz_lowres",
            "path": p_lowres.as_posix(),
            "variation": "low_resolution_70pct_110dpi",
            "expected_mrz_lines": [MRZ_L1, MRZ_L2],
            "expected_fields": expected_fields,
        },
        {
            "doc_id": "passport_mrz_blur_jpeg",
            "path": p_blur_jpg.as_posix(),
            "variation": "gaussian_blur_0.8_jpeg_q62",
            "expected_mrz_lines": [MRZ_L1, MRZ_L2],
            "expected_fields": expected_fields,
        },
        {
            "doc_id": "passport_mrz_perspective",
            "path": p_persp.as_posix(),
            "variation": "mild_perspective_keystone_warp",
            "expected_mrz_lines": [MRZ_L1, MRZ_L2],
            "expected_fields": expected_fields,
        },
    ]
    gt_path = OUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(gt, indent=2), encoding="utf-8")

    readme_lines = [
        "# Synthetic Image-Only Passport MRZ Scan Diversity Fixtures (`data/synthetic/passport_mrz_scans/`)",
        "",
        "Prompt 25 Phase A frozen synthetic scan-variation suite sharing fixed identity & TD3 MRZ ground truth "
        "with `data/synthetic/passport/files/passport_valid_mrz_image.pdf`.",
        "",
        "| Doc ID | Variation |",
        "|---|---|",
    ]
    for item in gt:
        readme_lines.append(f"| `{item['doc_id']}` | `{item['variation']}` |")
    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    tracked = [p_skew, p_lowres, p_blur_jpg, p_persp, gt_path, readme_path]
    checksum_path = OUT_DIR / "CHECKSUMS.sha256"
    checksum_path.write_text(
        "\n".join(f"{_sha256(p)}  {p.as_posix()}" for p in tracked) + "\n",
        encoding="utf-8",
    )
    print("Generated", len(tracked), "files and froze CHECKSUMS.sha256")
    print(checksum_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
