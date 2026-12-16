"""Generate and freeze three held-out synthetic evaluation fixtures under data/synthetic/heldout/.

Run once to create deterministic held-out PNGs, ground truth JSON, README, and
SHA-256 checksums. Do not regenerate or tune code against these fixtures.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HELDOUT_DIR = Path("data/synthetic/heldout")
IMAGES_DIR = HELDOUT_DIR / "images"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/arial.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _build_two_col_resume(out_path: Path) -> None:
    img = Image.new("RGB", (1120, 780), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(16, bold=True)
    f_hdr = _font(24, bold=True)
    f_sec = _font(19, bold=True)
    f_body = _font(17, bold=False)

    draw.text((32, 18), "SYNTHETIC HELD-OUT RESUME FIXTURE - FICTIONAL TEST DATA ONLY", fill=(150, 20, 20), font=f_banner)

    # Left sidebar: contact, skills, education
    left = [
        ("Kavya Heldout", f_hdr, 70),
        ("CONTACT", f_sec, 120),
        ("Phone: +91 9811223344", f_body, 155),
        ("Email: kavya.heldout@example.org", f_body, 188),
        ("12 Lotus Enclave, Jaipur 302001", f_body, 221),
        ("SKILLS", f_sec, 278),
        ("Python, PyTorch, FastAPI, Docker", f_body, 313),
        ("SQL, OpenCV, Tesseract OCR", f_body, 346),
        ("EDUCATION", f_sec, 405),
        ("M.Tech in Artificial Intelligence", f_body, 440),
        ("Department: Computer Science", f_body, 473),
        ("Jaipur Synthetic Institute", f_body, 506),
        ("2019 - 2021", f_body, 539),
    ]
    for txt, fnt, y in left:
        draw.text((36, y), txt, fill="black", font=fnt)

    # Right column: experience and projects overlapping vertically with left column
    right = [
        ("WORK EXPERIENCE", f_sec, 120),
        ("Lead ML Engineer", f_sec, 158),
        ("Aravalli Data Labs Pvt Ltd", f_body, 192),
        ("2021 - 2025 (4 years)", f_body, 225),
        ("Built document validation pipelines.", f_body, 258),
        ("PROJECTS", f_sec, 320),
        ("Invoice Audit Pipeline at Mewar Retail Systems", f_body, 358),
        ("Completed: 14/08/2023", f_body, 391),
        ("Open Source OCR Evaluator (2022 - 2023)", f_body, 424),
    ]
    for txt, fnt, y in right:
        draw.text((480, y), txt, fill="black", font=fnt)

    draw.text(
        (32, 735),
        "HELD-OUT SYNTHETIC FIXTURE (heldout_two_col_resume) - NOT A REAL PERSON",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _build_table_resume(out_path: Path) -> None:
    img = Image.new("RGB", (1120, 820), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(16, bold=True)
    f_hdr = _font(24, bold=True)
    f_sec = _font(19, bold=True)
    f_body = _font(17, bold=False)

    draw.text((32, 18), "SYNTHETIC HELD-OUT TABLE RESUME - FICTIONAL TEST DATA ONLY", fill=(150, 20, 20), font=f_banner)
    draw.text((36, 60), "Arjun Tabletest", fill="black", font=f_hdr)
    draw.text((36, 98), "Address: 77 Riverfront Road, Ahmedabad 380009", fill="black", font=f_body)
    draw.text((36, 130), "Mobile: 9765432109   |   Email: arjun.table@example.net", fill="black", font=f_body)
    draw.text((36, 162), "Document Updated: 10/11/2025", fill="black", font=f_body)

    # Experience table
    draw.text((36, 218), "EXPERIENCE", fill="black", font=f_sec)
    draw.line([(36, 246), (1050, 246)], fill=(140, 140, 140), width=2)
    exp_rows = [
        ("2022 - 2025", "Backend Engineer at Sabarmati Tech Solutions (3 years)", 258),
        ("2020 - 2022", "Junior Developer at Gujarat Web Corp (2 years)", 298),
    ]
    for date_col, desc_col, y in exp_rows:
        draw.text((36, y), date_col, fill="black", font=f_body)
        draw.text((250, y), desc_col, fill="black", font=f_body)

    # Education table
    draw.text((36, 365), "EDUCATION", fill="black", font=f_sec)
    draw.line([(36, 393), (1050, 393)], fill=(140, 140, 140), width=2)
    edu_rows = [
        ("2015 - 2019", "Bachelor of Engineering in Information Technology", 405),
        ("2015 - 2019", "Gujarat Demo Engineering College", 441),
        ("2013 - 2015", "Higher Secondary - Ahmedabad Model School", 477),
    ]
    for date_col, desc_col, y in edu_rows:
        draw.text((36, y), date_col, fill="black", font=f_body)
        draw.text((250, y), desc_col, fill="black", font=f_body)

    # Ambiguous date/workshop section
    draw.text((36, 545), "CERTIFICATIONS & WORKSHOPS", fill="black", font=f_sec)
    draw.line([(36, 573), (1050, 573)], fill=(140, 140, 140), width=2)
    draw.text((36, 585), "12/04/2024", fill="black", font=f_body)
    draw.text((250, y := 585), "Cloud Security Workshop - National Forum", fill="black", font=f_body)

    draw.text(
        (32, 775),
        "HELD-OUT SYNTHETIC FIXTURE (heldout_table_resume) - NOT A REAL PERSON",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _build_stacked_pan(out_path: Path) -> None:
    img = Image.new("RGB", (920, 600), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(15, bold=True)
    f_hdr = _font(22, bold=True)
    f_lbl = _font(17, bold=False)
    f_val = _font(22, bold=True)

    draw.text((28, 16), "SYNTHETIC HELD-OUT PAN FIXTURE - INVALID / NOT A REAL ID", fill=(150, 20, 20), font=f_banner)
    draw.text((36, 56), "INCOME TAX DEPARTMENT", fill="black", font=f_hdr)
    draw.text((36, 88), "GOVT. OF INDIA", fill="black", font=f_lbl)

    # Stacked two-line header and stacked labels/values
    draw.text((36, 134), "Permanent Account Number", fill=(60, 60, 60), font=f_lbl)
    draw.text((36, 158), "Card", fill=(60, 60, 60), font=f_lbl)
    draw.text((36, 190), "KLMNP 4321 Q", fill="black", font=f_val)

    draw.text((36, 245), "Cardholder Name", fill=(60, 60, 60), font=f_lbl)
    draw.text((36, 272), "DIVYA HELDOUTUSER", fill="black", font=f_val)

    draw.text((36, 326), "Father's Name", fill=(60, 60, 60), font=f_lbl)
    draw.text((36, 353), "MAHESH HELDOUTUSER", fill="black", font=f_val)

    draw.text((36, 408), "Date of Birth", fill=(60, 60, 60), font=f_lbl)
    draw.text((36, 435), "09/03/1993", fill="black", font=f_val)

    # Decoy text on right that must not be mistaken for PAN or DOB
    draw.text((520, 145), "Ref ID: ACK9988776", fill=(70, 70, 70), font=f_lbl)
    draw.text((520, 180), "Form 49A / Code TST001234", fill=(70, 70, 70), font=f_lbl)
    draw.text((520, 215), "Issue Date: 20/08/2021", fill=(70, 70, 70), font=f_lbl)

    draw.text(
        (28, 558),
        "INVALID DEMO CARD (heldout_stacked_pan) - TEST DATA ONLY",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    p_a = IMAGES_DIR / "heldout_two_col_resume.png"
    p_b = IMAGES_DIR / "heldout_table_resume.png"
    p_c = IMAGES_DIR / "heldout_stacked_pan.png"

    _build_two_col_resume(p_a)
    _build_table_resume(p_b)
    _build_stacked_pan(p_c)

    ground_truth = [
        {
            "doc_id": "heldout_two_col_resume",
            "expected_document_type": "resume",
            "image_path": "data/synthetic/heldout/images/heldout_two_col_resume.png",
            "layout_challenge": (
                "Two-column resume with left sidebar (contact, skills, education) and "
                "vertically overlapping right column (experience, projects), multiple dates, "
                "and two organization names."
            ),
            "expected_fields": {
                "person.name": "Kavya Heldout",
                "person.phone": "+91 9811223344",
                "person.email": "kavya.heldout@example.org",
                "person.address": "12 Lotus Enclave, Jaipur 302001",
                "education.qualification": "M.Tech",
                "education.department": "Computer Science",
                "education.institution": "Jaipur Synthetic Institute",
                "employment.designation": "Lead ML Engineer",
                "employment.company": "Aravalli Data Labs Pvt Ltd",
                "employment.experience": "4 years",
            },
            "is_synthetic": True,
            "frozen": True,
        },
        {
            "doc_id": "heldout_table_resume",
            "expected_document_type": "resume",
            "image_path": "data/synthetic/heldout/images/heldout_table_resume.png",
            "layout_challenge": (
                "Table-based resume with period/year column separated horizontally from "
                "experience/education description column, multiple employers and schools, "
                "and decoy non-DOB dates (Document Updated 10/11/2025, Workshop 12/04/2024)."
            ),
            "expected_fields": {
                "person.name": "Arjun Tabletest",
                "person.address": "77 Riverfront Road, Ahmedabad 380009",
                "person.phone": "9765432109",
                "person.email": "arjun.table@example.net",
                "employment.designation": "Backend Engineer",
                "employment.company": "Sabarmati Tech Solutions",
                "employment.experience": "3 years",
                "education.qualification": "Bachelor of Engineering",
                "education.department": "Information Technology",
                "education.institution": "Gujarat Demo Engineering College",
            },
            "is_synthetic": True,
            "frozen": True,
        },
        {
            "doc_id": "heldout_stacked_pan",
            "expected_document_type": "pan",
            "image_path": "data/synthetic/heldout/images/heldout_stacked_pan.png",
            "layout_challenge": (
                "Stacked-label PAN card with a two-line header ('Permanent Account Number\\nCard'), "
                "separate label-above-value lines, spaced PAN ('KLMNP 4321 Q'), and decoy ID/date text."
            ),
            "expected_fields": {
                "identity.pan_number": "KLMNP4321Q",
                "person.name": "DIVYA HELDOUTUSER",
                "person.fathers_name": "MAHESH HELDOUTUSER",
                "person.date_of_birth": "09/03/1993",
            },
            "is_synthetic": True,
            "frozen": True,
        },
    ]

    gt_path = HELDOUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    readme_path = HELDOUT_DIR / "README.md"
    readme_path.write_text(
        "# Frozen Held-Out Synthetic Fixtures\n\n"
        "> **FROZEN / HELD-OUT:** Generated once for Prompt 14 smoke evaluation.\n"
        "> Do NOT tune extraction logic against these fixtures or regenerate them after baseline evaluation.\n"
        "> All documents are 100% synthetic and contain zero real PII.\n",
        encoding="utf-8",
    )

    files_to_hash = [p_a, p_b, p_c, gt_path, readme_path]
    checksum_lines = [f"{_sha256(fp)}  {fp.as_posix()}" for fp in files_to_hash]
    checksum_path = HELDOUT_DIR / "CHECKSUMS.sha256"
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print("\n".join(checksum_lines))


if __name__ == "__main__":
    main()
