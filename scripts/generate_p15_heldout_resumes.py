"""Generate and freeze four Prompt 15 held-out synthetic resume evaluation fixtures.

Target directory: data/synthetic/heldout_resumes_p15/
Run once BEFORE implementing Prompt 15 fixes, record the untouched baseline,
and never tune extraction logic against these fixtures.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HELDOUT_DIR = Path("data/synthetic/heldout_resumes_p15")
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


def _build_p15_two_col_resume(out_path: Path) -> None:
    img = Image.new("RGB", (1140, 820), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(15, bold=True)
    f_hdr = _font(25, bold=True)
    f_sec = _font(19, bold=True)
    f_body = _font(17, bold=False)

    draw.text(
        (32, 16),
        "SYNTHETIC PROMPT-15 HELD-OUT RESUME - FICTIONAL TEST DATA ONLY",
        fill=(150, 20, 20),
        font=f_banner,
    )

    # Left sidebar: Contact, Skills, Education
    left = [
        ("Rohan Deshmukh", f_hdr, 56),
        ("CONTACT", f_sec, 108),
        ("Phone: +91 9823456710", f_body, 144),
        ("Email: rohan.deshmukh@example.org", f_body, 176),
        ("48 FC Road, Pune 411004", f_body, 208),
        ("SKILLS", f_sec, 266),
        ("Python, FastAPI, Docker, SQL", f_body, 302),
        ("PostgreSQL, OpenCV, Redis", f_body, 334),
        ("EDUCATION", f_sec, 394),
        ("B.Tech in Computer Engineering", f_body, 430),
        ("Pune Synthetic Institute of Technology", f_body, 462),
        ("2015 - 2019", f_body, 494),
    ]
    for txt, fnt, y in left:
        draw.text((36, y), txt, fill="black", font=fnt)

    # Right column: Experience, Projects, Awards overlapping vertically with left column
    right = [
        ("EXPERIENCE", f_sec, 108),
        ("Senior Backend Engineer", f_sec, 144),
        ("Sahyadri Cloud Systems Pvt Ltd", f_body, 178),
        ("Jan 2021 - Dec 2024 (4 years)", f_body, 210),
        ("Designed local microservice queues and storage APIs.", f_body, 242),
        ("Associate Developer at Kaveri Fintech", f_body, 286),
        ("2019 - 2020 (1 year)", f_body, 318),
        ("KEY PROJECTS", f_sec, 378),
        ("Compliance Audit Engine at Konkan Logistics", f_body, 414),
        ("Completed: 22/09/2023", f_body, 446),
        ("AWARDS", f_sec, 504),
        ("Hackathon Winner - Deccan Open Source Meet (2023)", f_body, 540),
    ]
    for txt, fnt, y in right:
        draw.text((495, y), txt, fill="black", font=fnt)

    draw.text(
        (32, 776),
        "HELD-OUT SYNTHETIC FIXTURE (p15_two_col_resume) - NOT A REAL PERSON",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _build_p15_table_resume(out_path: Path) -> None:
    img = Image.new("RGB", (1140, 840), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(15, bold=True)
    f_hdr = _font(25, bold=True)
    f_sec = _font(19, bold=True)
    f_body = _font(17, bold=False)

    draw.text(
        (32, 16),
        "SYNTHETIC PROMPT-15 HELD-OUT TABLE RESUME - FICTIONAL TEST DATA ONLY",
        fill=(150, 20, 20),
        font=f_banner,
    )
    draw.text((36, 54), "Meera Krishnan", fill="black", font=f_hdr)
    draw.text((36, 92), "Address: 19 Besant Avenue, Chennai 600090", fill="black", font=f_body)
    draw.text((36, 124), "Phone: 9840112233   |   Email: meera.krishnan@example.net", fill="black", font=f_body)
    draw.text((36, 156), "Profile Updated: 05/02/2025", fill="black", font=f_body)

    # Experience table
    draw.text((36, 212), "WORK EXPERIENCE", fill="black", font=f_sec)
    draw.line([(36, 240), (1080, 240)], fill=(140, 140, 140), width=2)
    exp_rows = [
        ("2021 - 2025", "Data Platform Engineer at Coromandel Analytics (4 years)", 254),
        ("2018 - 2021", "Systems Analyst at Madras Digital Works (3 years)", 294),
    ]
    for date_col, desc_col, y in exp_rows:
        draw.text((36, y), date_col, fill="black", font=f_body)
        draw.text((260, y), desc_col, fill="black", font=f_body)

    # Education table
    draw.text((36, 362), "EDUCATION", fill="black", font=f_sec)
    draw.line([(36, 390), (1080, 390)], fill=(140, 140, 140), width=2)
    edu_rows = [
        ("2014 - 2018", "Bachelor of Engineering in Computer Science", 404),
        ("2014 - 2018", "Chennai Demo Technological University", 440),
        ("2012 - 2014", "Higher Secondary - Adyar Model School", 476),
    ]
    for date_col, desc_col, y in edu_rows:
        draw.text((36, y), date_col, fill="black", font=f_body)
        draw.text((260, y), desc_col, fill="black", font=f_body)

    # Misleading headings & dates
    draw.text((36, 544), "CERTIFICATIONS", fill="black", font=f_sec)
    draw.line([(36, 572), (1080, 572)], fill=(140, 140, 140), width=2)
    draw.text((36, 586), "08/07/2024", fill="black", font=f_body)
    draw.text((260, 586), "Microservices Architecture Workshop - Southern Forum", fill="black", font=f_body)

    draw.text(
        (32, 796),
        "HELD-OUT SYNTHETIC FIXTURE (p15_table_resume) - NOT A REAL PERSON",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _build_p15_mixed_layout_resume(out_path: Path) -> None:
    img = Image.new("RGB", (1140, 880), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(15, bold=True)
    f_hdr = _font(25, bold=True)
    f_sec = _font(19, bold=True)
    f_body = _font(17, bold=False)

    draw.text(
        (32, 16),
        "SYNTHETIC PROMPT-15 HELD-OUT MIXED-LAYOUT RESUME - FICTIONAL TEST DATA ONLY",
        fill=(150, 20, 20),
        font=f_banner,
    )

    # Full-width top profile banner
    draw.text((36, 54), "Siddharth Nair", fill="black", font=f_hdr)
    draw.text(
        (36, 92),
        "Phone: +91 9895001122  |  Email: siddharth.nair@example.org  |  24 MG Road, Kochi 682016",
        fill="black",
        font=f_body,
    )
    draw.text((36, 130), "PROFILE", fill="black", font=f_sec)
    draw.text(
        (36, 162),
        "Systems-oriented engineer experienced in Python ETL services, structured OCR QA, and relational data pipelines.",
        fill="black",
        font=f_body,
    )
    draw.line([(36, 198), (1090, 198)], fill=(150, 150, 150), width=2)

    # Middle two-column band: Skills & Education (left) vs Certifications & Awards (right)
    left_mid = [
        ("SKILLS", f_sec, 214),
        ("Python, Scikit-learn, SQL, OpenCV", f_body, 248),
        ("EDUCATION", f_sec, 298),
        ("Master of Science in Applied Statistics", f_body, 332),
        ("Cochin Synthetic University", f_body, 364),
        ("2019 - 2021", f_body, 396),
    ]
    for txt, fnt, y in left_mid:
        draw.text((36, y), txt, fill="black", font=fnt)

    right_mid = [
        ("CERTIFICATIONS", f_sec, 214),
        ("Distributed Storage Track - 11/03/2023", f_body, 248),
        ("AWARDS", f_sec, 298),
        ("Best Engineering Demo Award - Malabar Forum (2024)", f_body, 332),
    ]
    for txt, fnt, y in right_mid:
        draw.text((575, y), txt, fill="black", font=fnt)

    draw.line([(36, 444), (1090, 444)], fill=(150, 150, 150), width=2)

    # Bottom full-width Work Experience and Key Projects
    bottom = [
        ("WORK EXPERIENCE", f_sec, 462),
        ("2021\u20132025 ML Operations Engineer at Backwater Systems (4 years)", f_body, 498),
        ("2018\u20132021 Data Analyst at Harbor Metrics (3 years)", f_body, 532),
        ("PROJECTS", f_sec, 594),
        ("Document Redaction Tool at Spice Coast Labs", f_body, 630),
        ("Completed: 19/05/2024", f_body, 662),
    ]
    for txt, fnt, y in bottom:
        draw.text((36, y), txt, fill="black", font=fnt)

    draw.text(
        (32, 836),
        "HELD-OUT SYNTHETIC FIXTURE (p15_mixed_layout_resume) - NOT A REAL PERSON",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _build_p15_section_date_stress(out_path: Path) -> None:
    img = Image.new("RGB", (1140, 860), "white")
    draw = ImageDraw.Draw(img)
    f_banner = _font(15, bold=True)
    f_hdr = _font(25, bold=True)
    f_sec = _font(19, bold=True)
    f_body = _font(17, bold=False)

    draw.text(
        (32, 16),
        "SYNTHETIC PROMPT-15 HELD-OUT SECTION/DATE STRESS - FICTIONAL TEST DATA ONLY",
        fill=(150, 20, 20),
        font=f_banner,
    )
    draw.text((36, 54), "Ananya Kulkarni", fill="black", font=f_hdr)
    draw.text((36, 92), "Mobile: +91 9764008899   |   Email: ananya.kulkarni@example.in", fill="black", font=f_body)
    draw.text((36, 124), "Address: 81 Bhandarkar Road, Nagpur 440010", fill="black", font=f_body)

    sections = [
        ("EXPERIENCE", f_sec, 180),
        ("Jan 2022 - Dec 2025 Lead Quality Engineer at Vidarbha Precision Tech (4 years)", f_body, 216),
        ("2019 - 2021 QA Automation Engineer at Orange City Infotech (2 years)", f_body, 250),
        ("EDUCATION", f_sec, 310),
        ("MCA in Software Engineering", f_body, 346),
        ("Nagpur Synthetic Institute", f_body, 378),
        ("2016 - 2019", f_body, 410),
        ("PROJECTS", f_sec, 470),
        ("Automated Test Harness at Central India Warehousing (2023 - 2024)", f_body, 506),
        ("Release Date: 15/08/2024", f_body, 538),
        ("CERTIFICATIONS", f_sec, 594),
        ("Quality Assurance Foundation Track - Completed 03/11/2022", f_body, 630),
        ("AWARDS", f_sec, 686),
        ("Spot Excellence Award 2024 - Annual QA Summit (Project Run: 6 months)", f_body, 722),
    ]
    for txt, fnt, y in sections:
        draw.text((36, y), txt, fill="black", font=fnt)

    draw.text(
        (32, 816),
        "HELD-OUT SYNTHETIC FIXTURE (p15_section_date_stress) - NOT A REAL PERSON",
        fill=(100, 100, 100),
        font=f_banner,
    )
    img.save(out_path, format="PNG")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    f1 = IMAGES_DIR / "p15_two_col_resume.png"
    f2 = IMAGES_DIR / "p15_table_resume.png"
    f3 = IMAGES_DIR / "p15_mixed_layout_resume.png"
    f4 = IMAGES_DIR / "p15_section_date_stress.png"

    _build_p15_two_col_resume(f1)
    _build_p15_table_resume(f2)
    _build_p15_mixed_layout_resume(f3)
    _build_p15_section_date_stress(f4)

    ground_truth = [
        {
            "doc_id": "p15_two_col_resume",
            "expected_document_type": "resume",
            "image_path": "data/synthetic/heldout_resumes_p15/images/p15_two_col_resume.png",
            "layout_challenge": (
                "Two-column resume with left sidebar (contact, skills, education) and "
                "vertically overlapping right column (experience, key projects, awards)."
            ),
            "expected_fields": {
                "person.name": "Rohan Deshmukh",
                "person.phone": "+91 9823456710",
                "person.email": "rohan.deshmukh@example.org",
                "person.address": "48 FC Road, Pune 411004",
                "education.qualification": "B.Tech",
                "education.department": "Computer Engineering",
                "education.institution": "Pune Synthetic Institute of Technology",
                "employment.designation": "Senior Backend Engineer",
                "employment.company": "Sahyadri Cloud Systems Pvt Ltd",
                "employment.experience": "4 years",
            },
            "is_synthetic": True,
            "frozen": True,
        },
        {
            "doc_id": "p15_table_resume",
            "expected_document_type": "resume",
            "image_path": "data/synthetic/heldout_resumes_p15/images/p15_table_resume.png",
            "layout_challenge": (
                "Table-based resume with separate left period column and right description column, "
                "multiple employers/schools, and misleading header/certification dates."
            ),
            "expected_fields": {
                "person.name": "Meera Krishnan",
                "person.address": "19 Besant Avenue, Chennai 600090",
                "person.phone": "9840112233",
                "person.email": "meera.krishnan@example.net",
                "employment.designation": "Data Platform Engineer",
                "employment.company": "Coromandel Analytics",
                "employment.experience": "4 years",
                "education.qualification": "Bachelor of Engineering",
                "education.department": "Computer Science",
                "education.institution": "Chennai Demo Technological University",
            },
            "is_synthetic": True,
            "frozen": True,
        },
        {
            "doc_id": "p15_mixed_layout_resume",
            "expected_document_type": "resume",
            "image_path": "data/synthetic/heldout_resumes_p15/images/p15_mixed_layout_resume.png",
            "layout_challenge": (
                "Mixed layout: full-width profile header, two-column middle band (skills+education vs "
                "certifications+awards), followed by full-width en-dash date-prefixed experience and projects."
            ),
            "expected_fields": {
                "person.name": "Siddharth Nair",
                "person.phone": "+91 9895001122",
                "person.email": "siddharth.nair@example.org",
                "person.address": "24 MG Road, Kochi 682016",
                "education.qualification": "Master of Science",
                "education.department": "Applied Statistics",
                "education.institution": "Cochin Synthetic University",
                "employment.designation": "ML Operations Engineer",
                "employment.company": "Backwater Systems",
                "employment.experience": "4 years",
            },
            "is_synthetic": True,
            "frozen": True,
        },
        {
            "doc_id": "p15_section_date_stress",
            "expected_document_type": "resume",
            "image_path": "data/synthetic/heldout_resumes_p15/images/p15_section_date_stress.png",
            "layout_challenge": (
                "Section and date stress case with EXPERIENCE, EDUCATION, PROJECTS, CERTIFICATIONS, AWARDS; "
                "month-year date-prefixed roles and multiple decoy project/certification/award dates."
            ),
            "expected_fields": {
                "person.name": "Ananya Kulkarni",
                "person.phone": "+91 9764008899",
                "person.email": "ananya.kulkarni@example.in",
                "person.address": "81 Bhandarkar Road, Nagpur 440010",
                "employment.designation": "Lead Quality Engineer",
                "employment.company": "Vidarbha Precision Tech",
                "employment.experience": "4 years",
                "education.qualification": "MCA",
                "education.department": "Software Engineering",
                "education.institution": "Nagpur Synthetic Institute",
            },
            "is_synthetic": True,
            "frozen": True,
        },
    ]

    gt_path = HELDOUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    readme_path = HELDOUT_DIR / "README.md"
    readme_path.write_text(
        "# Prompt 15 Frozen Held-Out Synthetic Resume Set\n\n"
        "This directory contains four strictly synthetic, freshly generated resume fixtures used solely "
        "to evaluate Prompt 15 resume extraction reliability without tuning against them.\n\n"
        "Fixtures:\n"
        "1. `p15_two_col_resume.png`: Two-column sidebar + overlapping experience/projects/awards layout.\n"
        "2. `p15_table_resume.png`: Separate left period/date column and right description column.\n"
        "3. `p15_mixed_layout_resume.png`: Full-width banner -> two-column middle -> full-width experience/projects.\n"
        "4. `p15_section_date_stress.png`: Multi-section (PROJECTS, CERTIFICATIONS, AWARDS) + date-prefix stress.\n\n"
        "Do NOT modify images or `ground_truth.json` after baseline capture.\n",
        encoding="utf-8",
    )

    tracked = [f1, f2, f3, f4, gt_path, readme_path]
    checksum_lines = [
        f"{_sha256(p)}  {p.as_posix()}" for p in tracked
    ]
    checksum_path = HELDOUT_DIR / "CHECKSUMS.sha256"
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print("Generated and froze Prompt 15 held-out fixtures:")
    print(checksum_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
