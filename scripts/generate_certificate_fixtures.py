"""Generate and freeze deterministic synthetic certificate PDF fixtures under data/synthetic/certificate/.

Covers educational degree, diploma/marksheet, professional course-completion, with/without
department, with/without certificate number, text-layer PDFs, and image-only OCR PDFs.
Uses synthetic identities only. Never reads private datasets.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("data/synthetic/certificate")
FILES_DIR = OUT_DIR / "files"

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def _build_text_pdf(lines: list[str]) -> bytes:
    cmds = ["BT", "/F1 13 Tf"]
    y = 750
    for ln in lines:
        esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        cmds.append(f"1 0 0 1 54 {y} Tm ({esc}) Tj")
        y -= 28
    cmds.append("ET")
    stream = ("\n".join(cmds) + "\n").encode("latin-1", errors="replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
    ]
    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")
    xref = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return buf.getvalue()


def _render_lines_to_image_pdf(lines: list[str]) -> bytes:
    im = Image.new("RGB", (1400, 950), "white")
    draw = ImageDraw.Draw(im)
    font_title = _load_font(34)
    font_body = _load_font(26)
    draw.rectangle([(36, 36), (1364, 914)], outline="black", width=3)
    y = 90
    for idx, line in enumerate(lines):
        font = font_title if idx in (1, 2) else font_body
        draw.text((84, y), line, font=font, fill="black")
        y += 66 if idx in (1, 2) else 56
    buf = BytesIO()
    im.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Text-layer Educational Degree Certificate (with department & serial number, signatory separate)
    p_deg_text = FILES_DIR / "cert_degree_text.pdf"
    p_deg_text.write_bytes(
        _build_text_pdf([
            "SYNTHETIC CERTIFICATE FIXTURE - INVALID TEST DOCUMENT",
            "Nalanda Synthetic University",
            "DEGREE CERTIFICATE",
            "This is to certify that Ananya DemoRecipient",
            "has completed Bachelor of Technology in Computer Science",
            "Date of Issue: 18/06/2024",
            "Certificate No: NSU-2024-88412",
            "Authorized Signatory: Dr. R. K. Verma",
        ])
    )

    # 2. Text-layer Diploma / Marksheet-style Certificate (explicit DOB + issue date, no serial number)
    p_dip_text = FILES_DIR / "cert_diploma_text.pdf"
    p_dip_text.write_bytes(
        _build_text_pdf([
            "SYNTHETIC DIPLOMA FIXTURE - NOT A REAL DOCUMENT",
            "Karnataka Demo Polytechnic",
            "STATEMENT OF MARKS AND DIPLOMA CERTIFICATE",
            "Student Name: Vikram MarksSample",
            "Date of Birth: 14/08/2002",
            "Qualification: Diploma in Mechanical Engineering",
            "Date of Completion: 22/05/2023",
            "Controller of Examinations",
        ])
    )

    # 3. Text-layer Professional Course Completion Certificate (no department, with credential ID & issuer)
    p_course_text = FILES_DIR / "cert_course_text.pdf"
    p_course_text.write_bytes(
        _build_text_pdf([
            "SYNTHETIC PROFESSIONAL CERTIFICATE - TEST DATA ONLY",
            "Certificate of Completion",
            "Awarded to Meera CloudSample",
            "Credential: Professional Certificate in Cloud Architecture",
            "Issued by: Sahyadri Cloud Academy",
            "Completed on: 09/11/2024",
            "Credential ID: SCA-CLD-2024-0091",
        ])
    )

    # 4. Image-only Educational Degree PDF (OCR path, with department & serial number)
    p_deg_img = FILES_DIR / "cert_degree_image.pdf"
    p_deg_img.write_bytes(
        _render_lines_to_image_pdf([
            "SYNTHETIC OCR CERTIFICATE - TEST DOCUMENT ONLY",
            "Bhopal Synthetic Institute of Technology",
            "PROVISIONAL DEGREE CERTIFICATE",
            "This is to certify that Karthik ImageTest",
            "has successfully completed Master of Technology in Data Analytics",
            "Issued on: 12/07/2024",
            "Certificate No: BSIT-MT-2024-310",
            "Authorized Signatory: Dean of Academics",
        ])
    )

    # 5. Image-only Professional Course Certificate PDF (OCR path, no department & no serial number)
    p_course_img = FILES_DIR / "cert_course_image.pdf"
    p_course_img.write_bytes(
        _render_lines_to_image_pdf([
            "SYNTHETIC OCR COURSE CERTIFICATE - TEST DATA ONLY",
            "Certificate of Achievement",
            "Presented to Priya SafetyTest",
            "Course: Workplace Safety and Compliance",
            "Issued by: Deccan Safety Council",
            "Awarded on: 04/03/2025",
        ])
    )

    # 6. Text-layer Unlabelled-Date & Signatory Guardrail Certificate
    p_guardrail = FILES_DIR / "cert_guardrail_unlabelled_date.pdf"
    p_guardrail.write_bytes(
        _build_text_pdf([
            "SYNTHETIC GUARDRAIL CERTIFICATE - TEST DATA ONLY",
            "Deccan Demo Institute",
            "Certificate of Participation",
            "Awarded to Neha GuardrailTest",
            "Program: Applied AI Workshop",
            "15/09/2023",
            "Signed by: Dr. Ashok Signatory",
        ])
    )

    ground_truth = [
        {
            "doc_id": "cert_degree_text",
            "path": "data/synthetic/certificate/files/cert_degree_text.pdf",
            "kind": "educational_degree",
            "expected_input_format": "pdf_text",
            "expected_document_type": "certificate",
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Ananya DemoRecipient",
                "education.institution": "Nalanda Synthetic University",
                "education.qualification": "Bachelor of Technology",
                "education.department": "Computer Science",
                "certificate.date": "18/06/2024",
                "certificate.number": "NSU-2024-88412",
                "certificate.issuer": "Dr. R. K. Verma",
                "person.date_of_birth": None,
            },
        },
        {
            "doc_id": "cert_diploma_text",
            "path": "data/synthetic/certificate/files/cert_diploma_text.pdf",
            "kind": "diploma_marksheet",
            "expected_input_format": "pdf_text",
            "expected_document_type": "certificate",
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Vikram MarksSample",
                "education.institution": "Karnataka Demo Polytechnic",
                "education.qualification": "Diploma",
                "education.department": "Mechanical Engineering",
                "certificate.date": "22/05/2023",
                "certificate.number": None,
                "certificate.issuer": "Controller of Examinations",
                "person.date_of_birth": "14/08/2002",
            },
        },
        {
            "doc_id": "cert_course_text",
            "path": "data/synthetic/certificate/files/cert_course_text.pdf",
            "kind": "professional_course",
            "expected_input_format": "pdf_text",
            "expected_document_type": "certificate",
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Meera CloudSample",
                "education.institution": None,
                "education.qualification": "Professional Certificate in Cloud Architecture",
                "education.department": None,
                "certificate.date": "09/11/2024",
                "certificate.number": "SCA-CLD-2024-0091",
                "certificate.issuer": "Sahyadri Cloud Academy",
                "person.date_of_birth": None,
            },
        },
        {
            "doc_id": "cert_degree_image",
            "path": "data/synthetic/certificate/files/cert_degree_image.pdf",
            "kind": "educational_degree_ocr",
            "expected_input_format": "pdf_image",
            "expected_document_type": "certificate",
            "expected_fields": {
                "person.name": "Karthik ImageTest",
                "education.institution": "Bhopal Synthetic Institute of Technology",
                "education.qualification": "Master of Technology",
                "education.department": "Data Analytics",
                "certificate.date": "12/07/2024",
                "certificate.number": "BSIT-MT-2024-310",
                "certificate.issuer": "Dean of Academics",
                "person.date_of_birth": None,
            },
        },
        {
            "doc_id": "cert_course_image",
            "path": "data/synthetic/certificate/files/cert_course_image.pdf",
            "kind": "professional_course_ocr",
            "expected_input_format": "pdf_image",
            "expected_document_type": "certificate",
            "expected_fields": {
                "person.name": "Priya SafetyTest",
                "education.institution": None,
                "education.qualification": "Workplace Safety and Compliance",
                "education.department": None,
                "certificate.date": "04/03/2025",
                "certificate.number": None,
                "certificate.issuer": "Deccan Safety Council",
                "person.date_of_birth": None,
            },
        },
        {
            "doc_id": "cert_guardrail_unlabelled_date",
            "path": "data/synthetic/certificate/files/cert_guardrail_unlabelled_date.pdf",
            "kind": "date_and_signatory_guardrail",
            "expected_input_format": "pdf_text",
            "expected_document_type": "certificate",
            "expected_manual_review": True,
            "expected_fields": {
                "person.name": "Neha GuardrailTest",
                "education.institution": "Deccan Demo Institute",
                "education.qualification": "Applied AI Workshop",
                "education.department": None,
                "certificate.date": "15/09/2023",
                "certificate.number": None,
                "certificate.issuer": "Dr. Ashok Signatory",
                "person.date_of_birth": None,
            },
        },
    ]

    gt_path = OUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    readme_lines = [
        "# Synthetic Certificate PDF Fixtures (`data/synthetic/certificate/`)",
        "",
        "Frozen Prompt 22 synthetic certificate fixtures covering educational degrees, diploma/marksheets, "
        "professional course certificates, with/without department, with/without serial numbers, text-layer PDFs, "
        "image-only OCR PDFs, and date/signatory guardrails.",
        "",
        "Generated via `scripts/generate_certificate_fixtures.py` and frozen in `CHECKSUMS.sha256` before evaluation.",
        "",
        "| Fixture | Kind | Format |",
        "|---|---|---|",
    ]
    for g in ground_truth:
        readme_lines.append(
            f"| `{Path(g['path']).name}` | `{g['kind']}` | `{g['expected_input_format']}` |"
        )
    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    tracked = [p_deg_text, p_dip_text, p_course_text, p_deg_img, p_course_img, p_guardrail, gt_path, readme_path]
    checksum_path = OUT_DIR / "CHECKSUMS.sha256"
    checksum_path.write_text(
        "\n".join(f"{_sha256(p)}  {p.as_posix()}" for p in tracked) + "\n",
        encoding="utf-8",
    )
    print("Generated", len(tracked), "files and froze CHECKSUMS.sha256")
    print(checksum_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
