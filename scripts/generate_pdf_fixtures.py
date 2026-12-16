"""Generate and freeze deterministic synthetic PDF fixtures under data/synthetic/pdf/.

Uses synthetic identities and existing synthetic PNGs only. Never reads private datasets.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import pypdf
from PIL import Image

OUT_DIR = Path("data/synthetic/pdf")
FILES_DIR = OUT_DIR / "files"


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf_from_pages(pages: list[list[str]]) -> bytes:
    """Create a deterministic PDF 1.4 byte stream with embedded Helvetica text lines."""
    # Object numbering:
    # 1: Catalog, 2: Pages, 3: Font, then pairs (Page obj, Content stream obj) per page.
    objects: list[bytes] = []
    page_ids: list[int] = []

    if pages:
        for i in range(len(pages)):
            page_ids.append(4 + i * 2)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, lines in enumerate(pages):
        page_obj_num = 4 + idx * 2
        content_obj_num = page_obj_num + 1
        stream_cmds = ["BT", "/F1 13 Tf"]
        y = 750
        for ln in lines:
            stream_cmds.append(f"1 0 0 1 54 {y} Tm ({_pdf_escape(ln)}) Tj")
            y -= 24
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1", errors="replace")

        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_num} 0 R >>"
        ).encode("ascii")
        content_dict = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream"
        )
        objects.append(page_dict)
        objects.append(content_dict)

    buf = BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def _image_to_pdf_bytes(img_path: Path) -> bytes:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        buf = BytesIO()
        rgb.save(buf, format="PDF", resolution=150.0)
        return buf.getvalue()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Text-layer Aadhaar
    p_text_aadhaar = FILES_DIR / "pdf_text_aadhaar.pdf"
    p_text_aadhaar.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC PDF FIXTURE - INVALID TEST DOCUMENT ONLY",
                "Government of India",
                "Unique Identification Demo Authority",
                "Aarav Testuser",
                "DOB: 14/05/1992",
                "Male",
                "9990 0000 0011",
            ]
        ])
    )

    # 2. Text-layer PAN
    p_text_pan = FILES_DIR / "pdf_text_pan.pdf"
    p_text_pan.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC PDF FIXTURE - INVALID TEST CARD ONLY",
                "INCOME TAX DEPARTMENT",
                "GOVT. OF INDIA",
                "Permanent Account Number",
                "ABCDE1234F",
                "Name",
                "ROHAN TESTCARD",
                "Father's Name",
                "SURESH TESTCARD",
                "Date of Birth",
                "18/07/1991",
            ]
        ])
    )

    # 3. Text-layer Resume
    p_text_resume = FILES_DIR / "pdf_text_resume.pdf"
    p_text_resume.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC PDF RESUME FIXTURE - NOT A REAL PERSON",
                "Kavya Pdfdemo",
                "Phone: +91 9811223344",
                "Email: kavya.pdf@example.org",
                "12 Lotus Enclave, Jaipur 302001",
                "WORK EXPERIENCE",
                "Lead ML Engineer at Aravalli Data Labs Pvt Ltd (4 years)",
                "EDUCATION",
                "M.Tech in Computer Science",
                "Jaipur Synthetic Institute",
            ]
        ])
    )

    # 4-6. Image-only PDFs from existing synthetic PNGs
    p_img_aadhaar = FILES_DIR / "pdf_image_aadhaar.pdf"
    p_img_aadhaar.write_bytes(_image_to_pdf_bytes(Path("data/synthetic/images/synth_001.png")))

    p_img_pan = FILES_DIR / "pdf_image_pan.pdf"
    p_img_pan.write_bytes(_image_to_pdf_bytes(Path("data/synthetic/multidoc/images/pan_001.png")))

    p_img_resume = FILES_DIR / "pdf_image_resume.pdf"
    p_img_resume.write_bytes(_image_to_pdf_bytes(Path("data/synthetic/multidoc/images/resume_001.png")))

    # 7. Multi-page PDF (2 pages: page 1 Priya Demofixture, page 2 ignored decoy)
    p_multipage = FILES_DIR / "pdf_multipage_aadhaar.pdf"
    p_multipage.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC MULTI-PAGE PDF PAGE 1 - TEST DATA ONLY",
                "Government of India",
                "Priya Demofixture",
                "DOB: 22/11/1988",
                "Female",
                "9990 0000 0024",
            ],
            [
                "SYNTHETIC PAGE 2 SHOULD NOT BE PROCESSED",
                "Aarav Ignoredpage",
                "DOB: 01/01/1980",
                "Male",
                "9990 0000 0030",
            ],
        ])
    )

    # 8. Mixed sparse text banner + embedded synthetic scan image
    p_mixed = FILES_DIR / "pdf_mixed_text_and_image.pdf"
    img_reader = pypdf.PdfReader(BytesIO(_image_to_pdf_bytes(Path("data/synthetic/images/synth_002.png"))))
    hdr_reader = pypdf.PdfReader(BytesIO(_build_minimal_pdf_from_pages([["SYNTHETIC MIXED PDF SCAN - PAGE 1"]])))
    mixed_page = img_reader.pages[0]
    mixed_page.merge_page(hdr_reader.pages[0])
    mixed_writer = pypdf.PdfWriter()
    mixed_writer.add_page(mixed_page)
    buf_mixed = BytesIO()
    mixed_writer.write(buf_mixed)
    p_mixed.write_bytes(buf_mixed.getvalue())

    # 9. Encrypted PDF
    p_encrypted = FILES_DIR / "pdf_encrypted.pdf"
    enc_writer = pypdf.PdfWriter()
    enc_reader = pypdf.PdfReader(BytesIO(p_text_aadhaar.read_bytes()))
    enc_writer.append_pages_from_reader(enc_reader)
    enc_writer.encrypt("synthetic-test-only")
    buf_enc = BytesIO()
    enc_writer.write(buf_enc)
    p_encrypted.write_bytes(buf_enc.getvalue())

    # 10. Malformed / corrupt PDF
    p_corrupt = FILES_DIR / "pdf_corrupt.pdf"
    p_corrupt.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Corrupt /XRef\n%%EOF\n")

    # 11. Zero-page PDF
    p_zero = FILES_DIR / "pdf_zeropage.pdf"
    p_zero.write_bytes(_build_minimal_pdf_from_pages([]))

    ground_truth = [
        {
            "doc_id": "pdf_text_aadhaar",
            "path": "data/synthetic/pdf/files/pdf_text_aadhaar.pdf",
            "kind": "text_layer",
            "expected_http_status": 200,
            "expected_input_format": "pdf_text",
            "expected_document_type": "aadhaar",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Aarav Testuser",
                "person.date_of_birth": "14/05/1992",
                "person.gender": "Male",
                "identity.aadhaar_number": "999000000011",
            },
        },
        {
            "doc_id": "pdf_text_pan",
            "path": "data/synthetic/pdf/files/pdf_text_pan.pdf",
            "kind": "text_layer",
            "expected_http_status": 200,
            "expected_input_format": "pdf_text",
            "expected_document_type": "pan",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": False,
            "expected_fields": {
                "identity.pan_number": "ABCDE1234F",
                "person.name": "ROHAN TESTCARD",
                "person.fathers_name": "SURESH TESTCARD",
                "person.date_of_birth": "18/07/1991",
            },
        },
        {
            "doc_id": "pdf_text_resume",
            "path": "data/synthetic/pdf/files/pdf_text_resume.pdf",
            "kind": "text_layer",
            "expected_http_status": 200,
            "expected_input_format": "pdf_text",
            "expected_document_type": "resume",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": True,
            "expected_fields": {
                "person.name": "Kavya Pdfdemo",
                "person.phone": "+91 9811223344",
                "person.email": "kavya.pdf@example.org",
                "person.address": "12 Lotus Enclave, Jaipur 302001",
                "employment.designation": "Lead ML Engineer",
                "employment.company": "Aravalli Data Labs Pvt Ltd",
                "employment.experience": "4 years",
                "education.qualification": "M.Tech",
                "education.department": "Computer Science",
                "education.institution": "Jaipur Synthetic Institute",
            },
        },
        {
            "doc_id": "pdf_image_aadhaar",
            "path": "data/synthetic/pdf/files/pdf_image_aadhaar.pdf",
            "kind": "image_only",
            "expected_http_status": 200,
            "expected_input_format": "pdf_image",
            "expected_document_type": "aadhaar",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Aarav Testuser",
                "person.date_of_birth": "14/05/1992",
                "person.gender": "Male",
                "identity.aadhaar_number": "999000000011",
            },
        },
        {
            "doc_id": "pdf_image_pan",
            "path": "data/synthetic/pdf/files/pdf_image_pan.pdf",
            "kind": "image_only",
            "expected_http_status": 200,
            "expected_input_format": "pdf_image",
            "expected_document_type": "pan",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": False,
            "expected_fields": {
                "identity.pan_number": "ABCDE1234F",
                "person.name": "Rohan Demoplayer",
                "person.fathers_name": "Suresh Demoplayer",
                "person.date_of_birth": "18/07/1991",
            },
        },
        {
            "doc_id": "pdf_image_resume",
            "path": "data/synthetic/pdf/files/pdf_image_resume.pdf",
            "kind": "image_only",
            "expected_http_status": 200,
            "expected_input_format": "pdf_image",
            "expected_document_type": "resume",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": True,
            "expected_fields": {
                "person.name": "Aditi Sampleperson",
                "person.address": "42 MG Road, Pune, Maharashtra 411001",
                "person.phone": "+91 9876543210",
                "person.email": "aditi.sample@example.org",
                "person.date_of_birth": "12/09/1995",
                "person.gender": "Female",
                "employment.designation": "Senior Backend Engineer",
                "employment.company": "Nimbus Cloud Solutions Pvt Ltd",
                "employment.experience": "5 years",
                "education.qualification": "B.Tech",
                "education.department": "Computer Science",
                "education.institution": "Pune Institute of Demo Technology",
            },
        },
        {
            "doc_id": "pdf_multipage_aadhaar",
            "path": "data/synthetic/pdf/files/pdf_multipage_aadhaar.pdf",
            "kind": "text_layer_multipage",
            "expected_http_status": 200,
            "expected_input_format": "pdf_text",
            "expected_document_type": "aadhaar",
            "expected_page_count": 2,
            "expected_pages_processed": 1,
            "expected_manual_review": True,
            "expected_status": "partial",
            "expected_review_reason": "multipage_pdf_page1_only",
            "expected_fields": {
                "person.name": "Priya Demofixture",
                "person.date_of_birth": "22/11/1988",
                "person.gender": "Female",
                "identity.aadhaar_number": "999000000024",
            },
        },
        {
            "doc_id": "pdf_mixed_text_and_image",
            "path": "data/synthetic/pdf/files/pdf_mixed_text_and_image.pdf",
            "kind": "mixed_text_and_image",
            "expected_http_status": 200,
            "expected_input_format": "pdf_image",
            "expected_document_type": "aadhaar",
            "expected_page_count": 1,
            "expected_pages_processed": 1,
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Priya Demofixture",
                "person.date_of_birth": "22/11/1988",
                "person.gender": "Female",
                "identity.aadhaar_number": "999000000024",
            },
        },
        {
            "doc_id": "pdf_encrypted",
            "path": "data/synthetic/pdf/files/pdf_encrypted.pdf",
            "kind": "encrypted_reject",
            "expected_http_status": 422,
            "expected_status": "invalid_pdf",
            "expected_fields": {},
        },
        {
            "doc_id": "pdf_corrupt",
            "path": "data/synthetic/pdf/files/pdf_corrupt.pdf",
            "kind": "corrupt_reject",
            "expected_http_status": 422,
            "expected_status": "invalid_pdf",
            "expected_fields": {},
        },
        {
            "doc_id": "pdf_zeropage",
            "path": "data/synthetic/pdf/files/pdf_zeropage.pdf",
            "kind": "zeropage_reject",
            "expected_http_status": 422,
            "expected_status": "invalid_pdf",
            "expected_fields": {},
        },
    ]

    gt_path = OUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    readme_path = OUT_DIR / "README.md"
    readme_lines = [
        "# Synthetic PDF Fixtures (`data/synthetic/pdf/`)",
        "",
        "Deterministic, strictly synthetic single-page, multi-page, mixed, encrypted, corrupt, and zero-page PDF fixtures.",
        "Generated via `scripts/generate_pdf_fixtures.py` using fictional values and existing synthetic PNGs only.",
        "",
        "| Fixture | Kind | Expected Route / Result |",
        "|---|---|---|",
    ]
    for g in ground_truth:
        readme_lines.append(
            f"| `{Path(g['path']).name}` | `{g['kind']}` | HTTP {g['expected_http_status']} / "
            f"`{g.get('expected_input_format', g.get('expected_status'))}` |"
        )
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    tracked = [
        p_text_aadhaar,
        p_text_pan,
        p_text_resume,
        p_img_aadhaar,
        p_img_pan,
        p_img_resume,
        p_multipage,
        p_mixed,
        p_encrypted,
        p_corrupt,
        p_zero,
        gt_path,
        readme_path,
    ]
    checksum_path = OUT_DIR / "CHECKSUMS.sha256"
    checksum_path.write_text(
        "\n".join(f"{_sha256(p)}  {p.as_posix()}" for p in tracked) + "\n",
        encoding="utf-8",
    )
    print("Generated", len(tracked), "files and froze CHECKSUMS.sha256")
    print(checksum_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
