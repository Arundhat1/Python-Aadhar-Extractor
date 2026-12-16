"""Generate and freeze deterministic multi-page synthetic PDF fixtures under data/synthetic/pdf_multipage/.

Uses synthetic identities only. Never reads private datasets.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

OUT_DIR = Path("data/synthetic/pdf_multipage")
FILES_DIR = OUT_DIR / "files"


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_text_stream(lines: list[str]) -> bytes:
    if not lines:
        return b""
    cmds = ["BT", "/F1 13 Tf"]
    y = 750
    for ln in lines:
        cmds.append(f"1 0 0 1 54 {y} Tm ({_pdf_escape(ln)}) Tj")
        y -= 24
    cmds.append("ET")
    return ("\n".join(cmds) + "\n").encode("latin-1", errors="replace")


def _assemble_pdf(objects: list[bytes]) -> bytes:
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


def _build_minimal_pdf_from_pages(pages: list[list[str]]) -> bytes:
    """Create a deterministic PDF 1.4 byte stream with embedded Helvetica text lines per page."""
    objects: list[bytes] = []
    page_ids = [4 + i * 2 for i in range(len(pages))]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, lines in enumerate(pages):
        page_obj_num = 4 + idx * 2
        content_obj_num = page_obj_num + 1
        stream_bytes = _make_text_stream(lines)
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

    return _assemble_pdf(objects)


def _build_page2_render_failure_pdf(page1_lines: list[str], page3_lines: list[str]) -> bytes:
    """Build a valid 3-page PDF whose page 2 has MediaBox [0 0 0 0], failing PDFium rasterization."""
    s1 = _make_text_stream(page1_lines)
    s3 = _make_text_stream(page3_lines)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R 6 0 R 8 0 R] /Count 3 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        f"<< /Length {len(s1)} >>\nstream\n".encode("ascii") + s1 + b"endstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 0 0] /Contents 7 0 R >>",
        b"<< /Length 0 >>\nstream\nendstream",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 9 0 R >>",
        f"<< /Length {len(s3)} >>\nstream\n".encode("ascii") + s3 + b"endstream",
    ]
    return _assemble_pdf(objects)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Two-page Resume PDF
    p_res_2 = FILES_DIR / "mp_resume_2page.pdf"
    p_res_2.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC MULTI-PAGE RESUME - NOT A REAL PERSON",
                "Ananya Testdemo",
                "Phone: +91 9822113344",
                "Email: ananya.test@example.org",
                "24 Ridge Road, Pune 411001",
                "WORK EXPERIENCE",
                "Senior Backend Engineer at Sahyadri Cloud Systems Pvt Ltd (5 years)",
            ],
            [
                "EDUCATION",
                "B.Tech in Computer Engineering",
                "Pune Synthetic Institute of Technology",
            ],
        ])
    )

    # 2. Three-page Resume PDF
    p_res_3 = FILES_DIR / "mp_resume_3page.pdf"
    p_res_3.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC THREE-PAGE RESUME - NOT A REAL PERSON",
                "Vikram Sampledev",
                "Phone: +91 9833445566",
                "Email: vikram.sample@example.org",
                "18 Lake View, Bengaluru 560001",
            ],
            [
                "WORK EXPERIENCE",
                "Lead Data Engineer at Narmada Analytics Pvt Ltd (6 years)",
            ],
            [
                "EDUCATION",
                "M.Tech in Data Science",
                "Bengaluru Demo Engineering College",
            ],
        ])
    )

    # 3. Resume with fields distributed across pages (explicit page provenance test)
    p_res_dist = FILES_DIR / "mp_resume_distributed.pdf"
    p_res_dist.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC DISTRIBUTED RESUME - NOT A REAL PERSON",
                "Meera Distributed",
                "Phone: +91 9844556677",
                "Email: meera.dist@example.org",
                "9 Hill Street, Hyderabad 500001",
            ],
            [
                "PROFESSIONAL EXPERIENCE",
                "Principal QA Engineer at Deccan Software Works Ltd (7 years)",
            ],
            [
                "ACADEMIC EDUCATION",
                "M.Sc in Applied Mathematics",
                "Hyderabad Synthetic University",
            ],
        ])
    )

    # 4. Resume with repeated matching field AND conflicting fields across pages
    p_res_conflict = FILES_DIR / "mp_resume_conflict.pdf"
    p_res_conflict.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC CONFLICT RESUME - NOT A REAL PERSON",
                "Karthik ConflictTest",
                "Phone: +91 9855667788",
                "Email: karthik.conflict@example.org",
                "WORK EXPERIENCE",
                "Software Engineer at Kaveri Tech Solutions Pvt Ltd (3 years)",
                "EDUCATION",
                "B.E. in Information Science",
                "Mysuru Synthetic College",
            ],
            [
                "ADDITIONAL EXPERIENCE",
                "Phone: +91 9855667788",
                "Email: karthik.alt@example.org",
                "Staff Architect at Tungabhadra AI Labs Pvt Ltd (8 years)",
            ],
        ])
    )

    # 5. Two-page Aadhaar PDF (page 1 only)
    p_aadhaar_2 = FILES_DIR / "mp_aadhaar_2page.pdf"
    p_aadhaar_2.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC MULTI-PAGE AADHAAR FIXTURE - TEST CARD ONLY",
                "Government of India",
                "Aarav MultipageDemo",
                "DOB: 11/03/1993",
                "Male",
                "9990 0000 0011",
            ],
            [
                "SYNTHETIC PAGE 2 DECOY AADHAAR - SHOULD NOT BE PROCESSED",
                "Government of India",
                "Decoy PersonTwo",
                "DOB: 22/08/1988",
                "Female",
                "9990 0000 0024",
            ],
        ])
    )

    # 6. Two-page PAN PDF (page 1 only)
    p_pan_2 = FILES_DIR / "mp_pan_2page.pdf"
    p_pan_2.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC MULTI-PAGE PAN FIXTURE - TEST CARD ONLY",
                "INCOME TAX DEPARTMENT",
                "GOVT. OF INDIA",
                "Permanent Account Number",
                "FGHIJ5678K",
                "Name",
                "PRIYA MULTIPANDEMO",
                "Father's Name",
                "RAJESH MULTIPANDEMO",
                "Date of Birth",
                "09/11/1990",
            ],
            [
                "SYNTHETIC PAGE 2 DECOY PAN - SHOULD NOT BE PROCESSED",
                "INCOME TAX DEPARTMENT",
                "GOVT. OF INDIA",
                "LMNOP4321Q",
                "Name",
                "DECOY SECONDPAGE",
                "Father's Name",
                "DECOY FATHER",
                "Date of Birth",
                "01/01/1985",
            ],
        ])
    )

    # 7. Multi-page Resume PDF with an empty page (Page 2 blank)
    p_empty_page = FILES_DIR / "mp_resume_with_empty_page.pdf"
    p_empty_page.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC RESUME WITH EMPTY PAGE - NOT A REAL PERSON",
                "Ritu BlankpageDemo",
                "Phone: +91 9866778899",
                "Email: ritu.blank@example.org",
            ],
            [],
            [
                "WORK EXPERIENCE",
                "Data Analyst at Sabarmati Insights Pvt Ltd (4 years)",
                "EDUCATION",
                "B.Sc in Statistics",
                "Ahmedabad Synthetic Institute",
            ],
        ])
    )

    # 8. Multi-page Resume PDF with deterministic Page 2 render failure
    p_render_fail = FILES_DIR / "mp_resume_with_page2_render_failure.pdf"
    p_render_fail.write_bytes(
        _build_page2_render_failure_pdf(
            [
                "SYNTHETIC RESUME WITH PAGE 2 RENDER FAILURE - TEST DATA ONLY",
                "Suresh PartialDemo",
                "Phone: +91 9877889900",
                "Email: suresh.partial@example.org",
                "WORK EXPERIENCE",
                "Cloud Engineer at Vindhya Systems Pvt Ltd (5 years)",
            ],
            [
                "EDUCATION",
                "M.Tech in Software Engineering",
                "Bhopal Demo Technical Institute",
            ],
        )
    )

    # 9. Multi-page PDF with irrelevant/unknown text page
    p_irrelevant = FILES_DIR / "mp_resume_with_irrelevant_page.pdf"
    p_irrelevant.write_bytes(
        _build_minimal_pdf_from_pages([
            [
                "SYNTHETIC RESUME WITH IRRELEVANT PAGE - NOT A REAL PERSON",
                "Deepa AppendixDemo",
                "Phone: +91 9888990011",
                "Email: deepa.appendix@example.org",
                "WORK EXPERIENCE",
                "MLOps Engineer at Konkan Compute Pvt Ltd (3 years)",
                "EDUCATION",
                "B.Tech in Electronics",
                "Nagpur Synthetic Institute",
            ],
            [
                "APPENDIX B: TRAVEL REIMBURSEMENT POLICY",
                "All mileage claims must be submitted before Friday noon.",
                "Standard stationery receipts require departmental signoff.",
            ],
        ])
    )

    ground_truth = [
        {
            "doc_id": "mp_resume_2page",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_2page.pdf",
            "scenario": "two_page_resume",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 2,
            "expected_pages_processed": 2,
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Ananya Testdemo",
                "person.phone": "+91 9822113344",
                "person.email": "ananya.test@example.org",
                "employment.designation": "Senior Backend Engineer",
                "employment.company": "Sahyadri Cloud Systems Pvt Ltd",
                "employment.experience": "5 years",
                "education.qualification": "B.Tech in Computer Engineering",
                "education.institution": "Pune Synthetic Institute of Technology",
            },
            "expected_source_pages": {
                "person.name": 1,
                "person.phone": 1,
                "person.email": 1,
                "employment.company": 1,
                "education.qualification": 2,
                "education.institution": 2,
            },
        },
        {
            "doc_id": "mp_resume_3page",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_3page.pdf",
            "scenario": "three_page_resume",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 3,
            "expected_pages_processed": 3,
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Vikram Sampledev",
                "person.phone": "+91 9833445566",
                "person.email": "vikram.sample@example.org",
                "employment.designation": "Lead Data Engineer",
                "employment.company": "Narmada Analytics Pvt Ltd",
                "employment.experience": "6 years",
                "education.qualification": "M.Tech in Data Science",
                "education.institution": "Bengaluru Demo Engineering College",
            },
            "expected_source_pages": {
                "person.name": 1,
                "employment.company": 2,
                "education.institution": 3,
            },
        },
        {
            "doc_id": "mp_resume_distributed",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_distributed.pdf",
            "scenario": "resume_fields_distributed_across_pages",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 3,
            "expected_pages_processed": 3,
            "expected_manual_review": False,
            "expected_fields": {
                "person.name": "Meera Distributed",
                "person.phone": "+91 9844556677",
                "person.email": "meera.dist@example.org",
                "employment.designation": "Principal QA Engineer",
                "employment.company": "Deccan Software Works Ltd",
                "employment.experience": "7 years",
                "education.qualification": "M.Sc in Applied Mathematics",
                "education.institution": "Hyderabad Synthetic University",
            },
            "expected_source_pages": {
                "person.name": 1,
                "person.phone": 1,
                "person.email": 1,
                "employment.designation": 2,
                "employment.company": 2,
                "employment.experience": 2,
                "education.qualification": 3,
                "education.institution": 3,
            },
        },
        {
            "doc_id": "mp_resume_conflict",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_conflict.pdf",
            "scenario": "resume_repeated_and_conflicting_fields",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 2,
            "expected_pages_processed": 2,
            "expected_manual_review": True,
            "expected_conflicting_fields": ["person.email", "employment.company", "employment.designation"],
            "expected_non_conflicting_fields": ["person.phone"],
            "expected_fields": {
                "person.name": "Karthik ConflictTest",
                "person.phone": "+91 9855667788",
                "person.email": "karthik.conflict@example.org",
                "employment.company": "Kaveri Tech Solutions Pvt Ltd",
                "education.institution": "Mysuru Synthetic College",
            },
        },
        {
            "doc_id": "mp_aadhaar_2page",
            "path": "data/synthetic/pdf_multipage/files/mp_aadhaar_2page.pdf",
            "scenario": "two_page_aadhaar_page1_only",
            "expected_document_type": "aadhaar",
            "expected_input_format": "pdf_text",
            "expected_page_count": 2,
            "expected_pages_processed": 1,
            "expected_status": "partial",
            "expected_manual_review": True,
            "expected_review_reason": "multipage_pdf_page1_only",
            "expected_fields": {
                "person.name": "Aarav MultipageDemo",
                "person.date_of_birth": "11/03/1993",
                "person.gender": "Male",
                "identity.aadhaar_number": "999000000011",
            },
        },
        {
            "doc_id": "mp_pan_2page",
            "path": "data/synthetic/pdf_multipage/files/mp_pan_2page.pdf",
            "scenario": "two_page_pan_page1_only",
            "expected_document_type": "pan",
            "expected_input_format": "pdf_text",
            "expected_page_count": 2,
            "expected_pages_processed": 1,
            "expected_status": "partial",
            "expected_manual_review": True,
            "expected_review_reason": "multipage_pdf_page1_only",
            "expected_fields": {
                "identity.pan_number": "FGHIJ5678K",
                "person.name": "PRIYA MULTIPANDEMO",
                "person.father_name": "RAJESH MULTIPANDEMO",
                "person.date_of_birth": "09/11/1990",
            },
        },
        {
            "doc_id": "mp_resume_with_empty_page",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_with_empty_page.pdf",
            "scenario": "multipage_resume_with_empty_page",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 3,
            "expected_pages_processed": 2,
            "expected_status": "partial",
            "expected_manual_review": True,
            "expected_review_reason": "empty_pdf_page",
            "expected_fields": {
                "person.name": "Ritu BlankpageDemo",
                "person.phone": "+91 9866778899",
                "person.email": "ritu.blank@example.org",
                "employment.company": "Sabarmati Insights Pvt Ltd",
                "education.institution": "Ahmedabad Synthetic Institute",
            },
            "expected_source_pages": {
                "person.name": 1,
                "employment.company": 3,
                "education.institution": 3,
            },
        },
        {
            "doc_id": "mp_resume_with_page2_render_failure",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_with_page2_render_failure.pdf",
            "scenario": "multipage_resume_with_page2_render_failure",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 3,
            "expected_pages_processed": 2,
            "expected_status": "partial",
            "expected_manual_review": True,
            "expected_review_reason": "partial_pdf_page_failure",
            "expected_fields": {
                "person.name": "Suresh PartialDemo",
                "person.phone": "+91 9877889900",
                "person.email": "suresh.partial@example.org",
                "employment.company": "Vindhya Systems Pvt Ltd",
                "education.institution": "Bhopal Demo Technical Institute",
            },
            "expected_source_pages": {
                "person.name": 1,
                "employment.company": 1,
                "education.institution": 3,
            },
        },
        {
            "doc_id": "mp_resume_with_irrelevant_page",
            "path": "data/synthetic/pdf_multipage/files/mp_resume_with_irrelevant_page.pdf",
            "scenario": "multipage_resume_with_irrelevant_text_page",
            "expected_document_type": "resume",
            "expected_input_format": "pdf_text",
            "expected_page_count": 2,
            "expected_pages_processed": 2,
            "expected_fields": {
                "person.name": "Deepa AppendixDemo",
                "person.phone": "+91 9888990011",
                "person.email": "deepa.appendix@example.org",
                "employment.company": "Konkan Compute Pvt Ltd",
                "education.institution": "Nagpur Synthetic Institute",
            },
        },
    ]

    gt_path = OUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    readme_lines = [
        "# Multi-Page Synthetic PDF Fixtures (`data/synthetic/pdf_multipage/`)",
        "",
        "Frozen Prompt 21 deterministic synthetic fixtures covering 2-page/3-page Resumes, distributed fields, "
        "duplicate/conflicting fields across pages, 2-page Aadhaar & PAN (page 1 only), blank page, deterministic "
        "page-2 render failure (`MediaBox [0 0 0 0]`), and irrelevant-text appendix page.",
        "",
        "Generated once via `scripts/generate_multipage_pdf_fixtures.py` and frozen with `CHECKSUMS.sha256` before evaluation.",
        "",
        "| Fixture | Scenario | Expected Type | Pages (Processed/Total) |",
        "|---|---|---|---|",
    ]
    for g in ground_truth:
        readme_lines.append(
            f"| `{Path(g['path']).name}` | `{g['scenario']}` | `{g['expected_document_type']}` | "
            f"{g['expected_pages_processed']}/{g['expected_page_count']} |"
        )
    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    tracked = [
        p_res_2,
        p_res_3,
        p_res_dist,
        p_res_conflict,
        p_aadhaar_2,
        p_pan_2,
        p_empty_page,
        p_render_fail,
        p_irrelevant,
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
