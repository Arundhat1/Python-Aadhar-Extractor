"""Unit and integration tests for OCR geometry, layout reconstruction, PAN, and Resume."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.document_ai import LazyGlinerManager, extract_document_from_bytes
from src.extraction.pan import extract_pan_fields
from src.ocr.layout import reconstruct_resume_layout
from src.ocr.tesseract_engine import OcrLine, OcrToken, run_structured_ocr
from src.preprocessing.image_processing import load_image_from_path, preprocess_for_full_ocr
from src.semantic.experimental_combined import (
    CombinedSemanticExtractor,
    DeterministicSemanticBaseline,
)
from src.semantic.experimental_gliner import GlinerConfig, GlinerSemanticExtractor


def _line(
    text: str,
    bbox: tuple[int, int, int, int],
    block_num: int = 1,
    conf: float = 92.0,
) -> OcrLine:
    return OcrLine(
        text=text,
        mean_conf=conf,
        bbox=bbox,
        tokens=(),
        block_num=block_num,
        par_num=1,
        line_num=1,
    )


def test_run_structured_ocr_preserves_geometry_and_blocks() -> None:
    bgr = load_image_from_path(Path("data/synthetic/multidoc/images/pan_001.png"))
    gray, _ = preprocess_for_full_ocr(bgr)
    doc = run_structured_ocr(gray, psm=3)
    assert doc.image_width == gray.shape[1]
    assert doc.image_height == gray.shape[0]
    assert len(doc.blocks) >= 1
    assert len(doc.lines) >= 5
    assert len(doc.tokens) >= 10
    assert all(len(ln.bbox) == 4 and ln.bbox[2] > ln.bbox[0] for ln in doc.lines)


def test_resume_layout_keeps_single_column_intact() -> None:
    single = [
        _line("Aditi Sampleperson", (40, 80, 274, 104), block_num=1),
        _line("Address: 42 MG Road, Pune, Maharashtra 411001", (40, 126, 531, 145), block_num=2),
        _line("Phone: +91 9876543210", (42, 164, 280, 180), block_num=2),
        _line("Email: aditi.sample@example.org", (42, 202, 367, 222), block_num=2),
        _line("EDUCATION", (42, 250, 166, 266), block_num=3),
        _line("Qualification: B.Tech", (42, 290, 239, 310), block_num=3),
    ]
    layout = reconstruct_resume_layout(single)
    assert layout.mode == "single_column"
    assert layout.column_count == 1
    assert [ln.text for ln in layout.lines] == [ln.text for ln in single]


def test_resume_layout_reconstructs_two_and_three_columns_with_full_width_header() -> None:
    # Wide merged line simulating Tesseract merging two side-by-side column tokens on row 1
    t1 = OcrToken("CONTACT", 95.0, 40, 130, 110, 20, 1, 1, 1, 1)
    t2 = OcrToken("EXPERIENCE", 95.0, 520, 130, 140, 20, 1, 1, 1, 2)
    merged_row = OcrLine("CONTACT EXPERIENCE", 95.0, (40, 130, 660, 150), (t1, t2), 1, 1, 1)

    lines = [
        _line("PRIYA TESTDEV - SENIOR ENGINEER", (120, 40, 860, 68), block_num=1),
        merged_row,
        _line("Phone: +91 9822011223", (40, 175, 290, 195), block_num=2),
        _line("Email: priya@example.org", (40, 215, 295, 235), block_num=2),
        _line("ML Engineer", (520, 175, 680, 195), block_num=3),
        _line("Acme AI Labs Pvt Ltd", (520, 215, 760, 235), block_num=3),
        _line("EDUCATION", (840, 130, 970, 150), block_num=4),
        _line("B.Tech Computer Science", (840, 175, 1060, 195), block_num=4),
    ]
    layout = reconstruct_resume_layout(lines)
    assert layout.mode == "multi_column"
    assert layout.column_count == 3
    assert layout.blocks[0].is_full_width is True
    ordered_texts = [ln.text for ln in layout.lines]
    assert ordered_texts == [
        "PRIYA TESTDEV - SENIOR ENGINEER",
        "CONTACT",
        "Phone: +91 9822011223",
        "Email: priya@example.org",
        "EXPERIENCE",
        "ML Engineer",
        "Acme AI Labs Pvt Ltd",
        "EDUCATION",
        "B.Tech Computer Science",
    ]


def test_pan_spatial_handles_stacked_right_adjacent_spaced_and_ocr_invalid() -> None:
    # Stacked next-line labels + spaced PAN + Issue Date distraction
    stacked = [
        _line("INCOME TAX DEPARTMENT", (40, 30, 420, 55), block_num=1),
        _line("Permanent Account Number Card", (40, 80, 430, 102), block_num=1),
        _line("ABCDE 1234 F", (40, 115, 240, 138), block_num=1),
        _line("Issue Date: 01/02/2019", (500, 115, 760, 138), block_num=2),
        _line("Name", (40, 170, 110, 190), block_num=3),
        _line("ROHAN TESTCARD", (42, 200, 290, 222), block_num=3),
        _line("Father's Name", (40, 250, 200, 270), block_num=4),
        _line("SURESH TESTCARD", (42, 280, 310, 302), block_num=4),
        _line("Date of Birth", (40, 330, 180, 350), block_num=5),
        _line("18/07/1991", (42, 360, 190, 382), block_num=5),
    ]
    fields = extract_pan_fields(stacked)
    assert fields["pan_number"].value == "ABCDE1234F"
    assert fields["pan_number"].status == "extracted"
    assert fields["name"].value == "ROHAN TESTCARD"
    assert fields["fathers_name"].value == "SURESH TESTCARD"
    assert fields["dob"].value == "18/07/1991"

    # Unprefixed fallback without Name label must still not crash or steal Father's Name
    no_name_lbl = [
        _line("INCOME TAX DEPARTMENT", (40, 30, 420, 55), block_num=1),
        _line("Permanent Account Number", (40, 80, 430, 102), block_num=1),
        _line("MEERA TESTUSER", (40, 150, 280, 172), block_num=2),
        _line("Father's Name", (40, 200, 200, 220), block_num=3),
        _line("RAJESH TESTUSER", (40, 230, 300, 252), block_num=3),
        _line("Date of Birth: 04/11/1986", (40, 280, 320, 302), block_num=4),
        _line("PAN: ABCDEO234F", (40, 330, 280, 352), block_num=5),
    ]
    f2 = extract_pan_fields(no_name_lbl)
    assert f2["name"].value == "MEERA TESTUSER"
    assert f2["fathers_name"].value == "RAJESH TESTUSER"
    assert f2["pan_number"].status == "rejected_format"
    assert f2["pan_number"].value is None

    # Right-adjacent same-row label-value
    right_adj = [
        _line("Name", (40, 100, 110, 120), block_num=1),
        _line("ANANYA TEST", (200, 100, 370, 120), block_num=1),
        _line("Father's Name", (40, 140, 180, 160), block_num=2),
        _line("VIKRAM TEST", (200, 140, 370, 160), block_num=2),
    ]
    f3 = extract_pan_fields(right_adj)
    assert f3["name"].value == "ANANYA TEST"
    assert f3["fathers_name"].value == "VIKRAM TEST"


def test_deterministic_phone_handles_plus91_and_ignores_aadhaar() -> None:
    det = DeterministicSemanticBaseline()
    res = det.extract("Priya\nPhone: +91 9876543210\nAadhaar: 9990 0000 0024")
    assert res.fields["person.phone"].value == "+91 9876543210"

    aadhaar_only = det.extract("Priya\n9990 0000 0024")
    assert aadhaar_only.fields["person.phone"].value is None


def _load_test_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf")
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def test_end_to_end_two_column_resume_and_unprefixed_pan_images() -> None:
    font = _load_test_font(22, bold=False)
    font_b = _load_test_font(24, bold=True)
    mgr = LazyGlinerManager(
        lambda: GlinerSemanticExtractor(GlinerConfig(device="cpu", local_files_only=True))
    )

    # 1. Two-column Resume PNG processed end-to-end
    img = Image.new("RGB", (1100, 720), "white")
    draw = ImageDraw.Draw(img)
    left = [
        ("PRIYA TESTDEV", font_b),
        ("CONTACT", font_b),
        ("Phone: +91 9822011223", font),
        ("Email: priya.dev@example.org", font),
        ("Pune, Maharashtra 411004", font),
    ]
    right = [
        ("WORK EXPERIENCE", font_b),
        ("ML Engineer at Acme Labs Pvt Ltd", font),
        ("Experience: 4 years", font),
        ("EDUCATION", font_b),
        ("B.Tech in Computer Engineering", font),
        ("College of Engineering Pune", font),
    ]
    for i, (t, f) in enumerate(left):
        draw.text((40, 40 + i * 48), t, fill="black", font=f)
    for i, (t, f) in enumerate(right):
        draw.text((560, 40 + i * 48), t, fill="black", font=f)
    buf = BytesIO()
    img.save(buf, format="PNG")

    res_out = extract_document_from_bytes(buf.getvalue(), filename="two_col.png", gliner_manager=mgr)
    assert res_out.document_type == "resume"
    assert res_out.fields["person.name"].value == "PRIYA TESTDEV"
    assert res_out.fields["person.phone"].value == "+91 9822011223"
    assert res_out.fields["person.email"].value == "priya.dev@example.org"
    assert res_out.fields["person.address"].value == "Pune, Maharashtra 411004"
    assert res_out.fields["employment.designation"].value == "ML Engineer"
    assert res_out.fields["employment.company"].value == "Acme Labs Pvt Ltd"
    assert res_out.fields["employment.experience"].value == "4 years"
    assert res_out.fields["education.qualification"].value == "B.Tech"
    assert res_out.fields["education.department"].value == "Computer Engineering"
    assert res_out.fields["education.institution"].value == "College of Engineering Pune"

    # 2. Unprefixed real-style two-line PAN PNG processed end-to-end without crashing
    pan_img = Image.new("RGB", (860, 540), "white")
    dp = ImageDraw.Draw(pan_img)
    for y, (t, f) in enumerate([
        ("INCOME TAX DEPARTMENT", font_b),
        ("GOVT. OF INDIA", font),
        ("Permanent Account Number Card", font),
        ("ABCDE 1234 F", font_b),
        ("Name", font),
        ("ROHAN TESTCARD", font_b),
        ("Father's Name", font),
        ("SURESH TESTCARD", font_b),
        ("Date of Birth", font),
        ("18/07/1991", font_b),
    ]):
        dp.text((40, 35 + y * 44), t, fill="black", font=f)
    pbuf = BytesIO()
    pan_img.save(pbuf, format="PNG")

    pan_out = extract_document_from_bytes(pbuf.getvalue(), filename="pan_two_line.png", gliner_manager=mgr)
    assert pan_out.document_type == "pan"
    assert pan_out.fields["identity.pan_number"].value == "ABCDE1234F"
    assert pan_out.fields["person.name"].value == "ROHAN TESTCARD"
    assert pan_out.fields["person.fathers_name"].value == "SURESH TESTCARD"
    assert pan_out.fields["person.date_of_birth"].value == "18/07/1991"
