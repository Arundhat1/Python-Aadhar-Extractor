"""Generate and freeze deterministic synthetic Indian Passport fixtures under data/synthetic/passport/.

Independently computes ICAO 9303 check digits (weights 7, 3, 1) and freezes SHA-256
checksums + ground_truth.json before extraction evaluation. Uses synthetic identities only.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("data/synthetic/passport")
FILES_DIR = OUT_DIR / "files"

_WEIGHTS = (7, 3, 1)


def _icao_cd(data: str) -> str:
    total = 0
    for idx, ch in enumerate(data):
        if "0" <= ch <= "9":
            v = ord(ch) - ord("0")
        elif "A" <= ch <= "Z":
            v = ord(ch) - ord("A") + 10
        elif ch == "<":
            v = 0
        else:
            raise ValueError(f"Bad MRZ char: {ch!r}")
        total += v * _WEIGHTS[idx % 3]
    return str(total % 10)


def build_td3_mrz(
    surname: str,
    given_names: str,
    passport_no: str,
    nationality: str,
    dob_yymmdd: str,
    sex: str,
    expiry_yymmdd: str,
    *,
    corrupt_passport_cd: bool = False,
) -> tuple[str, str]:
    name_part = f"{surname.upper().replace(' ', '<')}<<{given_names.upper().replace(' ', '<')}"
    l1 = f"P<IND{name_part}".ljust(44, "<")[:44]

    pp_padded = passport_no.upper().ljust(9, "<")[:9]
    pp_cd = _icao_cd(pp_padded)
    if corrupt_passport_cd:
        pp_cd = str((int(pp_cd) + 1) % 10)
    dob_cd = _icao_cd(dob_yymmdd)
    exp_cd = _icao_cd(expiry_yymmdd)
    opt = "<" * 14
    opt_cd = "<"
    comp_input = f"{pp_padded}{pp_cd}{dob_yymmdd}{dob_cd}{expiry_yymmdd}{exp_cd}{opt}{opt_cd}"
    comp_cd = _icao_cd(comp_input)
    l2 = f"{pp_padded}{pp_cd}{nationality.upper()[:3]}{dob_yymmdd}{dob_cd}{sex.upper()[0]}{expiry_yymmdd}{exp_cd}{opt}{opt_cd}{comp_cd}"
    assert len(l1) == 44 and len(l2) == 44
    return l1, l2


def _build_text_pdf(lines: list[str]) -> bytes:
    cmds = ["BT"]
    y = 745
    for ln in lines:
        esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        is_mrz = ln.startswith("P<") or (len(ln) == 44 and "<" in ln)
        font_cmd = "/F2 9.5 Tf" if is_mrz else "/F1 12 Tf"
        cmds.append(font_cmd)
        cmds.append(f"1 0 0 1 42 {y} Tm ({esc}) Tj")
        y -= 24 if not is_mrz else 18
    cmds.append("ET")
    stream = ("\n".join(cmds) + "\n").encode("latin-1", errors="replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 6 0 R >> >> /Contents 5 0 R >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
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


def _load_font(candidates: tuple[str, ...], size: int):
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def _render_passport_image_pdf(lines: list[str]) -> bytes:
    im = Image.new("RGB", (1750, 1100), "white")
    draw = ImageDraw.Draw(im)
    f_body = _load_font((r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), 28)
    f_mrz = _load_font((r"C:\Windows\Fonts\cour.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"), 34)
    draw.rectangle([(36, 36), (1714, 1064)], outline="black", width=3)
    y = 75
    for ln in lines:
        is_mrz = ln.startswith("P<") or (len(ln) == 44 and "<" in ln)
        draw.text((70, y), ln, font=(f_mrz if is_mrz else f_body), fill="black")
        y += 66 if not is_mrz else 58
    buf = BytesIO()
    im.save(buf, format="PDF", resolution=150.0)
    return buf.getvalue()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Text-layer passport with valid MRZ + multi-part given name
    m1_a, m1_b = build_td3_mrz("VERMA", "AARAV KUMAR", "Z9876543", "IND", "920514", "M", "310810")
    p1 = FILES_DIR / "passport_valid_mrz_text.pdf"
    p1.write_bytes(
        _build_text_pdf([
            "SYNTHETIC INDIAN PASSPORT - INVALID TEST DOCUMENT",
            "REPUBLIC OF INDIA",
            "Passport No.: Z9876543",
            "Surname: VERMA",
            "Given Name(s): AARAV KUMAR",
            "Nationality: INDIAN",
            "Sex: M",
            "Date of Birth: 14/05/1992",
            "Date of Issue: 11/08/2021",
            "Date of Expiry: 10/08/2031",
            "Place of Issue: BENGALURU",
            "Address: 42 Lavelle Road, Bengaluru 560001",
            m1_a,
            m1_b,
        ])
    )

    # 2. Image-only passport PDF with valid MRZ via OCR
    m2_a, m2_b = build_td3_mrz("RAO", "PRIYA DEVI", "K1234567", "IND", "881122", "F", "300114")
    p2 = FILES_DIR / "passport_valid_mrz_image.pdf"
    p2.write_bytes(
        _render_passport_image_pdf([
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
            m2_a,
            m2_b,
        ])
    )

    # 3. Passport without readable MRZ (visual zone only -> manual review requested)
    p3 = FILES_DIR / "passport_no_mrz_text.pdf"
    p3.write_bytes(
        _build_text_pdf([
            "SYNTHETIC INDIAN PASSPORT WITHOUT MRZ - TEST DATA ONLY",
            "REPUBLIC OF INDIA",
            "Passport No.: M7654321",
            "Surname: PATEL",
            "Given Name(s): ROHAN",
            "Nationality: INDIAN",
            "Sex: M",
            "Date of Birth: 03/04/1995",
            "Date of Issue: 20/03/2022",
            "Date of Expiry: 19/03/2032",
            "Place of Issue: AHMEDABAD",
        ])
    )

    # 4. Expired passport with valid TD3 MRZ (still extractable, flagged expired)
    m4_a, m4_b = build_td3_mrz("NAIR", "MEERA", "H5544332", "IND", "900718", "F", "240604")
    p4 = FILES_DIR / "passport_expired_text.pdf"
    p4.write_bytes(
        _build_text_pdf([
            "SYNTHETIC EXPIRED INDIAN PASSPORT - TEST DATA ONLY",
            "REPUBLIC OF INDIA",
            "Passport No.: H5544332",
            "Surname: NAIR",
            "Given Name(s): MEERA",
            "Nationality: IND",
            "Sex: F",
            "Date of Birth: 18/07/1990",
            "Date of Issue: 05/06/2014",
            "Date of Expiry: 04/06/2024",
            "Place of Issue: KOCHI",
            m4_a,
            m4_b,
        ])
    )

    # 5. Passport with corrupted MRZ check digit -> rejected & flagged review
    m5_a, m5_b = build_td3_mrz(
        "SHARMA", "DEV", "X9988776", "IND", "910210", "M", "310515", corrupt_passport_cd=True
    )
    p5 = FILES_DIR / "passport_invalid_mrz_check_text.pdf"
    p5.write_bytes(
        _build_text_pdf([
            "SYNTHETIC INVALID MRZ PASSPORT - TEST DATA ONLY",
            "REPUBLIC OF INDIA",
            "Passport No.: X9988776",
            "Surname: SHARMA",
            "Given Name(s): DEV",
            "Nationality: IND",
            "Sex: M",
            "Date of Birth: 10/02/1991",
            "Date of Expiry: 15/05/2031",
            m5_a,
            m5_b,
        ])
    )

    # 6. Passport with explicit issue date, place of issue, multi-line address & unlabelled print date
    m6_a, m6_b = build_td3_mrz("JOSHI", "KABIR", "N4455667", "IND", "940909", "M", "330211")
    p6 = FILES_DIR / "passport_issue_place_address_text.pdf"
    p6.write_bytes(
        _build_text_pdf([
            "REPUBLIC OF INDIA",
            "Passport No.: N4455667",
            "Surname: JOSHI",
            "Given Name(s): KABIR",
            "Nationality: IND",
            "Sex: M",
            "Date of Birth: 09/09/1994",
            "Date of Issue: 12/02/2023",
            "Date of Expiry: 11/02/2033",
            "Place of Issue: PUNE",
            "Address: 10 FC Road",
            "Pune, Maharashtra 411004",
            "SYNTHETIC TEST PRINT 01/01/2024",
            m6_a,
            m6_b,
        ])
    )

    ground_truth = [
        {
            "doc_id": "passport_valid_mrz_text",
            "path": "data/synthetic/passport/files/passport_valid_mrz_text.pdf",
            "kind": "valid_mrz_text",
            "expected_input_format": "pdf_text",
            "expected_document_type": "passport",
            "expected_mrz_valid": True,
            "expected_expired": False,
            "expected_manual_review": False,
            "expected_fields": {
                "identity.passport_number": "Z9876543",
                "person.name": "AARAV KUMAR VERMA",
                "person.date_of_birth": "14/05/1992",
                "person.gender": "Male",
                "identity.nationality": "IND",
                "identity.passport_expiry": "10/08/2031",
                "identity.passport_issue_date": "11/08/2021",
                "identity.place_of_issue": "BENGALURU",
                "person.address": "42 Lavelle Road, Bengaluru 560001",
            },
        },
        {
            "doc_id": "passport_valid_mrz_image",
            "path": "data/synthetic/passport/files/passport_valid_mrz_image.pdf",
            "kind": "valid_mrz_image_ocr",
            "expected_input_format": "pdf_image",
            "expected_document_type": "passport",
            "expected_mrz_valid": True,
            "expected_expired": False,
            "expected_manual_review": False,
            "expected_fields": {
                "identity.passport_number": "K1234567",
                "person.name": "PRIYA DEVI RAO",
                "person.date_of_birth": "22/11/1988",
                "person.gender": "Female",
                "identity.nationality": "IND",
                "identity.passport_expiry": "14/01/2030",
                "identity.passport_issue_date": "15/01/2020",
                "identity.place_of_issue": "MUMBAI",
                "person.address": "18 Worli Sea Face, Mumbai 400018",
            },
        },
        {
            "doc_id": "passport_no_mrz_text",
            "path": "data/synthetic/passport/files/passport_no_mrz_text.pdf",
            "kind": "visual_only_no_mrz",
            "expected_input_format": "pdf_text",
            "expected_document_type": "passport",
            "expected_mrz_valid": False,
            "expected_manual_review": True,
            "expected_fields": {
                "identity.passport_number": "M7654321",
                "person.name": "ROHAN PATEL",
                "person.date_of_birth": "03/04/1995",
                "person.gender": "Male",
                "identity.nationality": "INDIAN",
                "identity.passport_expiry": "19/03/2032",
                "identity.passport_issue_date": "20/03/2022",
                "identity.place_of_issue": "AHMEDABAD",
                "person.address": None,
            },
        },
        {
            "doc_id": "passport_expired_text",
            "path": "data/synthetic/passport/files/passport_expired_text.pdf",
            "kind": "expired_passport_valid_mrz",
            "expected_input_format": "pdf_text",
            "expected_document_type": "passport",
            "expected_mrz_valid": True,
            "expected_expired": True,
            "expected_manual_review": False,
            "expected_fields": {
                "identity.passport_number": "H5544332",
                "person.name": "MEERA NAIR",
                "person.date_of_birth": "18/07/1990",
                "person.gender": "Female",
                "identity.nationality": "IND",
                "identity.passport_expiry": "04/06/2024",
                "identity.passport_issue_date": "05/06/2014",
                "identity.place_of_issue": "KOCHI",
                "person.address": None,
            },
        },
        {
            "doc_id": "passport_invalid_mrz_check_text",
            "path": "data/synthetic/passport/files/passport_invalid_mrz_check_text.pdf",
            "kind": "invalid_mrz_check_digit",
            "expected_input_format": "pdf_text",
            "expected_document_type": "passport",
            "expected_mrz_valid": False,
            "expected_manual_review": True,
            "expected_invalid_fields": ["identity.passport_number"],
            "expected_fields": {
                "identity.passport_number": None,
                "person.name": "DEV SHARMA",
                "person.date_of_birth": "10/02/1991",
                "person.gender": "Male",
                "identity.nationality": "IND",
                "identity.passport_expiry": "15/05/2031",
                "identity.passport_issue_date": None,
                "identity.place_of_issue": None,
                "person.address": None,
            },
        },
        {
            "doc_id": "passport_issue_place_address_text",
            "path": "data/synthetic/passport/files/passport_issue_place_address_text.pdf",
            "kind": "issue_place_multiline_address",
            "expected_input_format": "pdf_text",
            "expected_document_type": "passport",
            "expected_mrz_valid": True,
            "expected_expired": False,
            "expected_manual_review": False,
            "expected_fields": {
                "identity.passport_number": "N4455667",
                "person.name": "KABIR JOSHI",
                "person.date_of_birth": "09/09/1994",
                "person.gender": "Male",
                "identity.nationality": "IND",
                "identity.passport_expiry": "11/02/2033",
                "identity.passport_issue_date": "12/02/2023",
                "identity.place_of_issue": "PUNE",
                "person.address": "10 FC Road, Pune, Maharashtra 411004",
            },
        },
    ]

    gt_path = OUT_DIR / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    readme_lines = [
        "# Synthetic Indian Passport Fixtures (`data/synthetic/passport/`)",
        "",
        "Frozen Prompt 23 synthetic Indian Passport fixtures with independently computed ICAO 9303 TD3 check digits, "
        "image-only OCR PDF, missing MRZ, expired passport, corrupted check-digit MRZ, and explicit VIZ issue/place/address metadata.",
        "",
        "Generated once via `scripts/generate_passport_fixtures.py` and frozen in `CHECKSUMS.sha256` before evaluation.",
        "",
        "| Fixture | Kind | Format |",
        "|---|---|---|",
    ]
    for g in ground_truth:
        readme_lines.append(f"| `{Path(g['path']).name}` | `{g['kind']}` | `{g['expected_input_format']}` |")
    readme_path = OUT_DIR / "README.md"
    readme_path.write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    tracked = [p1, p2, p3, p4, p5, p6, gt_path, readme_path]
    checksum_path = OUT_DIR / "CHECKSUMS.sha256"
    checksum_path.write_text(
        "\n".join(f"{_sha256(p)}  {p.as_posix()}" for p in tracked) + "\n",
        encoding="utf-8",
    )
    print("Generated", len(tracked), "files and froze CHECKSUMS.sha256")
    print(checksum_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
