"""Generate clearly marked synthetic PAN, Resume, and Educational Certificate fixtures.

Renders watermarked PNGs with fictional non-PII data, runs local Tesseract OCR
to produce realistic noisy OCR text, and saves ground-truth mappings under
``data/synthetic/multidoc/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ocr.tesseract_engine import run_full_ocr
from src.preprocessing.image_processing import load_image_from_path, preprocess_for_full_ocr


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/arial.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


@dataclass(frozen=True)
class MultiDocSpec:
    doc_id: str
    doc_type: str
    filename: str
    banner: str
    lines: tuple[str, ...]
    ground_truth: dict[str, str | None]
    transform: str = "none"
    size: tuple[int, int] = (920, 620)


def build_multidoc_specs() -> list[MultiDocSpec]:
    return [
        # --- Synthetic PAN-like cards ---
        MultiDocSpec(
            doc_id="pan_001",
            doc_type="synthetic_pan",
            filename="pan_001.png",
            banner="SYNTHETIC TEST PAN DOCUMENT - INVALID / NOT A REAL ID",
            lines=(
                "SYNTHETIC TAX DEPARTMENT (TEST FIXTURE)",
                "Permanent Account Number Card",
                "Name: Rohan Demoplayer",
                "Father's Name: Suresh Demoplayer",
                "Date of Birth: 18/07/1991",
                "PAN: ABCDE1234F",
            ),
            ground_truth={
                "person.name": "Rohan Demoplayer",
                "person.date_of_birth": "18/07/1991",
            },
            size=(860, 540),
        ),
        MultiDocSpec(
            doc_id="pan_002",
            doc_type="synthetic_pan",
            filename="pan_002.png",
            banner="SYNTHETIC TEST PAN DOCUMENT - INVALID / NOT A REAL ID",
            lines=(
                "SYNTHETIC TAX DEPARTMENT (TEST FIXTURE)",
                "Permanent Account Number",
                "Name: Meera Fixturetest",
                "Father's Name: Rajesh Fixturetest",
                "DOB: 04-11-1986",
                "Gender: Female",
                "PAN: ZYXWV9876K",
            ),
            ground_truth={
                "person.name": "Meera Fixturetest",
                "person.date_of_birth": "04-11-1986",
                "person.gender": "Female",
            },
            transform="tilt_pos_6",
            size=(860, 540),
        ),
        MultiDocSpec(
            doc_id="pan_003",
            doc_type="synthetic_pan",
            filename="pan_003.png",
            banner="SYNTHETIC TEST PAN DOCUMENT - INVALID / NOT A REAL ID",
            lines=(
                "SYNTHETIC TAX DEPARTMENT (TEST FIXTURE)",
                "Name: Kunal Noisyscan",
                "Date of Birth: 29/03/1994",
                "Issue Date: 15/02/2020",
                "PAN: PQRSX5678M",
            ),
            ground_truth={
                "person.name": "Kunal Noisyscan",
                "person.date_of_birth": "29/03/1994",
            },
            transform="gaussian_noise",
            size=(860, 540),
        ),
        # --- Synthetic Resumes ---
        MultiDocSpec(
            doc_id="resume_001",
            doc_type="synthetic_resume",
            filename="resume_001.png",
            banner="SYNTHETIC TEST RESUME - FICTIONAL TEST DATA ONLY",
            lines=(
                "Aditi Sampleperson",
                "Address: 42 MG Road, Pune, Maharashtra 411001",
                "Phone: +91 9876543210",
                "Email: aditi.sample@example.org",
                "DOB: 12/09/1995 | Gender: Female",
                "EXPERIENCE",
                "Designation: Senior Backend Engineer",
                "Company: Nimbus Cloud Solutions Pvt Ltd",
                "Total Experience: 5 years",
                "EDUCATION",
                "Qualification: B.Tech",
                "Department: Computer Science",
                "Institution: Pune Institute of Demo Technology",
            ),
            ground_truth={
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
            size=(980, 760),
        ),
        MultiDocSpec(
            doc_id="resume_002",
            doc_type="synthetic_resume",
            filename="resume_002.png",
            banner="SYNTHETIC TEST RESUME - FICTIONAL TEST DATA ONLY",
            lines=(
                "Siddharth Placeholder",
                "19 Sector 14, Nagpur, Maharashtra 440010",
                "Mobile: 9123456789",
                "Email: siddharth.demo@testmail.invalid",
                "WORK EXPERIENCE",
                "Data Analyst at Horizon Analytics India",
                "Experience: 3.5 years",
                "ACADEMIC BACKGROUND",
                "Master of Science in Data Science",
                "Department: Information Technology",
                "Nagpur Demo University",
            ),
            ground_truth={
                "person.name": "Siddharth Placeholder",
                "person.address": "19 Sector 14, Nagpur, Maharashtra 440010",
                "person.phone": "9123456789",
                "person.email": "siddharth.demo@testmail.invalid",
                "employment.designation": "Data Analyst",
                "employment.company": "Horizon Analytics India",
                "employment.experience": "3.5 years",
                "education.qualification": "Master of Science",
                "education.department": "Information Technology",
                "education.institution": "Nagpur Demo University",
            },
            size=(980, 720),
        ),
        MultiDocSpec(
            doc_id="resume_003",
            doc_type="synthetic_resume",
            filename="resume_003.png",
            banner="SYNTHETIC TEST RESUME - FICTIONAL TEST DATA ONLY",
            lines=(
                "Nandini Fresher",
                "Address: 88 Park Lane, Bengaluru 560001",
                "Phone: +91 9988776655",
                "Email: nandini.fresher@example.net",
                "Gender: Female",
                "EDUCATION",
                "Qualification: Bachelor of Engineering",
                "Department: Electronics and Telecommunication",
                "Institution: Karnataka Mock Engineering College",
                "CAREER OBJECTIVE",
                "Seeking an entry-level embedded systems role.",
            ),
            ground_truth={
                "person.name": "Nandini Fresher",
                "person.address": "88 Park Lane, Bengaluru 560001",
                "person.phone": "+91 9988776655",
                "person.email": "nandini.fresher@example.net",
                "person.gender": "Female",
                "education.qualification": "Bachelor of Engineering",
                "education.department": "Electronics and Telecommunication",
                "education.institution": "Karnataka Mock Engineering College",
            },
            size=(980, 700),
        ),
        MultiDocSpec(
            doc_id="resume_004",
            doc_type="synthetic_resume",
            filename="resume_004.png",
            banner="SYNTHETIC TEST RESUME - FICTIONAL TEST DATA ONLY",
            lines=(
                "Vikramaditya ScanNoise",
                "Address: 10 Residency Road, Mumbai 400001",
                "Phone: +91 9012345678",
                "Email: vikram.scan@example.org",
                "Role: DevOps Engineer",
                "Employer: Sahyadri Systems Limited",
                "Experience: 2 years",
                "Degree: B.E.",
                "Department: Mechanical Engineering",
                "College: Mumbai Synthetic Institute",
            ),
            ground_truth={
                "person.name": "Vikramaditya ScanNoise",
                "person.address": "10 Residency Road, Mumbai 400001",
                "person.phone": "+91 9012345678",
                "person.email": "vikram.scan@example.org",
                "employment.designation": "DevOps Engineer",
                "employment.company": "Sahyadri Systems Limited",
                "employment.experience": "2 years",
                "education.qualification": "B.E.",
                "education.department": "Mechanical Engineering",
                "education.institution": "Mumbai Synthetic Institute",
            },
            transform="tilt_neg_5_noise",
            size=(980, 700),
        ),
        # --- Synthetic Educational Certificates ---
        MultiDocSpec(
            doc_id="cert_001",
            doc_type="synthetic_certificate",
            filename="cert_001.png",
            banner="SYNTHETIC TEST CERTIFICATE - INVALID / NOT A REAL CREDENTIAL",
            lines=(
                "NATIONAL SYNTHETIC UNIVERSITY",
                "PROVISIONAL DEGREE CERTIFICATE",
                "This is to certify that",
                "Priyanka Testgraduate",
                "has completed the degree of Bachelor of Technology",
                "Department: Computer Science and Engineering",
                "Institution: National Synthetic University",
                "Date of Birth: 21/04/2001",
                "Issued on: 15/06/2023",
            ),
            ground_truth={
                "person.name": "Priyanka Testgraduate",
                "education.qualification": "Bachelor of Technology",
                "education.department": "Computer Science and Engineering",
                "education.institution": "National Synthetic University",
                "person.date_of_birth": "21/04/2001",
            },
            size=(960, 640),
        ),
        MultiDocSpec(
            doc_id="cert_002",
            doc_type="synthetic_certificate",
            filename="cert_002.png",
            banner="SYNTHETIC TEST CERTIFICATE - INVALID / NOT A REAL CREDENTIAL",
            lines=(
                "MAHARASHTRA DEMO TECHNICAL BOARD",
                "DIPLOMA MARKSHEET",
                "Student Name: Omkar Samplecandidate",
                "Qualification: Diploma in Civil Engineering",
                "Department: Civil Engineering",
                "Institution: Government Mock Polytechnic Pune",
                "Gender: Male",
            ),
            ground_truth={
                "person.name": "Omkar Samplecandidate",
                "education.qualification": "Diploma in Civil Engineering",
                "education.department": "Civil Engineering",
                "education.institution": "Government Mock Polytechnic Pune",
                "person.gender": "Male",
            },
            size=(960, 600),
        ),
        MultiDocSpec(
            doc_id="cert_003",
            doc_type="synthetic_certificate",
            filename="cert_003.png",
            banner="SYNTHETIC TEST CERTIFICATE - INVALID / NOT A REAL CREDENTIAL",
            lines=(
                "DECCAN TEST INSTITUTE OF SCIENCE",
                "POSTGRADUATE TRANSCRIPT",
                "Candidate: Snehal Noisycert",
                "Qualification: Master of Computer Applications",
                "Department: Computer Applications",
                "Institution: Deccan Test Institute of Science",
            ),
            ground_truth={
                "person.name": "Snehal Noisycert",
                "education.qualification": "Master of Computer Applications",
                "education.department": "Computer Applications",
                "education.institution": "Deccan Test Institute of Science",
            },
            transform="gaussian_noise",
            size=(960, 580),
        ),
    ]


def _render_spec(spec: MultiDocSpec, rng: np.random.Generator) -> Image.Image:
    w, h = spec.size
    img = Image.new("RGB", (w, h), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)

    font_banner = _load_font(18, bold=True)
    font_body = _load_font(22, bold=False)
    font_head = _load_font(25, bold=True)

    draw.rectangle([10, 10, w - 11, h - 11], outline=(70, 70, 70), width=3)
    draw.rectangle([14, 14, w - 15, 50], fill=(200, 45, 55))
    draw.text((28, 22), spec.banner, fill=(255, 255, 255), font=font_banner)

    y = 78
    for idx, line in enumerate(spec.lines):
        font = font_head if idx == 0 else font_body
        draw.text((40, y), line, fill=(15, 15, 15), font=font)
        y += 44 if idx == 0 else 38

    draw.rectangle([14, h - 46, w - 15, h - 14], fill=(238, 238, 238))
    draw.text(
        (36, h - 38),
        f"SYNTHETIC FIXTURE ({spec.doc_id}) - NO REAL PII / INVALID DOCUMENT",
        fill=(140, 25, 25),
        font=_load_font(15, bold=False),
    )

    if spec.transform == "tilt_pos_6":
        img = img.rotate(6, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(235, 235, 235))
    elif spec.transform == "gaussian_noise":
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(0.0, 22.0, size=arr.shape)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    elif spec.transform == "tilt_neg_5_noise":
        rot = img.rotate(-5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(235, 235, 235))
        arr = np.asarray(rot, dtype=np.float32)
        noise = rng.normal(0.0, 16.0, size=arr.shape)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    return img


def _ocr_image(image_path: Path) -> tuple[str, float]:
    bgr = load_image_from_path(image_path)
    gray, _ = preprocess_for_full_ocr(bgr)
    lines, _ = run_full_ocr(gray, psm=3)
    if not lines:
        lines, _ = run_full_ocr(gray, psm=6)
    text = "\n".join(ln.text for ln in lines)
    mean_conf = round(sum(ln.mean_conf for ln in lines) / len(lines), 2) if lines else 0.0
    return text, mean_conf


def generate_multidoc_dataset(output_dir: Path, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []

    # 1. Include 6 representative existing synthetic Aadhaar fixtures via Tesseract OCR
    aadhaar_subset = {
        "synth_001.png",
        "synth_002.png",
        "synth_005.png",
        "synth_006.png",
        "synth_008.png",
        "synth_015.png",  # severe blur / OCR failure (tests absent-field behavior)
    }
    with open("data/synthetic/ground_truth.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            if fn not in aadhaar_subset:
                continue
            img_path = Path("data/synthetic/images") / fn
            ocr_text, ocr_conf = _ocr_image(img_path)
            gt: dict[str, str | None] = (
                {}
                if row["category"] == "ocr_failure"
                else {
                    "person.name": row["name"],
                    "person.date_of_birth": row["dob"],
                    "person.gender": row["gender"],
                }
            )
            records.append(
                {
                    "doc_id": fn.replace(".png", ""),
                    "doc_type": "synthetic_aadhaar",
                    "scenario": row["scenario"],
                    "image_path": str(img_path).replace("\\", "/"),
                    "ocr_text": ocr_text,
                    "ocr_confidence": ocr_conf,
                    "ground_truth": gt,
                    "is_synthetic": True,
                }
            )

    # 2. Generate and OCR synthetic PAN, Resume, and Educational Certificate fixtures
    for spec in build_multidoc_specs():
        out_img = images_dir / spec.filename
        rendered = _render_spec(spec, rng)
        rendered.save(out_img, format="PNG")
        ocr_text, ocr_conf = _ocr_image(out_img)
        records.append(
            {
                "doc_id": spec.doc_id,
                "doc_type": spec.doc_type,
                "scenario": spec.transform if spec.transform != "none" else spec.doc_type,
                "image_path": str(out_img).replace("\\", "/"),
                "ocr_text": ocr_text,
                "ocr_confidence": ocr_conf,
                "ground_truth": spec.ground_truth,
                "is_synthetic": True,
            }
        )

    gt_json = output_dir / "ground_truth.json"
    gt_json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    type_counts: dict[str, int] = {}
    for rec in records:
        type_counts[rec["doc_type"]] = type_counts.get(rec["doc_type"], 0) + 1

    manifest = {
        "dataset_name": "synthetic_multidoc_semantic_eval",
        "is_synthetic": True,
        "contains_real_pii": False,
        "seed": seed,
        "total_documents": len(records),
        "doc_type_counts": type_counts,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-document semantic fixtures.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic/multidoc"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = generate_multidoc_dataset(args.output_dir, seed=args.seed)
    print(f"Generated {manifest['total_documents']} multi-doc fixtures: {manifest['doc_type_counts']}")


if __name__ == "__main__":
    main()
