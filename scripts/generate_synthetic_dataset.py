"""Reproducible generator for sanitized, clearly marked synthetic test fixtures.

Generates synthetic Aadhaar-like card images and a ground-truth CSV under
``data/synthetic/`` for development, unit testing, and failure-mode testing.
All records use fictional placeholders, invalid/test-only dummy numbers, and
prominent on-card watermarks stating that the document is synthetic and invalid.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Verhoeff tables used strictly to construct valid vs. intentionally invalid
# synthetic 12-digit test identifiers.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def compute_verhoeff_check_digit(payload_digits: str) -> str:
    """Return the Verhoeff check digit for a numeric payload string."""
    c = 0
    for i, ch in enumerate(reversed(payload_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def verify_verhoeff(number: str) -> bool:
    """Return True if ``number`` is a 12-digit string passing Verhoeff checksum."""
    if len(number) != 12 or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def make_valid_dummy_id(prefix11: str) -> str:
    """Construct a 12-digit dummy ID from an 11-digit prefix with valid Verhoeff check digit."""
    if len(prefix11) != 11 or not prefix11.isdigit():
        raise ValueError(f"Expected 11 digits, got {prefix11!r}")
    return prefix11 + compute_verhoeff_check_digit(prefix11)


def mutate_last_digit(valid_12: str) -> str:
    """Flip the last digit of a valid 12-digit ID so Verhoeff fails."""
    last = (int(valid_12[-1]) + 1) % 10
    return valid_12[:-1] + str(last)


def transpose_adjacent(valid_12: str, idx: int = 4) -> str:
    """Swap two distinct adjacent digits so Verhoeff fails by transposition."""
    chars = list(valid_12)
    if chars[idx] == chars[idx + 1]:
        chars[idx + 1] = str((int(chars[idx + 1]) + 1) % 10)
    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def format_spaced_id(id_text: str) -> str:
    """Format 12-character IDs in 4-4-4 groups for realistic card rendering."""
    clean = id_text.strip()
    if len(clean) == 12:
        return f"{clean[0:4]} {clean[4:8]} {clean[8:12]}"
    return clean


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font from Windows Fonts or fall back to PIL default."""
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf", "C:/Windows/Fonts/arial.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/DejaVuSans.ttf"]
    )
    for font_path in candidates:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


@dataclass(frozen=True)
class SyntheticSpec:
    filename: str
    entity_id: str
    name: str
    dob_expected: str
    dob_rendered: str
    aadhaar_expected: str
    aadhaar_rendered: str
    gender: str
    gender_rendered: str
    scenario: str
    category: str
    expected_verhoeff_valid: bool
    extra_header_lines: tuple[str, ...] = ()
    extra_side_note: str = ""
    transform: str = "none"
    notes: str = ""


def build_specs() -> list[SyntheticSpec]:
    """Define the 22 deterministic synthetic fixture cases."""
    id_01 = make_valid_dummy_id("99900000001")
    id_02 = make_valid_dummy_id("99900000002")
    id_03 = make_valid_dummy_id("99900000003")
    id_04 = make_valid_dummy_id("99900000004")
    id_05 = make_valid_dummy_id("99900000005")
    id_06 = make_valid_dummy_id("99900000006")
    id_07 = make_valid_dummy_id("99900000007")
    id_08 = make_valid_dummy_id("99900000008")
    id_09 = make_valid_dummy_id("99900000009")
    id_10 = make_valid_dummy_id("99900000010")
    id_11 = make_valid_dummy_id("99900000011")
    id_12 = make_valid_dummy_id("99900000012")
    id_13 = make_valid_dummy_id("99900000013")
    id_14 = make_valid_dummy_id("99900000014")
    id_15 = make_valid_dummy_id("99900000015")
    id_16 = make_valid_dummy_id("99900000016")
    id_17 = mutate_last_digit(make_valid_dummy_id("99900000017"))
    id_18 = transpose_adjacent(make_valid_dummy_id("99900000018"))
    id_dup = make_valid_dummy_id("99900000099")

    return [
        SyntheticSpec(
            filename="synth_001.png",
            entity_id="ENT_SYNTH_001",
            name="Aarav Testuser",
            dob_expected="14/05/1992",
            dob_rendered="DOB: 14/05/1992",
            aadhaar_expected=id_01,
            aadhaar_rendered=format_spaced_id(id_01),
            gender="Male",
            gender_rendered="Male",
            scenario="clean_male_baseline",
            category="clean",
            expected_verhoeff_valid=True,
            notes="Canonical clean synthetic male fixture.",
        ),
        SyntheticSpec(
            filename="synth_002.png",
            entity_id="ENT_SYNTH_002",
            name="Priya Demofixture",
            dob_expected="22/11/1988",
            dob_rendered="DOB: 22/11/1988",
            aadhaar_expected=id_02,
            aadhaar_rendered=format_spaced_id(id_02),
            gender="Female",
            gender_rendered="Female",
            scenario="clean_female_baseline",
            category="clean",
            expected_verhoeff_valid=True,
            notes="Canonical clean synthetic female fixture; guards 'female' vs 'male' match ordering.",
        ),
        SyntheticSpec(
            filename="synth_003.png",
            entity_id="ENT_SYNTH_003",
            name="Ananya Sample",
            dob_expected="03/09/1995",
            dob_rendered="DOB : 03/09/1995",
            aadhaar_expected=id_03,
            aadhaar_rendered=format_spaced_id(id_03),
            gender="Female",
            gender_rendered="FEMALE / Female",
            scenario="female_case_and_separator",
            category="gender_edge_case",
            expected_verhoeff_valid=True,
            notes="Mixed/uppercase Female token with separator.",
        ),
        SyntheticSpec(
            filename="synth_004.png",
            entity_id="ENT_SYNTH_004",
            name="Vikram Placeholder",
            dob_expected="07-03-1991",
            dob_rendered="DOB: 07-03-1991",
            aadhaar_expected=id_04,
            aadhaar_rendered=format_spaced_id(id_04),
            gender="Male",
            gender_rendered="MALE",
            scenario="dob_hyphenated",
            category="date_format",
            expected_verhoeff_valid=True,
            notes="Hyphen-delimited DD-MM-YYYY date format.",
        ),
        SyntheticSpec(
            filename="synth_005.png",
            entity_id="ENT_SYNTH_005",
            name="Meera Yearonly",
            dob_expected="1979",
            dob_rendered="Year of Birth: 1979",
            aadhaar_expected=id_05,
            aadhaar_rendered=format_spaced_id(id_05),
            gender="Female",
            gender_rendered="Female",
            scenario="dob_year_only",
            category="date_format",
            expected_verhoeff_valid=True,
            notes="Year-of-birth-only layout (no day/month).",
        ),
        SyntheticSpec(
            filename="synth_006.png",
            entity_id="ENT_SYNTH_006",
            name="Rohan IssueDateTrap",
            dob_expected="19/08/1990",
            dob_rendered="DOB: 19/08/1990",
            aadhaar_expected=id_06,
            aadhaar_rendered=format_spaced_id(id_06),
            gender="Male",
            gender_rendered="Male",
            scenario="dob_with_issue_date",
            category="date_format",
            expected_verhoeff_valid=True,
            extra_side_note="Issue Date: 12/01/2018",
            notes="Contains both a vertical/side Issue Date and true DOB.",
        ),
        SyntheticSpec(
            filename="synth_007.png",
            entity_id="ENT_SYNTH_007",
            name="Kaveri",
            dob_expected="01/01/1985",
            dob_rendered="DOB: 01/01/1985",
            aadhaar_expected=id_07,
            aadhaar_rendered=format_spaced_id(id_07),
            gender="Female",
            gender_rendered="Female",
            scenario="single_word_name",
            category="name_edge_case",
            expected_verhoeff_valid=True,
            notes="Single-token name (tests >=2 word name assumption).",
        ),
        SyntheticSpec(
            filename="synth_008.png",
            entity_id="ENT_SYNTH_008",
            name="KARTHIK TEST RECORD",
            dob_expected="28/02/1983",
            dob_rendered="DOB: 28/02/1983",
            aadhaar_expected=id_08,
            aadhaar_rendered=format_spaced_id(id_08),
            gender="Male",
            gender_rendered="Male",
            scenario="name_with_guardian_and_header",
            category="name_edge_case",
            expected_verhoeff_valid=True,
            extra_header_lines=("S/O: SURESH TEST RECORD",),
            notes="Includes uppercase name and guardian S/O line nearby.",
        ),
        SyntheticSpec(
            filename="synth_009.png",
            entity_id="ENT_SYNTH_009",
            name="Neha TiltedPos",
            dob_expected="15/06/1997",
            dob_rendered="DOB: 15/06/1997",
            aadhaar_expected=id_09,
            aadhaar_rendered=format_spaced_id(id_09),
            gender="Female",
            gender_rendered="Female",
            scenario="tilted_pos_8deg",
            category="tilted",
            expected_verhoeff_valid=True,
            transform="tilt_pos_8",
            notes="Rotated +8 degrees to test skew robustness.",
        ),
        SyntheticSpec(
            filename="synth_010.png",
            entity_id="ENT_SYNTH_010",
            name="Siddharth TiltedNeg",
            dob_expected="09/12/1986",
            dob_rendered="DOB: 09/12/1986",
            aadhaar_expected=id_10,
            aadhaar_rendered=format_spaced_id(id_10),
            gender="Male",
            gender_rendered="Male",
            scenario="tilted_neg_12deg",
            category="tilted",
            expected_verhoeff_valid=True,
            transform="tilt_neg_12",
            notes="Rotated -12 degrees to test reverse skew robustness.",
        ),
        SyntheticSpec(
            filename="synth_011.png",
            entity_id="ENT_SYNTH_011",
            name="Divya TiltedDownscale",
            dob_expected="18/04/1994",
            dob_rendered="DOB: 18/04/1994",
            aadhaar_expected=id_11,
            aadhaar_rendered=format_spaced_id(id_11),
            gender="Female",
            gender_rendered="Female",
            scenario="tilted_and_downscaled",
            category="tilted",
            expected_verhoeff_valid=True,
            transform="tilt_neg_6_lowres",
            notes="Rotated -6 degrees and downscaled.",
        ),
        SyntheticSpec(
            filename="synth_012.png",
            entity_id="ENT_SYNTH_012",
            name="Arjun GaussianNoise",
            dob_expected="30/07/1993",
            dob_rendered="DOB: 30/07/1993",
            aadhaar_expected=id_12,
            aadhaar_rendered=format_spaced_id(id_12),
            gender="Male",
            gender_rendered="Male",
            scenario="gaussian_noise",
            category="noisy",
            expected_verhoeff_valid=True,
            transform="gaussian_noise",
            notes="Additive Gaussian sensor noise.",
        ),
        SyntheticSpec(
            filename="synth_013.png",
            entity_id="ENT_SYNTH_013",
            name="Sneha SaltPepper",
            dob_expected="11/10/1989",
            dob_rendered="DOB: 11/10/1989",
            aadhaar_expected=id_13,
            aadhaar_rendered=format_spaced_id(id_13),
            gender="Female",
            gender_rendered="Female",
            scenario="salt_pepper_noise",
            category="noisy",
            expected_verhoeff_valid=True,
            transform="salt_pepper",
            notes="Salt-and-pepper scanner speckle.",
        ),
        SyntheticSpec(
            filename="synth_014.png",
            entity_id="ENT_SYNTH_014",
            name="Nikhil UnevenLighting",
            dob_expected="25/01/1996",
            dob_rendered="DOB: 25/01/1996",
            aadhaar_expected=id_14,
            aadhaar_rendered=format_spaced_id(id_14),
            gender="Male",
            gender_rendered="Male",
            scenario="uneven_lighting_low_contrast",
            category="noisy",
            expected_verhoeff_valid=True,
            transform="shadow_gradient",
            notes="Diagonal shadow/illumination gradient and reduced contrast.",
        ),
        SyntheticSpec(
            filename="synth_015.png",
            entity_id="ENT_SYNTH_015",
            name="Pooja SevereBlur",
            dob_expected="04/06/1998",
            dob_rendered="DOB: 04/06/1998",
            aadhaar_expected=id_15,
            aadhaar_rendered=format_spaced_id(id_15),
            gender="Female",
            gender_rendered="Female",
            scenario="ocr_failure_severe_blur",
            category="ocr_failure",
            expected_verhoeff_valid=True,
            transform="severe_blur",
            notes="Severe blur intended to trigger OCR failure / low-confidence abstention.",
        ),
        SyntheticSpec(
            filename="synth_016.png",
            entity_id="ENT_SYNTH_016",
            name="Kiran OccludedID",
            dob_expected="16/03/1987",
            dob_rendered="DOB: 16/03/1987",
            aadhaar_expected=id_16,
            aadhaar_rendered=format_spaced_id(id_16),
            gender="Male",
            gender_rendered="Male",
            scenario="ocr_failure_occluded_digits",
            category="ocr_failure",
            expected_verhoeff_valid=True,
            transform="occlude_id",
            notes="Black smudge occludes middle 4 digits of synthetic ID.",
        ),
        SyntheticSpec(
            filename="synth_017.png",
            entity_id="ENT_SYNTH_017",
            name="Tanvi InvalidChecksum",
            dob_expected="13/02/1999",
            dob_rendered="DOB: 13/02/1999",
            aadhaar_expected=id_17,
            aadhaar_rendered=format_spaced_id(id_17),
            gender="Female",
            gender_rendered="Female",
            scenario="invalid_verhoeff_single_digit",
            category="invalid_identifier",
            expected_verhoeff_valid=False,
            notes="12-digit ID with intentionally broken Verhoeff check digit.",
        ),
        SyntheticSpec(
            filename="synth_018.png",
            entity_id="ENT_SYNTH_018",
            name="Dev TransposedID",
            dob_expected="21/09/1982",
            dob_rendered="DOB: 21/09/1982",
            aadhaar_expected=id_18,
            aadhaar_rendered=format_spaced_id(id_18),
            gender="Male",
            gender_rendered="Male",
            scenario="invalid_verhoeff_transposition",
            category="invalid_identifier",
            expected_verhoeff_valid=False,
            notes="12-digit ID with adjacent digit transposition failing Verhoeff.",
        ),
        SyntheticSpec(
            filename="synth_019.png",
            entity_id="ENT_SYNTH_019",
            name="Isha ShortID",
            dob_expected="08/08/2000",
            dob_rendered="DOB: 08/08/2000",
            aadhaar_expected="99900000019",
            aadhaar_rendered="9990 0000 019",
            gender="Female",
            gender_rendered="Female",
            scenario="invalid_length_11_digits",
            category="invalid_identifier",
            expected_verhoeff_valid=False,
            notes="11-digit invalid identifier.",
        ),
        SyntheticSpec(
            filename="synth_020.png",
            entity_id="ENT_SYNTH_020",
            name="Kabir MaskedID",
            dob_expected="29/12/1991",
            dob_rendered="DOB: 29/12/1991",
            aadhaar_expected="XXXXXXXX4321",
            aadhaar_rendered="XXXX XXXX 4321",
            gender="Male",
            gender_rendered="Male",
            scenario="invalid_masked_identifier",
            category="invalid_identifier",
            expected_verhoeff_valid=False,
            notes="Masked identifier placeholder (non-numeric prefix).",
        ),
        SyntheticSpec(
            filename="synth_021.png",
            entity_id="ENT_SYNTH_DUPLICATE_99",
            name="Riya DuplicateEntity",
            dob_expected="05/05/1993",
            dob_rendered="DOB: 05/05/1993",
            aadhaar_expected=id_dup,
            aadhaar_rendered=format_spaced_id(id_dup),
            gender="Female",
            gender_rendered="Female",
            scenario="duplicate_entity_clean",
            category="duplicate_entity",
            expected_verhoeff_valid=True,
            notes="First image for duplicate entity_id leakage test.",
        ),
        SyntheticSpec(
            filename="synth_022.png",
            entity_id="ENT_SYNTH_DUPLICATE_99",
            name="Riya DuplicateEntity",
            dob_expected="05/05/1993",
            dob_rendered="DOB: 05/05/1993",
            aadhaar_expected=id_dup,
            aadhaar_rendered=format_spaced_id(id_dup),
            gender="Female",
            gender_rendered="Female",
            scenario="duplicate_entity_noisy_tilted",
            category="duplicate_entity",
            expected_verhoeff_valid=True,
            transform="tilt_pos_5_noise",
            notes="Second image sharing entity_id with synth_021.png for split-leakage checks.",
        ),
    ]


def render_base_card(spec: SyntheticSpec) -> Image.Image:
    """Render an 860x540 synthetic card clearly stamped as SYNTHETIC / INVALID."""
    w, h = 860, 540
    img = Image.new("RGB", (w, h), color=(248, 249, 250))
    draw = ImageDraw.Draw(img)

    font_banner = load_font(20, bold=True)
    font_header = load_font(24, bold=True)
    font_label = load_font(22, bold=False)
    font_value = load_font(24, bold=True)
    font_id = load_font(34, bold=True)
    font_small = load_font(16, bold=False)

    # Outer card border & top tricolor-inspired synthetic header bars
    draw.rectangle([10, 10, w - 11, h - 11], outline=(60, 60, 60), width=3)
    draw.rectangle([14, 14, w - 15, 52], fill=(220, 53, 69))
    draw.text(
        (45, 22),
        "SYNTHETIC TEST DOCUMENT - INVALID / NOT A REAL ID",
        fill=(255, 255, 255),
        font=font_banner,
    )

    # Mock header text (fictional test authority)
    draw.text((230, 72), "SYNTHETIC DEMO AUTHORITY (TEST ONLY)", fill=(25, 45, 90), font=font_header)
    draw.line([(20, 112), (w - 20, 112)], fill=(180, 180, 180), width=2)

    # Synthetic avatar placeholder (no real faces)
    draw.rectangle([40, 140, 210, 350], fill=(225, 230, 238), outline=(100, 110, 125), width=2)
    draw.ellipse([90, 175, 160, 245], outline=(110, 120, 135), width=3)
    draw.arc([70, 255, 180, 340], start=180, end=360, fill=(110, 120, 135), width=3)
    draw.text((62, 318), "SYNTHETIC", fill=(160, 40, 40), font=font_small)

    # Demographic text block
    y = 148
    draw.text((240, y), spec.name, fill=(15, 15, 15), font=font_value)
    y += 44
    for extra in spec.extra_header_lines:
        draw.text((240, y), extra, fill=(40, 40, 40), font=font_label)
        y += 38
    draw.text((240, y), spec.dob_rendered, fill=(15, 15, 15), font=font_label)
    y += 40
    draw.text((240, y), spec.gender_rendered, fill=(15, 15, 15), font=font_label)

    if spec.extra_side_note:
        draw.text((570, 148), spec.extra_side_note, fill=(70, 70, 70), font=font_small)

    # Synthetic QR placeholder box
    draw.rectangle([670, 210, 810, 350], outline=(80, 80, 80), width=2, fill=(240, 240, 240))
    draw.text((690, 268), "MOCK QR", fill=(90, 90, 90), font=font_small)

    # Bottom identifier strip
    draw.line([(20, 385), (w - 20, 385)], fill=(180, 180, 180), width=2)
    draw.text((255, 405), spec.aadhaar_rendered, fill=(10, 10, 10), font=font_id)

    # Diagonal-like footer notice
    draw.rectangle([14, h - 54, w - 15, h - 14], fill=(242, 242, 242))
    draw.text(
        (95, h - 42),
        f"SAMPLE FIXTURE ({spec.filename}) - INVALID IDENTIFIER FOR TESTING ONLY",
        fill=(140, 25, 25),
        font=font_small,
    )
    return img


def apply_transform(img: Image.Image, transform: str, rng: np.random.Generator) -> Image.Image:
    """Apply deterministic degradation or geometric transform for stress-test fixtures."""
    if transform == "none":
        return img

    if transform == "tilt_pos_8":
        return img.rotate(8, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(235, 235, 235))

    if transform == "tilt_neg_12":
        return img.rotate(-12, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(235, 235, 235))

    if transform == "tilt_neg_6_lowres":
        rotated = img.rotate(-6, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(235, 235, 235))
        w, h = rotated.size
        return rotated.resize((int(w * 0.65), int(h * 0.65)), resample=Image.Resampling.BILINEAR)

    if transform == "gaussian_noise":
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=28.0, size=arr.shape)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)

    if transform == "salt_pepper":
        arr = np.asarray(img, dtype=np.uint8).copy()
        prob = 0.04
        mask = rng.random(arr.shape[:2])
        arr[mask < prob / 2] = 0
        arr[mask > 1.0 - prob / 2] = 255
        return Image.fromarray(arr)

    if transform == "shadow_gradient":
        arr = np.asarray(img, dtype=np.float32)
        h, w = arr.shape[:2]
        grad_x = np.linspace(0.45, 1.0, w, dtype=np.float32)[None, :, None]
        grad_y = np.linspace(0.75, 1.0, h, dtype=np.float32)[:, None, None]
        lit = np.clip(arr * grad_x * grad_y + 18.0, 0, 255).astype(np.uint8)
        return Image.fromarray(lit)

    if transform == "severe_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=6.5))

    if transform == "occlude_id":
        out = img.copy()
        draw = ImageDraw.Draw(out)
        # Occlude the middle 4 digits of the bottom ID strip
        draw.rectangle([338, 398, 442, 452], fill=(20, 20, 20))
        return out

    if transform == "tilt_pos_5_noise":
        rotated = img.rotate(5, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(235, 235, 235))
        arr = np.asarray(rotated, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=14.0, size=arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    raise ValueError(f"Unknown transform: {transform}")


def generate_dataset(output_dir: Path, seed: int = 42) -> dict[str, object]:
    """Generate all synthetic images, ground_truth.csv, and manifest.json."""
    rng = np.random.default_rng(seed)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    specs = build_specs()
    gt_path = output_dir / "ground_truth.csv"
    manifest_path = output_dir / "manifest.json"

    fieldnames = [
        "filename",
        "entity_id",
        "name",
        "dob",
        "aadhaar",
        "gender",
        "scenario",
        "category",
        "expected_verhoeff_valid",
        "is_synthetic",
        "notes",
    ]

    rows: list[dict[str, str]] = []
    for spec in specs:
        base = render_base_card(spec)
        transformed = apply_transform(base, spec.transform, rng)
        img_out = images_dir / spec.filename
        transformed.save(img_out, format="PNG")

        rows.append(
            {
                "filename": spec.filename,
                "entity_id": spec.entity_id,
                "name": spec.name,
                "dob": spec.dob_expected,
                "aadhaar": spec.aadhaar_expected,
                "gender": spec.gender,
                "scenario": spec.scenario,
                "category": spec.category,
                "expected_verhoeff_valid": "true" if spec.expected_verhoeff_valid else "false",
                "is_synthetic": "true",
                "notes": spec.notes,
            }
        )

    with gt_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    categories: dict[str, int] = {}
    for spec in specs:
        categories[spec.category] = categories.get(spec.category, 0) + 1

    manifest = {
        "dataset_name": "synthetic_aadhaar_like_test_fixtures",
        "is_synthetic": True,
        "contains_real_pii": False,
        "seed": seed,
        "total_documents": len(specs),
        "unique_entities": len({s.entity_id for s in specs}),
        "category_counts": categories,
        "ground_truth_file": "ground_truth.csv",
        "images_dir": "images",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic, non-PII Aadhaar-like test fixtures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synthetic"),
        help="Target directory for synthetic fixtures (default: data/synthetic).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_dataset(args.output_dir, seed=args.seed)
    print(
        f"Generated {manifest['total_documents']} synthetic fixtures "
        f"({manifest['unique_entities']} unique entities) in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
