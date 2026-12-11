import shutil
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from aadhar_extractor.extractors.aadhaar import verhoeff_valid

pytestmark = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract missing")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def synth_card(path, name, dob, gender, number):
    im = Image.new("RGB", (1100, 700), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 38)
    d.text((60, 40), "Government of India", font=f, fill="black")
    d.text((60, 200), name, font=f, fill="black")
    d.text((60, 270), f"DOB: {dob}", font=f, fill="black")
    d.text((60, 340), gender, font=f, fill="black")
    d.text((300, 560), " ".join([number[:4], number[4:8], number[8:]]), font=ImageFont.truetype(FONT, 56), fill="black")
    im.save(path)


def test_end_to_end_on_synthetic(tmp_path):
    from aadhar_extractor.ocr_engine import TesseractEngine
    from aadhar_extractor.pipeline import process_image
    num = next(("23456789012" + c) for c in "0123456789" if verhoeff_valid("23456789012" + c))
    p = tmp_path / "s1.png"
    synth_card(str(p), "Asha Kumari Rao", "05/03/1987", "FEMALE", num)
    row, raw = process_image(TesseractEngine(), str(p))
    assert row["gender"] == "Female"          # substring bug must not recur
    assert row["dob"] == "05/03/1987"
    assert row["aadhaar"] == num and row["aadhaar_status"] == "valid"
    assert row["name"] == "Asha Kumari Rao"
    assert raw["lines"]


def test_protected_output_refused(tmp_path):
    from aadhar_extractor.pipeline import main
    with pytest.raises(SystemExit):
        main(["--images", str(tmp_path), "--out", "output/extracted_data_historical.csv"])
