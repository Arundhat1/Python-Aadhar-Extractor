"""Unit and integration tests for the OcrEngine interface and RapidOCR PP-OCRv5 adapter."""

from pathlib import Path

import numpy as np
import pytest

from src.ocr.experimental_rapidocr import RapidOcrAdapter, RapidOcrConfig
from src.ocr.experimental_runner import run_with_ocr_engine
from src.ocr.interface import OcrEngine, TesseractOcrAdapter


def test_adapters_satisfy_ocr_engine_protocol() -> None:
    tess = TesseractOcrAdapter()
    rapid = RapidOcrAdapter(RapidOcrConfig(rec_lang="en"))
    assert isinstance(tess, OcrEngine)
    assert isinstance(rapid, OcrEngine)
    meta = rapid.model_metadata()
    assert meta["ocr_version"] == "PP-OCRv5"
    assert meta["rec_checkpoint"] == "en_PP-OCRv5_rec_mobile.onnx"
    assert meta["license"] == "Apache-2.0"


def test_devanagari_checkpoint_configured_for_hindi_and_marathi() -> None:
    rapid_dev = RapidOcrAdapter(RapidOcrConfig(rec_lang="devanagari"))
    meta = rapid_dev.model_metadata()
    assert meta["rec_checkpoint"] == "devanagari_PP-OCRv5_rec_mobile.onnx"


def test_invalid_lang_rejected() -> None:
    with pytest.raises(ValueError):
        RapidOcrAdapter(RapidOcrConfig(rec_lang="invalid_lang"))


def test_rapidocr_handles_empty_and_invalid_inputs_safely() -> None:
    rapid = RapidOcrAdapter(RapidOcrConfig(rec_lang="en"))
    lines, tokens = rapid.run_full_ocr(np.array([], dtype=np.uint8))
    assert lines == [] and tokens == []
    assert rapid.last_error == "empty_image"

    digits, conf = rapid.run_digit_ocr(np.array([], dtype=np.uint8))
    assert digits == "" and conf == 0.0


def test_both_engines_process_same_synthetic_fixture() -> None:
    img_path = Path("data/synthetic/images/synth_001.png")
    tess_res = run_with_ocr_engine(img_path, TesseractOcrAdapter()).extraction
    rapid_res = run_with_ocr_engine(img_path, RapidOcrAdapter(RapidOcrConfig(rec_lang="en"))).extraction

    for res in (tess_res, rapid_res):
        assert res.status == "success"
        assert res.fields["name"].value == "Aarav Testuser"
        assert res.fields["dob"].value == "14/05/1992"
        assert res.fields["gender"].value == "Male"
        assert res.fields["aadhaar"].value == "999000000011"
        assert res.fields["aadhaar"].verhoeff_valid is True
