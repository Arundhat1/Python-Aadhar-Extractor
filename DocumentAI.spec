# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Windows Local Document AI backend (--onedir).

Bundles FastAPI, Uvicorn, OpenCV, pypdf, pypdfium2 (PDFium DLL), pytesseract wrapper,
and optional RapidOCR PP-OCRv5 EN Passport MRZ fallback checkpoints (if present in the
build environment), while explicitly excluding PyTorch/GLiNER (~638 MiB + ~1.1 GiB model)
and test/dev stacks. External runtime requirement on target hosts: Tesseract OCR binary
plus ``eng.traineddata``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

datas = [("src/api/ui.html", "src/api")]
binaries = []
hiddenimports = [
    "src.api.app",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]
hiddenimports += collect_submodules("uvicorn")

# Bundle PDFium native binary + pypdfium2 metadata cleanly
p_datas, p_bins, p_hid = collect_all("pypdfium2_raw")
datas += p_datas
binaries += p_bins
hiddenimports += p_hid
datas += collect_data_files("pypdfium2")
hiddenimports += collect_submodules("pypdfium2")

# Bundle RapidOCR + ONNX Runtime ONLY with PP-OCRv5 EN Passport MRZ fallback checkpoints
_rapid_spec = importlib.util.find_spec("rapidocr")
_ort_spec = importlib.util.find_spec("onnxruntime")
if _rapid_spec is not None and _rapid_spec.origin and _ort_spec is not None:
    ort_datas, ort_bins, ort_hid = collect_all("onnxruntime")
    datas += ort_datas
    binaries += ort_bins
    hiddenimports += ort_hid
    hiddenimports += collect_submodules("rapidocr")
    for extra_pkg in ("pyclipper", "shapely", "yaml", "omegaconf"):
        if importlib.util.find_spec(extra_pkg) is not None:
            hiddenimports += collect_submodules(extra_pkg)

    rapid_pkg_dir = Path(_rapid_spec.origin).resolve().parent
    for yaml_name in ("config.yaml", "default_models.yaml"):
        yp = rapid_pkg_dir / yaml_name
        if yp.is_file():
            datas.append((str(yp), "rapidocr"))
    models_dir = rapid_pkg_dir / "models"
    for ckpt_name in (
        "ch_PP-OCRv5_det_mobile.onnx",
        "en_PP-OCRv5_rec_mobile.onnx",
        "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
    ):
        mp = models_dir / ckpt_name
        if mp.is_file():
            datas.append((str(mp), "rapidocr/models"))


excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "gliner",
    "tokenizers",
    "sentencepiece",
    "safetensors",
    "huggingface_hub",
    "sympy",
    "scipy",
    "pandas",
    "matplotlib",
    "pytest",
    "IPython",
    "tkinter",
]

a = Analysis(
    ["src/server.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DocumentAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DocumentAI",
)
