"""Verify test import hygiene without blocking the rebuilt `src.*` package hierarchy.

Historical note: `test_import_hygiene.py` originally forbade `from src.*` imports when
only `src/aadhar_extractor/` existed. After Phase 2 rebuilt the pipeline under `src.*`
(`src/document_ai.py`, `src/api/app.py`, etc.) and `pytest.ini` configured
`pythonpath = . src`, banning `src.*` became obsolete. This check preserves genuine
import hygiene across all tests:
1. Never mutate `sys.path` via `sys.path.insert` / `sys.path.append`.
2. Never import the legacy package as `src.aadhar_extractor` (legacy tests must use `aadhar_extractor.*`).
3. Every `src.<top_module>` import in tests must resolve to an existing module or package under `src/`.
"""

import pathlib
import re

SYS_PATH_HACK = re.compile(r"sys\.path\.(insert|append)", re.M)
MIXED_LEGACY_IMPORT = re.compile(r"^\s*(?:from|import)\s+src\.aadhar_extractor\b", re.M)
SRC_TOP_IMPORT = re.compile(r"^\s*(?:from\s+src\.([A-Za-z_][A-Za-z0-9_]*)|import\s+src\.([A-Za-z_][A-Za-z0-9_]*))", re.M)


def test_no_sys_path_hacks_or_invalid_src_imports():
    here = pathlib.Path(__file__).parent
    src_root = here.parent / "src"
    sys_path_offenders = []
    mixed_legacy_offenders = []
    broken_src_targets = []

    for path in sorted(here.glob("test_*.py")):
        if path.name == pathlib.Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8")
        if SYS_PATH_HACK.search(text):
            sys_path_offenders.append(path.name)
        if MIXED_LEGACY_IMPORT.search(text):
            mixed_legacy_offenders.append(path.name)
        for m in SRC_TOP_IMPORT.finditer(text):
            mod = m.group(1) or m.group(2)
            if not ((src_root / f"{mod}.py").exists() or (src_root / mod / "__init__.py").exists()):
                broken_src_targets.append(f"{path.name}: src.{mod}")

    assert not sys_path_offenders, f"sys.path mutations in: {sys_path_offenders}"
    assert not mixed_legacy_offenders, f"legacy src.aadhar_extractor imports in: {mixed_legacy_offenders}"
    assert not broken_src_targets, f"missing src modules imported in tests: {broken_src_targets}"
