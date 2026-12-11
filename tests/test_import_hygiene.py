"""Tests must import the installed package, never `src.` paths or sys.path hacks."""
import pathlib
import re

BAD = re.compile(r"^\s*(from|import)\s+src[\. ]|sys\.path\.(insert|append)", re.M)


def test_no_src_imports_or_path_hacks():
    here = pathlib.Path(__file__).parent
    offenders = [p.name for p in here.glob("test_*.py")
                 if p.name != pathlib.Path(__file__).name and BAD.search(p.read_text(encoding="utf-8"))]
    assert not offenders, f"inconsistent imports in: {offenders}"
