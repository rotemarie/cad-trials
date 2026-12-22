import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location("make_main_figure", HERE / "make_main_figure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_builds_pdf_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # inputs must resolve relative to the script, not the cwd
    mod = load()
    for build in (mod.build, mod.build_data):
        out = build(tmp_path / f"{build.__name__}.pdf")
        assert out.exists() and out.read_bytes()[:4] == b"%PDF"
        assert os.path.getsize(out) > 20_000
