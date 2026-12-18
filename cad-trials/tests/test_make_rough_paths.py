import csv
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("svgpathtools")

SCRIPT = Path(__file__).resolve().parents[1] / "synthetic" / "make_rough.py"

SVG = '<svg xmlns="http://www.w3.org/2000/svg"><path d="{d}" fill="none" stroke="black"/></svg>'
SHAPES = {
    "a": "M 0 0 L 10 0 L 10 6 L 0 6 Z M 2 2 L 8 2",
    "b": "M 0 0 L 4 9 L 8 0 Z M 1 1 L 7 1",
}


def make_tree(root, views=("view_front",)):
    for pid, d in SHAPES.items():
        for v in views:
            p = root / "abc" / pid / f"{v}.svg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(SVG.format(d=d))


def run(src, out, *extra):
    r = subprocess.run([sys.executable, str(SCRIPT), str(src), str(out), "--canvas", "256", *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def index_rows(out):
    with open(out / "index_00.csv") as f:
        return [(r["name"], r["source"]) for r in csv.DictReader(f)]


def test_same_stem_different_parts(tmp_path):  # Review Focus 5
    make_tree(tmp_path / "src")
    run(tmp_path / "src", tmp_path / "out")
    rows = index_rows(tmp_path / "out")
    assert sorted(r[1] for r in rows) == ["abc/a/view_front.svg", "abc/b/view_front.svg"]
    pngs = sorted((tmp_path / "out" / "png" / "04").glob("*.png"))
    assert len(pngs) == 2 and pngs[0].read_bytes() != pngs[1].read_bytes()


def test_exclude_views(tmp_path):
    make_tree(tmp_path / "src", views=("view_front", "view_obl0"))
    run(tmp_path / "src", tmp_path / "out", "--exclude-views", "front")
    assert sorted(r[1] for r in index_rows(tmp_path / "out")) == ["abc/a/view_obl0.svg", "abc/b/view_obl0.svg"]


def test_reads_exporter_output(tmp_path):
    cq = pytest.importorskip("cadquery")
    from cad_trials.drawings.export import export_shard
    steps = tmp_path / "steps"
    steps.mkdir()
    cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3).val().exportStep(str(steps / "plate.step"))
    cq.Workplane().cylinder(1.0, 0.3).faces(">Z").workplane().hole(0.2).val().exportStep(str(steps / "tube.step"))
    export_shard(steps, tmp_path / "drawings", "deepcad")
    run(tmp_path / "drawings", tmp_path / "out")
    assert len(index_rows(tmp_path / "out")) == 10  # 2 parts x 5 views
    assert len(list((tmp_path / "out" / "png" / "06").glob("*.png"))) == 10


def test_parts_and_split_filter(tmp_path):  # review #5
    make_tree(tmp_path / "src")
    (tmp_path / "src" / "abc" / "c.tmp").mkdir()
    (tmp_path / "src" / "abc" / "c.tmp" / "view_front.svg").write_text(SVG.format(d=SHAPES["a"]))
    (tmp_path / "parts.csv").write_text(
        "source,id,abc_id,hash,status,split\n"
        "abc,a,a,h1,ok,train\n"
        "abc,b,b,h2,skipped:duplicate_cross,\n")
    run(tmp_path / "src", tmp_path / "out", "--parts", str(tmp_path / "parts.csv"), "--split", "train")
    assert [r[1] for r in index_rows(tmp_path / "out")] == ["abc/a/view_front.svg"]
