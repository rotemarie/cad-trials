import csv
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

cq = pytest.importorskip("cadquery")

from cad_trials.drawings.export import export_shard  # noqa: E402
from cad_trials.drawings.writers import check_consistency  # noqa: E402

PLATE = cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3).val()
PARTS = {
    "boss": cq.Workplane().box(1, 0.6, 0.4).faces(">Z").workplane().rect(0.2, 0.2).extrude(0.3).val(),
    "box": cq.Workplane().box(1, 0.6, 0.4).val(),
    "plate": PLATE,
    "plate_dup": PLATE.translate(cq.Vector(5, 0, 0)).scale(3),
    "two": cq.Workplane().pushPoints([(0, 0), (3, 0)]).box(1, 1, 1).val(),
}


@pytest.fixture(scope="module")
def steps(tmp_path_factory):
    d = tmp_path_factory.mktemp("steps")
    for name, shape in PARTS.items():
        shape.exportStep(str(d / f"{name}.step"))
    return d


def rows(path):
    with open(path) as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def test_end_to_end(steps, tmp_path):
    export_shard(steps, tmp_path, "abc")
    idx = rows(tmp_path / "abc" / "index_00.csv")
    assert {k: v["status"] for k, v in idx.items()} == {
        "boss": "ok", "box": "skipped:trivial", "plate": "ok",
        "plate_dup": "skipped:duplicate", "two": "skipped:multi_body"}
    assert len(list((tmp_path / "abc" / "plate").glob("view_*.svg"))) == 5
    assert idx["plate"]["hash"] == idx["plate_dup"]["hash"] != ""
    assert int(idx["plate"]["n_top"]) >= 5  # 4 sides + the hole
    assert not list((tmp_path / "abc").glob("*.tmp"))
    for s in (tmp_path / "abc").rglob("view_*.svg"):
        assert check_consistency(s, s.with_suffix(".json")), s


def test_sharding_partitions(steps, tmp_path):
    export_shard(steps, tmp_path, "abc", shard=0, nshards=2)
    export_shard(steps, tmp_path, "abc", shard=1, nshards=2)
    ids = list(rows(tmp_path / "abc" / "index_00.csv")) + list(rows(tmp_path / "abc" / "index_01.csv"))
    assert sorted(ids) == sorted(PARTS)


def test_resume_no_duplicate_rows(steps, tmp_path):  # Review Focus 4
    export_shard(steps, tmp_path, "abc")
    before = (tmp_path / "abc" / "plate" / "view_top.json").stat().st_mtime_ns
    export_shard(steps, tmp_path, "abc")
    with open(tmp_path / "abc" / "index_00.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    assert sorted(ids) == sorted(PARTS)
    assert (tmp_path / "abc" / "plate" / "view_top.json").stat().st_mtime_ns == before


def test_timeout_skips_and_continues(steps, tmp_path, monkeypatch):  # Review Focus 3
    (tmp_path / "slow_worker.py").write_text(textwrap.dedent("""
        import time
        from cad_trials.drawings.export import export_part
        def run(step_path, *a, **k):
            if step_path.stem == "boss":
                time.sleep(60)
            return export_part(step_path, *a, **k)
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "out"
    export_shard(steps, out, "abc", timeout=8, worker="slow_worker:run")
    idx = rows(out / "abc" / "index_00.csv")
    assert idx["boss"]["status"] == "skipped:timeout"
    assert idx["plate"]["status"] == "ok"
    assert not (out / "abc" / "boss").exists() and not list((out / "abc").glob("*.tmp"))


def test_abc_id_is_leading_number(tmp_path):
    PLATE.exportStep(str(tmp_path / "00000050_58e0c0e7f0b44c4fb5e7f2c8_step_000.step"))
    export_shard(tmp_path, tmp_path / "out", "abc")
    assert list(rows(tmp_path / "out" / "abc" / "index_00.csv")) == ["00000050"]


def test_cli(steps, tmp_path):
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "cad_trials.drawings.export", str(steps), str(tmp_path),
                        "--source", "deepcad", "--limit", "3"],
                       cwd=root, env={"PYTHONPATH": str(root), "PATH": ""}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(rows(tmp_path / "deepcad" / "index_00.csv")) == 3


def test_shard_count_is_fixed_per_output(steps, tmp_path):  # review #4
    export_shard(steps, tmp_path, "abc", shard=0, nshards=2)
    with pytest.raises(ValueError, match="nshards"):
        export_shard(steps, tmp_path, "abc", shard=1, nshards=3)


def test_inconsistent_view_is_skipped(steps, tmp_path, monkeypatch):  # review #1/#7: SVG/JSON gate
    (tmp_path / "bad_writer.py").write_text(textwrap.dedent("""
        import cad_trials.drawings.writers as w
        from cad_trials.drawings.export import export_part
        def run(*a, **k):
            w._svg_d = lambda t, p: "M 9 9 L 10 10"  # every SVG path drawn in the wrong place
            return export_part(*a, **k)
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "out"
    export_shard(steps, out, "abc", worker="bad_writer:run")
    idx = rows(out / "abc" / "index_00.csv")
    assert idx["plate"]["status"] == "skipped:inconsistent"
    assert not (out / "abc" / "plate").exists()


def test_empty_nshards_marker_from_a_concurrent_task(steps, tmp_path):
    # 32 array tasks start together; one can read the marker while another is still writing it
    (tmp_path / "abc").mkdir(parents=True)
    (tmp_path / "abc" / "nshards.txt").write_text("")
    export_shard(steps, tmp_path, "abc", shard=0, nshards=2)
    assert (tmp_path / "abc" / "nshards.txt").read_text() == "2"
    assert len(rows(tmp_path / "abc" / "index_00.csv")) == 3
