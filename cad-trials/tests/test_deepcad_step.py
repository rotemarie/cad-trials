import csv
from pathlib import Path

import pytest

pytest.importorskip("cadquery")

from cad_trials.drawings.deepcad_step import convert_dir, json_to_solid  # noqa: E402
from cad_trials.drawings.filters import load_part  # noqa: E402

FIX = Path(__file__).parent / "data" / "deepcad_json"
SIMPLE, SYMMETRIC, CUT_TWO_SIDES, INTERSECT = "00717314", "00711299", "00715788", "00377937"


def volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return g.Mass()


@pytest.mark.parametrize("pid", [SIMPLE, SYMMETRIC, CUT_TWO_SIDES, INTERSECT])
def test_json_to_solid_is_valid(pid):
    from OCP.BRepCheck import BRepCheck_Analyzer
    shape = json_to_solid(FIX / f"{pid}.json")
    assert BRepCheck_Analyzer(shape).IsValid()
    assert volume(shape) > 1e-6


def test_convert_dir_writes_loadable_steps(tmp_path):
    convert_dir(FIX, tmp_path)
    for pid in (SIMPLE, SYMMETRIC, CUT_TWO_SIDES, INTERSECT):
        shape, reason = load_part(tmp_path / f"{pid}.step")
        assert reason in ("ok", "multi_body"), pid
    with open(tmp_path / "convert_00.csv") as f:
        assert {r["id"]: r["status"] for r in csv.DictReader(f)}[SIMPLE] == "ok"


def test_bad_json_is_logged_not_raised(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "00000001.json").write_text("{not json")
    convert_dir(src, tmp_path / "out")
    with open(tmp_path / "out" / "convert_00.csv") as f:
        assert next(csv.DictReader(f))["status"].startswith("failed:")
    assert not (tmp_path / "out" / "00000001.step").exists()


def test_resume_skips_done(tmp_path):
    convert_dir(FIX, tmp_path)
    before = (tmp_path / f"{SIMPLE}.step").stat().st_mtime_ns
    convert_dir(FIX, tmp_path)
    assert (tmp_path / f"{SIMPLE}.step").stat().st_mtime_ns == before
    with open(tmp_path / "convert_00.csv") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_sample_is_deterministic_and_sharded(tmp_path):
    convert_dir(FIX, tmp_path / "a", sample=2, seed=3)
    convert_dir(FIX, tmp_path / "b", sample=2, seed=3, shard=0, nshards=2)
    convert_dir(FIX, tmp_path / "b", sample=2, seed=3, shard=1, nshards=2)
    a = sorted(p.name for p in (tmp_path / "a").glob("*.step"))
    b = sorted(p.name for p in (tmp_path / "b").glob("*.step"))
    assert len(a) == 2 and a == b


def test_empty_sequence_has_its_own_status(tmp_path):
    # DeepCAD's parser yields no extrudes for some files (00000175); DeepCAD's own export fails on them too
    convert_dir(FIX.parent / "deepcad_json_empty", tmp_path)
    with open(tmp_path / "convert_00.csv") as f:
        assert next(csv.DictReader(f))["status"] == "failed:empty_sequence"
