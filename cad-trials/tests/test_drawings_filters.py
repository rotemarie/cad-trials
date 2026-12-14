import pytest

cq = pytest.importorskip("cadquery")

from cad_trials.drawings.filters import geometry_hash, is_trivial, load_part  # noqa: E402
from cad_trials.drawings.project import normalize  # noqa: E402


def step_of(tmp_path, name, shape):
    p = tmp_path / f"{name}.step"
    shape.exportStep(str(p))
    return p


BOX = cq.Workplane().box(1, 0.6, 0.4).val()
CYL = cq.Workplane().cylinder(1.0, 0.3).val()
PLATE = cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3).val()
TWO_BOXES = cq.Workplane().pushPoints([(0, 0), (3, 0)]).box(1, 1, 1).val()


def test_load_ok(tmp_path):
    shape, reason = load_part(step_of(tmp_path, "plate", PLATE))
    assert reason == "ok" and shape is not None


def test_load_garbage(tmp_path):
    p = tmp_path / "x.step"
    p.write_text("junk")
    assert load_part(p) == (None, "load_failed")


def test_load_missing_file(tmp_path):
    assert load_part(tmp_path / "nope.step") == (None, "load_failed")


def test_multi_body(tmp_path):  # Review Focus 2
    assert load_part(step_of(tmp_path, "two", TWO_BOXES)) == (None, "multi_body")


def test_shell_only(tmp_path):  # Review Focus 2
    assert load_part(step_of(tmp_path, "shell", BOX.Shells()[0])) == (None, "no_solid")


def test_trivial():
    assert is_trivial(BOX.wrapped) and is_trivial(CYL.wrapped)
    assert not is_trivial(PLATE.wrapped)


def test_hash_same_part_moved_scaled():
    moved = BOX.translate(cq.Vector(3, 1, 0)).scale(2)
    assert geometry_hash(normalize(BOX.wrapped)) == geometry_hash(normalize(moved.wrapped))


def test_hash_differs():
    assert geometry_hash(normalize(BOX.wrapped)) != geometry_hash(normalize(PLATE.wrapped))


def test_hash_survives_step_roundtrip(tmp_path):
    shape, _ = load_part(step_of(tmp_path, "plate", PLATE))
    assert geometry_hash(normalize(shape)) == geometry_hash(normalize(PLATE.wrapped))
