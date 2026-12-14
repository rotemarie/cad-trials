import numpy as np

from cad_trials.drawings.views import views_for


def test_five_views_in_order():
    assert [v.name for v in views_for("00000050")] == ["front", "top", "right", "obl0", "obl1"]


def test_fixed_views():
    v = {x.name: x for x in views_for("1")}
    assert v["front"].dir == (0, 1, 0)
    assert v["top"].dir == (0, 0, -1)
    assert v["right"].dir == (-1, 0, 0)


def test_oblique_ranges_and_quadrants():
    for pid in map(str, range(200)):
        o0, o1 = views_for(pid)[3:]
        assert 20 <= o0.elevation_deg <= 40 and 20 <= o1.elevation_deg <= 40
        assert int(o0.azimuth_deg // 90) != int(o1.azimuth_deg // 90)


def test_deterministic_per_part():
    assert views_for("abc") == views_for("abc")
    assert views_for("abc") != views_for("abd")


def test_unit_dirs_and_up_orthogonal():
    for v in views_for("7"):
        assert abs(np.linalg.norm(v.dir) - 1) < 1e-9
        assert abs(np.linalg.norm(v.up) - 1) < 1e-9
        assert abs(np.dot(v.dir, v.up)) < 1e-9


def test_oblique_looks_down_at_part():
    # An oblique camera sits above the part, so its viewing direction points downward.
    for v in views_for("42")[3:]:
        assert v.dir[2] < 0
