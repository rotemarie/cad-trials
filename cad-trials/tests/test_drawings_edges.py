import numpy as np

from cad_trials.drawings.edges import cleanup, junctions
from cad_trials.drawings.project import Edge2D


def line(p0, p1, kind="sharp"):
    pts = np.array([p0, p1], float)
    return Edge2D("line", kind, {"p0": list(p0), "p1": list(p1)}, pts)


def arc(c, r, s, e, kind="sharp"):
    t = np.radians(np.linspace(s, e, 65))
    pts = np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    return Edge2D("arc", kind, {"center": list(c), "radius": r, "start_deg": s, "end_deg": e}, pts)


def test_drops_short_and_degenerate():
    assert len(cleanup([line((0, 0), (1, 0)), line((0, 0), (0.001, 0)), line((0, 0), (0, 0))])) == 1


def test_merges_contiguous_collinear():
    out = cleanup([line((0, 0), (0.5, 0)), line((0.5, 0), (1, 0))])
    assert len(out) == 1
    assert sorted([out[0].params["p0"], out[0].params["p1"]]) == [[0, 0], [1, 0]]


def test_merges_reversed_collinear():
    out = cleanup([line((0.5, 0), (0, 0)), line((0.5, 0), (1, 0))])
    assert len(out) == 1 and out[0].length == 1


def test_merges_contiguous_cocircular_arcs():
    out = cleanup([arc((0, 0), 1, 0, 90), arc((0, 0), 1, 90, 180)])
    assert len(out) == 1 and out[0].type == "arc"
    assert (out[0].params["start_deg"], out[0].params["end_deg"]) == (0, 180)


def test_arcs_closing_become_circle():
    out = cleanup([arc((0, 0), 1, 0, 200), arc((0, 0), 1, 200, 360)])
    assert len(out) == 1 and out[0].type == "circle" and out[0].params["radius"] == 1


def test_keeps_non_contiguous_collinear():
    assert len(cleanup([line((0, 0), (0.4, 0)), line((0.6, 0), (1, 0))])) == 2


def test_keeps_collinear_of_different_kind():
    assert len(cleanup([line((0, 0), (0.5, 0)), line((0.5, 0), (1, 0), kind="outline")])) == 2


def test_square_corners_and_t():
    sq = [line((0, 0), (1, 0)), line((1, 0), (1, 1)), line((1, 1), (0, 1)), line((0, 1), (0, 0)),
          line((0.5, 0), (0.5, 0.5))]
    j = junctions(sq)
    assert sum(x["type"] == "corner" for x in j) == 4
    t = [x for x in j if x["type"] == "T"]
    assert len(t) == 1 and sorted(t[0]["edges"]) == [0, 4] and np.allclose(t[0]["point"], (0.5, 0))


def test_t_on_arc():
    j = junctions([arc((0, 0), 1, 0, 180), line((0, 1), (0, 2))])
    assert [x["type"] for x in j] == ["T"]


def test_free_ends_are_not_junctions():
    assert junctions([line((0, 0), (1, 0))]) == []


def test_edge_on_plate_view_is_empty_not_degenerate():  # Review Focus 1
    assert cleanup([line((0, 0), (0, 0))] * 3) == []


def test_projected_cylinder_caps_merge():
    import pytest
    cq = pytest.importorskip("cadquery")
    from cad_trials.drawings.project import normalize, project
    from cad_trials.drawings.views import views_for
    s = normalize(cq.Workplane().cylinder(1.0, 0.3).val().wrapped)
    out = cleanup(project(s, views_for("test-part")[3]))
    assert sorted(e.type for e in out) == ["ellipse", "ellipse_arc", "line", "line"]


def test_cleanup_scales_to_dense_views():  # review #3: was ~111 s
    import time
    edges = []
    for k in range(150):
        y = k * 0.01
        edges += [line((0, y), (0.2, y)), line((0.2, y), (0.5, y)), line((0.5, y), (1, y))]
        edges.append(line((2 + k * 0.01, 0), (2 + k * 0.01, 1)))
    t0 = time.time()
    out = cleanup(edges)
    assert len(out) == 300
    assert time.time() - t0 < 5
