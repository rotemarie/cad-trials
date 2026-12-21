import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from cad_trials.drawings.edges import cleanup  # noqa: E402
from cad_trials.drawings.link3d import (is_frontal, link, model_edges, project_points,  # noqa: E402
                                        view_type)
from cad_trials.drawings.project import normalize, project  # noqa: E402
from cad_trials.drawings.views import views_for  # noqa: E402

V = {v.name: v for v in views_for("test-part")}


def shape(wp):
    return normalize(wp.val().wrapped)


@pytest.fixture(scope="module")
def box():
    return shape(cq.Workplane().box(1, 0.6, 0.4))


@pytest.fixture(scope="module")
def cyl():
    return shape(cq.Workplane().cylinder(1.0, 0.3))  # axis Z


def drawn(s, name):
    return cleanup(project(s, V[name]))


def test_projection_matches_exporter(box):
    """Projected box vertices land exactly on the exporter's line endpoints, in every view."""
    verts = np.unique(np.vstack([e.points for e in model_edges(box)]).round(9), axis=0)
    for name in V:
        p = project_points(verts, V[name])
        for e in drawn(box, name):
            for q in (e.points[0], e.points[-1]):
                assert np.linalg.norm(p - q, axis=1).min() < 1e-6, name


def test_box_each_edge_links_to_one_visible_model_edge(box):
    for name in ("obl0", "front"):
        edges = drawn(box, name)
        lk = link(edges, box, V[name])
        assert all(len(s) == 1 for s in lk.src3d), name
        assert len({s[0] for s in lk.src3d}) == len(edges)  # no model edge used twice


def test_front_view_picks_the_near_edge(box):
    """In the front view each drawn line is also the projection of a hidden back edge; the visible
    (nearer) one must be chosen."""
    v = V["front"]
    edges = drawn(box, "front")
    lk = link(edges, box, v)
    d = np.asarray(v.dir)
    model = lk.model
    for s in lk.src3d:
        e3 = model[s[0]]
        twins = [m for m in model if m.type == "line" and m.index != e3.index and
                 np.allclose(project_points(m.points, v), project_points(e3.points, v), atol=1e-9)]
        for t in twins:
            assert -(e3.points.mean(0) @ d) > -(t.points.mean(0) @ d)


def test_outlines_have_no_model_edge(cyl):
    edges = drawn(cyl, "obl0")
    lk = link(edges, cyl, V["obl0"])
    for e, s in zip(edges, lk.src3d):
        if e.kind == "outline":
            assert s == []
        else:
            assert len(s) >= 1


def test_frontal_and_view_type(box, cyl):
    assert view_type(V["front"]) == "orthographic" and view_type(V["obl0"]) == "oblique"
    lk = link(drawn(box, "front"), box, V["front"])
    assert all(is_frontal(lk.model[s[0]], V["front"]) for s in lk.src3d)
    lk = link(drawn(box, "obl0"), box, V["obl0"])
    assert not any(is_frontal(lk.model[s[0]], V["obl0"]) for s in lk.src3d)
    circles = [m for m in model_edges(cyl) if m.type == "circle"]
    assert circles and all(is_frontal(c, V["top"]) for c in circles)
    assert not any(is_frontal(c, V["obl0"]) for c in circles)


def test_lift_returns_the_visible_3d_point(box):
    v = V["obl0"]
    edges = drawn(box, "obl0")
    lk = link(edges, box, v)
    for i, e in enumerate(edges):
        p3 = lk.lift(i, e.points[0])
        assert p3 is not None
        assert np.linalg.norm(project_points(p3, v)[0] - e.points[0]) < 1e-6
