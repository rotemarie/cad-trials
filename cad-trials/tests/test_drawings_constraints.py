from collections import Counter

import pytest

cq = pytest.importorskip("cadquery")

from cad_trials.drawings.constraints import label  # noqa: E402
from cad_trials.drawings.edges import cleanup, junctions  # noqa: E402
from cad_trials.drawings.link3d import link  # noqa: E402
from cad_trials.drawings.project import normalize, project  # noqa: E402
from cad_trials.drawings.views import views_for  # noqa: E402

V = {v.name: v for v in views_for("test-part")}


def shape(wp):
    return normalize(wp.val().wrapped)


def labels(s, name):
    edges = cleanup(project(s, V[name]))
    out = label(edges, junctions(edges), link(edges, s, V[name]))
    return edges, out


def count(out, **filt):
    return Counter(c["type"] for c in out["constraints"]
                   if all(c[k] == v for k, v in filt.items()))


@pytest.fixture(scope="module")
def box():
    return shape(cq.Workplane().box(1, 0.6, 0.4))


@pytest.fixture(scope="module")
def cyl():
    return shape(cq.Workplane().cylinder(1.0, 0.3))  # axis Z


@pytest.fixture(scope="module")
def plate():
    return shape(cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3))


@pytest.fixture(scope="module")
def step():
    """A low slab with a tall block standing on its back half: edges of the slab pass behind it."""
    slab = cq.Workplane().box(1, 1, 0.2, centered=(True, True, False))
    tower = cq.Workplane().box(0.4, 0.4, 0.8, centered=(True, True, False)).translate((0, 0.2, 0))
    return shape(slab.union(tower))


def test_box_oblique(box):
    edges, out = labels(box, "obl0")
    assert out["view_type"] == "oblique" and out["frontal"] == []
    c = count(out)
    assert c["coincident"] == 11  # 4 corners of 3 edges + 3 of 2, as stars
    assert c["vertical"] == 3
    assert c["parallel"] == 4  # X and Y directions, 3 lines each, as stars
    assert c["equal_length"] == 6  # X, Y and Z groups
    assert {x["basis"] for x in out["constraints"]} == {"intent"}
    assert {x["class"] for x in out["constraints"]} == {"core"}
    assert sum(out["accidental"].values()) == 0


def test_box_front_view_adds_view_dependent(box):
    edges, out = labels(box, "front")
    assert out["view_type"] == "orthographic" and len(out["frontal"]) == 4
    assert count(out, **{"class": "core"}) == Counter(coincident=4, vertical=2, equal_length=2)
    assert count(out, **{"class": "view_dependent"}) == Counter(horizontal=2)
    assert "parallel" not in count(out) and "perpendicular" not in count(out)  # implied by V/H


def test_cylinder_oblique_silhouettes_and_rims(cyl):
    edges, out = labels(cyl, "obl0")
    c = count(out)
    assert count(out, basis="silhouette")["tangent"] == 4  # each side line tangent to both rims
    assert count(out, basis="silhouette")["vertical"] == 2
    assert count(out, basis="intent")["equal"] == 1  # top and bottom rims: same radius, parallel planes
    assert "concentric" not in c  # coaxial, but different planes: centers differ in a 3/4 view
    assert sum(out["accidental"].values()) == 0


def test_cylinder_front_and_top(cyl):
    _, out = labels(cyl, "front")  # rims seen edge-on: horizontal lines of equal length
    assert count(out, **{"class": "view_dependent"})["horizontal"] == 2
    assert count(out)["equal_length"] == 1
    _, out = labels(cyl, "top")  # both rims project onto one circle; only the top one is visible
    assert out["frontal"] and all(c["basis"] == "intent" for c in out["constraints"])


def test_plate_hole(plate):
    _, out = labels(plate, "obl0")
    assert count(out, basis="intent")["equal"] >= 1  # hole rims on top and bottom faces
    assert "concentric" not in count(out)
    _, out = labels(plate, "top")
    assert sum(out["accidental"].values()) == 0


def test_step_occlusion_is_visibility(step):
    edges, out = labels(step, "obl0")
    vis = [c for c in out["constraints"] if c["basis"] == "visibility"]
    assert vis, "slab edges passing behind the tower must end on it"
    assert all(c["type"] in ("point_on", "coincident") for c in vis)


def test_labels_are_valid_references(box, cyl, step):
    for s in (box, cyl, step):
        for name in V:
            edges, out = labels(s, name)
            for c in out["constraints"]:
                for i, sub in c["refs"]:
                    assert 0 <= i < len(edges)
                    if sub in ("start", "end"):
                        assert edges[i].type not in ("circle", "ellipse")
