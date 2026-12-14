import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402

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


@pytest.fixture(scope="module")
def fbox():
    return shape(cq.Workplane().box(1, 0.6, 0.4).edges("|Z").fillet(0.1))


@pytest.fixture(scope="module")
def plate():
    return shape(cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3))


def bbox(s):
    b = Bnd_Box()
    BRepBndLib.Add_s(s, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return np.array([x1 - x0, y1 - y0, z1 - z0]), np.array([x0 + x1, y0 + y1, z0 + z1]) / 2


def test_normalized_extent(box):
    dims, center = bbox(box)
    assert abs(dims.max() - 1) < 1e-6
    assert np.allclose(center, 0, atol=1e-6)


def test_box_edge_counts(box):
    assert len(project(box, V["obl0"])) == 9
    for n in ("front", "top", "right"):
        assert len(project(box, V[n])) == 4, n


def test_box_edges_are_sharp_lines(box):
    e = project(box, V["obl1"])
    assert {x.type for x in e} == {"line"} and {x.kind for x in e} == {"sharp"}


def test_cylinder_has_outlines_no_seam(cyl):
    e = project(cyl, V["right"])
    assert sum(x.kind == "outline" for x in e) == 2
    # front view: the seam lies exactly on one outline, so that line is drawn once (labelled sharp)
    assert len(project(cyl, V["front"])) == 4  # 2 side lines + the 2 caps seen edge-on


def test_cylinder_seam_never_drawn(cyl):
    # The seam is a modelling artifact; only the 2 outlines run along the cylinder's side.
    for n in ("front", "right", "obl0", "obl1"):
        side = [x for x in project(cyl, V[n]) if x.type == "line" and np.ptp(x.points[:, 1]) > 0.5]
        assert len(side) == 2, n
        if n != "front":  # see test_cylinder_has_outlines_no_seam
            assert all(x.kind == "outline" for x in side), n


def test_edge_on_circle_is_a_line(cyl):
    assert {x.type for x in project(cyl, V["front"])} == {"line"}


def test_filleted_box_oblique_no_tangent_lines(fbox):
    # 4 vertical fillet strips: their tangent boundaries must not be drawn; only outlines may be.
    e = project(fbox, V["obl0"])
    vertical_sharp = [x for x in e if x.kind == "sharp" and x.type == "line"
                      and abs(x.points[0, 0] - x.points[-1, 0]) < 1e-6]
    assert len(vertical_sharp) == 0


def test_filleted_box_no_tangent_lines(fbox):
    e = project(fbox, V["top"])
    assert len(e) == 8
    assert {x.type for x in e} == {"line", "arc"}


def test_plate_hole_circle_top_ellipse_oblique(plate):
    assert any(x.type == "circle" for x in project(plate, V["top"]))
    assert any(x.type in ("ellipse", "ellipse_arc") for x in project(plate, V["obl0"]))


def test_points_match_params_for_lines(box):
    for e in project(box, V["obl0"]):
        assert np.allclose(e.points[0], e.params["p0"], atol=1e-6)
        assert np.allclose(e.points[-1], e.params["p1"], atol=1e-6)


def test_drawing_is_y_down():
    # A narrow boss on top of a wide block: in the front view the top (+Z) is at the smallest y,
    # so the points with the smallest y belong to the narrow boss.
    s = shape(cq.Workplane().box(1, 0.6, 0.4).faces(">Z").workplane().rect(0.2, 0.2).extrude(0.3))
    p = np.concatenate([e.points for e in project(s, V["front"])])
    top = p[p[:, 1] < p[:, 1].min() + 1e-6]
    bottom = p[p[:, 1] > p[:, 1].max() - 1e-6]
    assert np.ptp(top[:, 0]) < 0.25 < np.ptp(bottom[:, 0])
