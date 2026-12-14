import json

import numpy as np
import pytest

pytest.importorskip("cadquery")
from svgpathtools import svg2paths  # noqa: E402

from cad_trials.drawings.project import Edge2D  # noqa: E402
from cad_trials.drawings.views import views_for  # noqa: E402
from cad_trials.drawings.writers import check_consistency, sample_edge, write_view  # noqa: E402

FRONT = views_for("1")[0]


def edge(type_, **params):
    e = Edge2D(type_, "sharp", params, np.zeros((0, 2)))
    e.points = sample_edge(type_, params)
    return e


ALL_TYPES = [
    edge("line", p0=[0, 0], p1=[1, 0.5]),
    edge("circle", center=[0.2, 0.3], radius=0.1),
    edge("arc", center=[0.5, 0.5], radius=0.2, start_deg=30, end_deg=250),
    edge("ellipse", center=[-0.3, 0.1], radii=[0.2, 0.08], rotation_deg=25),
    edge("ellipse_arc", center=[0.1, -0.4], radii=[0.3, 0.1], rotation_deg=-40, start_deg=200, end_deg=420),
    edge("bspline", degree=3, poles=[[0, 0], [0.2, 0.4], [0.5, -0.2], [0.7, 0.3], [1, 0]],
         knots=[0, 0, 0, 0, 0.5, 1, 1, 1, 1]),
]


@pytest.fixture
def written(tmp_path):
    write_view(tmp_path, "abc", "1", FRONT, ALL_TYPES, [])
    return tmp_path / "view_front.svg", tmp_path / "view_front.json"


def test_roundtrip_each_type(written):
    assert check_consistency(*written)


def test_svg_contract(written):
    svg, _ = written
    txt = svg.read_text()
    assert "transform" not in txt and txt.count("<path") == len(ALL_TYPES)
    paths, _ = svg2paths(str(svg))
    assert len(paths) == len(ALL_TYPES)


def test_json_schema(written):
    d = json.loads(written[1].read_text())
    assert d["source"] == "abc" and d["id"] == "1" and d["view"] == "front"
    assert set(d["camera"]) == {"dir", "up", "azimuth_deg", "elevation_deg"}
    assert [e["i"] for e in d["edges"]] == list(range(len(ALL_TYPES)))
    assert [e["type"] for e in d["edges"]] == [e.type for e in ALL_TYPES]
    assert all(e["kind"] == "sharp" for e in d["edges"]) and d["junctions"] == []


def test_consistency_detects_mismatch(written):
    svg, js = written
    d = json.loads(js.read_text())
    d["edges"][2]["radius"] += 0.01
    js.write_text(json.dumps(d))
    assert not check_consistency(svg, js)


def test_consistency_detects_extra_svg_path(written):
    svg, js = written
    svg.write_text(svg.read_text().replace("</svg>", '<path d="M 5 5 L 6 6" fill="none" stroke="black"/></svg>'))
    assert not check_consistency(svg, js)


def test_sample_arc_endpoints():
    p = sample_edge("arc", {"center": [0, 0], "radius": 1, "start_deg": 0, "end_deg": 90})
    assert np.allclose(p[0], (1, 0)) and np.allclose(p[-1], (0, 1))  # y down: 90° points to +y


@pytest.mark.parametrize("make", [
    lambda cq: cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3),
    lambda cq: cq.Workplane().cylinder(1.0, 0.3),
    lambda cq: cq.Workplane().box(1, 0.6, 0.4).edges().fillet(0.08),
    lambda cq: cq.Workplane().sphere(0.5),
    # outlines of a revolved spline profile come out of HLR as degree 4-8 B-splines (review #1)
    lambda cq: cq.Workplane("XZ").moveTo(0, 0).lineTo(1, 0).spline([(1.2, 0.5), (0.6, 1.2)], includeCurrent=True)
    .lineTo(0, 1.2).close().revolve(360, (0, 0, 0), (0, 1, 0)),
    # a closed (periodic) spline profile (review #2)
    lambda cq: cq.Workplane().spline([(2, 0), (1.5, 1.2), (0, 1.6), (-1.4, 1), (-2, 0), (-1, -1.5), (0.5, -1.4)],
                                     periodic=True).close().extrude(1).faces(">Z").workplane().hole(0.5),
])
def test_projected_parts_roundtrip(tmp_path, make):
    import cadquery as cq
    from cad_trials.drawings.edges import cleanup, junctions
    from cad_trials.drawings.project import normalize, project
    s = normalize(make(cq).val().wrapped)
    for v in views_for("p"):
        edges = cleanup(project(s, v))
        for e in edges:  # the projection's own samples lie on the curve its parameters describe
            assert _max_dist(e.points, sample_edge(e.type, e.params)) < 1e-4, (v.name, e.type)
        write_view(tmp_path, "abc", "p", v, edges, junctions(edges))
        assert check_consistency(tmp_path / f"view_{v.name}.svg", tmp_path / f"view_{v.name}.json"), v.name


def _max_dist(q, line):
    from cad_trials.drawings.writers import _dist_to_polyline
    return _dist_to_polyline(np.asarray(q, float), line).max()


def _wiggly_poles(n, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    return np.c_[x, 0.1 * rng.standard_normal(n)].tolist()


def test_many_span_cubic_is_consistent(tmp_path):
    # ABC 00000003: a cubic with 105 poles → ~100 Bezier segments in the SVG (check was too coarse)
    n = 105
    knots = [0.0] * 4 + list(np.linspace(0, 1, n - 2)[1:-1]) + [1.0] * 4
    e = edge("bspline", degree=3, poles=_wiggly_poles(n, 0), knots=knots)
    write_view(tmp_path, "abc", "1", FRONT, [e], [])
    assert check_consistency(tmp_path / "view_front.svg", tmp_path / "view_front.json")


def test_high_degree_single_span_is_consistent(tmp_path):
    # ABC 00000040, right view: a closed degree-10 loop whose poles swing far off the curve;
    # the single cubic fit missed it by 0.007
    poles = [[0.061393006, -0.470253718], [0.015793152, -1.241376954], [-0.098737735, -3.178159814],
             [-0.150899896, -4.06020785], [-0.141982635, -3.909371732], [-0.10115882, -3.219002626],
             [-0.052483501, -2.395882583], [-0.009146276, -1.663044706], [0.024022522, -1.102163435],
             [0.046906068, -0.715208874], [0.061392248, -0.470253718]]
    knots = [0.022147164] * 11 + [0.455722721] * 11
    e = edge("bspline", degree=10, poles=poles, knots=knots)
    write_view(tmp_path, "abc", "1", FRONT, [e], [])
    assert check_consistency(tmp_path / "view_front.svg", tmp_path / "view_front.json")
