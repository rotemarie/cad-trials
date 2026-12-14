"""Write one view as SVG (for make_rough.py) and JSON (exact edge ground truth), and check they agree.

Both files come from the same edge list, edge i ↔ the i-th <path>. Coordinates are normalized
drawing units, y down. Angles of arcs grow in the y-down frame, i.e. clockwise on screen, which is
SVG's sweep-flag 1. Ellipse angles are parametric, measured from the major axis.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from svgpathtools import svg2paths
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.Geom2dConvert import Geom2dConvert_BSplineCurveToBezierCurve
from OCP.TColgp import TColgp_Array1OfPnt2d
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.gp import gp_Pnt2d

N_CHECK = 400  # default samples per edge for sample_edge
CHECK_SPACING = 5e-5  # max sample spacing in the consistency check (normalized units)
MAX_SAMPLES = 400_000
MARGIN = 0.05


def sample_edge(type_: str, p: dict, n: int = N_CHECK) -> np.ndarray:
    """Dense points on an edge, computed from its JSON parameters only."""
    if type_ == "line":
        return np.linspace(p["p0"], p["p1"], n)
    if type_ in ("circle", "arc"):
        s, e = (0.0, 360.0) if type_ == "circle" else (p["start_deg"], p["end_deg"])
        t = np.radians(np.linspace(s, e, n))
        return np.c_[np.cos(t), np.sin(t)] * p["radius"] + p["center"]
    if type_ in ("ellipse", "ellipse_arc"):
        s, e = (0.0, 360.0) if type_ == "ellipse" else (p["start_deg"], p["end_deg"])
        return _ellipse_point(p, np.radians(np.linspace(s, e, n)))
    if type_ == "bspline":
        k, d = np.asarray(p["knots"], float), p["degree"]
        t = np.linspace(k[d], k[-d - 1], n)
        return BSpline(k, np.asarray(p["poles"], float), d)(t)
    raise ValueError(f"unknown edge type {type_}")


def _ellipse_point(p, t):
    a, b = p["radii"]
    r = math.radians(p["rotation_deg"])
    x, y = a * np.cos(t), b * np.sin(t)
    return np.c_[x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)] + p["center"]


def _f(v):
    return f"{v:.9g}"


def _pt(q):
    return f"{_f(q[0])} {_f(q[1])}"


def _svg_d(type_: str, p: dict) -> str:
    if type_ == "line":
        return f"M {_pt(p['p0'])} L {_pt(p['p1'])}"
    if type_ in ("circle", "ellipse"):
        rx, ry, rot = (p["radius"], p["radius"], 0.0) if type_ == "circle" else (*p["radii"], p["rotation_deg"])
        a, b = sample_edge(type_, p, 3)[[0, 1]]  # angle 0 and 180
        arc = f"A {_f(rx)} {_f(ry)} {_f(rot)} 0 1"
        return f"M {_pt(a)} {arc} {_pt(b)} {arc} {_pt(a)}"
    if type_ in ("arc", "ellipse_arc"):
        rx, ry, rot = (p["radius"], p["radius"], 0.0) if type_ == "arc" else (*p["radii"], p["rotation_deg"])
        a, b = sample_edge(type_, p, 2)
        large = 1 if p["end_deg"] - p["start_deg"] > 180 else 0
        return f"M {_pt(a)} A {_f(rx)} {_f(ry)} {_f(rot)} {large} 1 {_pt(b)}"
    if type_ == "bspline":
        beziers = _cubic_beziers(p)
        return f"M {_pt(beziers[0][0])} " + " ".join(f"C {_pt(c1)} {_pt(c2)} {_pt(c3)}" for _, c1, c2, c3 in beziers)
    raise ValueError(f"unknown edge type {type_}")


def _cubic_beziers(p: dict) -> list:
    """B-spline → list of cubic Bézier control quadruples (exact for degree ≤ 3, else fitted ≤ 1e-6)."""
    if p["degree"] > 3:
        return _hermite_cubics(p)
    knots = np.asarray(p["knots"], float)
    uniq, mults = [], []
    for k in knots:
        if uniq and abs(k - uniq[-1]) < 1e-12:
            mults[-1] += 1
        else:
            uniq.append(k)
            mults.append(1)
    poles = TColgp_Array1OfPnt2d(1, len(p["poles"]))
    for i, (x, y) in enumerate(p["poles"], 1):
        poles.SetValue(i, gp_Pnt2d(x, y))
    kk, mm = TColStd_Array1OfReal(1, len(uniq)), TColStd_Array1OfInteger(1, len(uniq))
    for i, (k, m) in enumerate(zip(uniq, mults), 1):
        kk.SetValue(i, k)
        mm.SetValue(i, m)
    bs = Geom2d_BSplineCurve(poles, kk, mm, p["degree"])
    if bs.Degree() < 3:
        bs.IncreaseDegree(3)
    conv = Geom2dConvert_BSplineCurveToBezierCurve(bs)
    out = []
    for i in range(1, conv.NbArcs() + 1):
        bz = conv.Arc(i)
        out.append([(bz.Pole(j).X(), bz.Pole(j).Y()) for j in range(1, 5)])
    return out


def _hermite_cubics(p: dict, tol: float = 1e-6, max_depth: int = 24) -> list:
    """Cubics matching the spline's points and tangents at their ends, halved until within tol."""
    k, d = np.asarray(p["knots"], float), p["degree"]
    f = BSpline(k, np.asarray(p["poles"], float), d)
    df = f.derivative()
    u = np.linspace(0, 1, 33)
    basis = np.c_[(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3]
    out = []

    def fit(a, b, depth):
        h = b - a
        p0, p3 = f(a), f(b)
        ctrl = np.array([p0, p0 + h / 3 * df(a), p3 - h / 3 * df(b), p3])
        err = np.linalg.norm(basis @ ctrl - f(a + u * h), axis=1).max()
        if err <= tol or depth >= max_depth:
            out.append([tuple(c) for c in ctrl])
        else:
            fit(a, a + h / 2, depth + 1)
            fit(a + h / 2, b, depth + 1)

    fit(k[d], k[-d - 1], 0)
    return out


def write_view(out_dir: Path, source: str, part_id: str, view, edges: list, juncs: list) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [{"i": i, "type": e.type, "kind": e.kind, **e.params} for i, e in enumerate(edges)]
    pts = np.vstack([sample_edge(r["type"], r, 50) for r in records]) if records else np.zeros((1, 2))
    lo, hi = pts.min(0) - MARGIN, pts.max(0) + MARGIN
    w, h = hi - lo
    paths = "\n".join(f'  <path d="{_svg_d(r["type"], r)}" fill="none" stroke="black" stroke-width="0.004"/>'
                      for r in records)
    (out_dir / f"view_{view.name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{_f(lo[0])} {_f(lo[1])} {_f(w)} {_f(h)}">\n'
        f"{paths}\n</svg>\n")
    doc = {"source": source, "id": part_id, "view": view.name,
           "camera": {"dir": list(view.dir), "up": list(view.up),
                      "azimuth_deg": view.azimuth_deg, "elevation_deg": view.elevation_deg},
           "edges": records, "junctions": juncs}
    (out_dir / f"view_{view.name}.json").write_text(json.dumps(doc))


def _dist_to_polyline(q, line):
    a, b = line[:-1], line[1:]
    d = b - a
    t = np.clip(np.einsum("pij,ij->pi", q[:, None, :] - a[None], d) / np.maximum((d * d).sum(1), 1e-30), 0, 1)
    proj = a[None] + t[..., None] * d[None]
    return np.linalg.norm(proj - q[:, None, :], axis=2).min(1)


def _n_for(rough):
    """Samples needed so that even the fastest-moving stretch of the rough sampling gets CHECK_SPACING."""
    max_step = float(np.linalg.norm(np.diff(rough, axis=0), axis=1).max(initial=0.0))
    return int(min(MAX_SAMPLES, max(8, math.ceil((len(rough) - 1) * max_step / CHECK_SPACING) + 1)))


def _dense_svg(path):
    out = []
    for seg in path:
        z = seg.point(np.linspace(0, 1, 65))
        z = seg.point(np.linspace(0, 1, _n_for(np.c_[z.real, z.imag])))
        out.append(np.c_[z.real, z.imag])
    return np.vstack(out)


def _dense_json(e):
    return sample_edge(e["type"], e, _n_for(sample_edge(e["type"], e, 2049)))


def check_consistency(svg_path: Path, json_path: Path, tol: float = 1e-4) -> bool:
    """Every JSON edge and the SVG path with the same index trace the same curve (both directions).

    Both curves are sampled every CHECK_SPACING or closer, so nearest-sample distances overstate
    the true distance by at most CHECK_SPACING / 2.
    """
    paths, _ = svg2paths(str(svg_path))
    edges = json.loads(Path(json_path).read_text())["edges"]
    if len(paths) != len(edges):
        return False
    for path, e in zip(paths, edges):
        a, b = _dense_json(e), _dense_svg(path)
        if cKDTree(b).query(a)[0].max() > tol or cKDTree(a).query(b)[0].max() > tol:
            return False
    return True
