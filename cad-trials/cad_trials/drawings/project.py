"""Hidden-line projection of a solid into typed 2D edges.

Open Cascade's HLR splits the projected edges into categories; we keep the visible sharp edges
(VCompound) and the visible outlines of curved surfaces (OutLineVCompound) and drop hidden edges,
smooth edges between tangent faces (Rg1Line) and seams (RgNLine). Output coordinates are in the
view plane with y pointing down, as in SVG.
"""
import math
from dataclasses import dataclass

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepLib import BRepLib
from OCP.GeomAbs import (GeomAbs_BezierCurve, GeomAbs_BSplineCurve, GeomAbs_Circle,
                         GeomAbs_Ellipse, GeomAbs_Line)
from OCP.GeomAPI import GeomAPI_PointsToBSpline
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

N_SAMPLES = 65  # polyline samples per curved edge
TWO_PI = 2 * math.pi
SMOOTH_DEG = 1.0  # faces meeting within this angle count as tangent
STRAIGHT_TOL = 1e-6  # a curve this close to its chord is drawn as a line


@dataclass
class Edge2D:
    type: str  # line | circle | arc | ellipse | ellipse_arc | bspline
    kind: str  # sharp | outline
    params: dict  # the type's fields of the edge JSON schema
    points: np.ndarray  # (N, 2) dense samples, y down

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


def normalize(shape):
    """Center the bounding box at the origin and scale its longest side to 1."""
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    x0, y0, z0, x1, y1, z1 = b.Get()
    move = gp_Trsf()
    move.SetTranslation(gp_Vec(-(x0 + x1) / 2, -(y0 + y1) / 2, -(z0 + z1) / 2))
    scale = gp_Trsf()
    scale.SetScale(gp_Pnt(0, 0, 0), 1.0 / max(x1 - x0, y1 - y0, z1 - z0))
    return BRepBuilderAPI_Transform(shape, scale.Multiplied(move), True).Shape()


def project(shape, view) -> list:
    d = np.array(view.dir, float)
    up = np.array(view.up, float)
    n = -d  # HLR's projector Z axis points toward the viewer
    x = np.cross(up, n)
    # Mark seams and tangent face boundaries as smooth (STEP files and cadquery shapes often
    # lack this), so HLR files them under Rg1/RgN instead of drawing them as sharp edges.
    BRepLib.EncodeRegularity_s(shape, math.radians(SMOOTH_DEG))
    algo = HLRBRep_Algo()
    algo.Add(shape)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*x))))
    algo.Update()
    algo.Hide()
    hlr = HLRBRep_HLRToShape(algo)
    edges = []
    for kind, comp in (("sharp", hlr.VCompound()), ("outline", hlr.OutLineVCompound())):
        if comp is None or comp.IsNull():
            continue
        ex = TopExp_Explorer(comp, TopAbs_EDGE)
        while ex.More():
            e = _edge2d(TopoDS.Edge_s(ex.Current()), kind)
            if e is not None:
                edges.append(e)
            ex.Next()
    return edges


def _xy(p):
    return (p.X(), -p.Y())


def _sample(c, t0, t1, n):
    return np.array([_xy(c.Value(t)) for t in np.linspace(t0, t1, n)])


def _angles(rel, scale=(1.0, 1.0)):
    """Unwrapped angles (deg) of points relative to a center, optionally on an ellipse's axes."""
    return np.degrees(np.unwrap(np.arctan2(rel[:, 1] / scale[1], rel[:, 0] / scale[0])))


def _arc_params(ang, pts):
    """Make the sweep run toward increasing angle; return (start_deg, end_deg, points)."""
    if ang[-1] < ang[0]:
        ang, pts = ang[::-1], pts[::-1]
    start = ang[0] % 360.0
    return start, start + (ang[-1] - ang[0]), pts


def _edge2d(edge, kind):
    c = BRepAdaptor_Curve(edge)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    typ = c.GetType()
    full = abs((t1 - t0) - TWO_PI) < 1e-6
    if typ == GeomAbs_Line:
        pts = _sample(c, t0, t1, 2)
        return Edge2D("line", kind, {"p0": pts[0].tolist(), "p1": pts[1].tolist()}, pts)
    pts = _sample(c, t0, t1, N_SAMPLES)
    if _is_straight(pts):  # e.g. a circle seen edge-on
        pts = pts[[0, -1]]
        return Edge2D("line", kind, {"p0": pts[0].tolist(), "p1": pts[1].tolist()}, pts)
    if typ == GeomAbs_Circle:
        circ = c.Circle()
        center = np.array(_xy(circ.Location()))
        r = circ.Radius()
        if full:
            return Edge2D("circle", kind, {"center": center.tolist(), "radius": r}, pts)
        s, e, pts = _arc_params(_angles(pts - center), pts)
        return Edge2D("arc", kind, {"center": center.tolist(), "radius": r,
                                    "start_deg": s, "end_deg": e}, pts)
    if typ == GeomAbs_Ellipse:
        el = c.Ellipse()
        center = np.array(_xy(el.Location()))
        a, b = el.MajorRadius(), el.MinorRadius()
        xd = el.XAxis().Direction()
        rot = math.degrees(math.atan2(-xd.Y(), xd.X()))
        base = {"center": center.tolist(), "radii": [a, b], "rotation_deg": rot}
        if full:
            return Edge2D("ellipse", kind, base, pts)
        cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        rel = pts - center
        local = np.c_[rel[:, 0] * cr + rel[:, 1] * sr, -rel[:, 0] * sr + rel[:, 1] * cr]
        s, e, pts = _arc_params(_angles(local, (a, b)), pts)
        return Edge2D("ellipse_arc", kind, {**base, "start_deg": s, "end_deg": e}, pts)
    if typ == GeomAbs_BSplineCurve:
        bs = c.BSpline()
        if not bs.IsRational():
            if bs.IsPeriodic():  # periodic knot vectors don't fit the clamped JSON/scipy convention
                bs = bs.Copy()
                bs.SetNotPeriodic()
            if t0 > bs.FirstParameter() + 1e-9 or t1 < bs.LastParameter() - 1e-9:
                bs = bs.Copy()
                bs.Segment(t0, t1)
            return Edge2D("bspline", kind, _bspline_params(bs), pts)
    elif typ == GeomAbs_BezierCurve:
        bz = c.Bezier()
        if not bz.IsRational() and abs(t0) < 1e-9 and abs(t1 - 1) < 1e-9:
            d = bz.Degree()
            poles = [list(_xy(bz.Pole(i))) for i in range(1, bz.NbPoles() + 1)]
            return Edge2D("bspline", kind, {"degree": d, "poles": poles,
                                            "knots": [0.0] * (d + 1) + [1.0] * (d + 1)}, pts)
    return _fitted(pts, kind)


def _is_straight(pts):
    chord = pts[-1] - pts[0]
    n = np.linalg.norm(chord)
    if n < STRAIGHT_TOL:
        return False
    rel = pts - pts[0]
    off = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]) / n
    along = rel @ chord / n
    return off.max() < STRAIGHT_TOL and along.min() > -STRAIGHT_TOL and along.max() < n + STRAIGHT_TOL


def _bspline_params(bs):
    poles = [list(_xy(bs.Pole(i))) for i in range(1, bs.NbPoles() + 1)]
    seq = bs.KnotSequence()
    knots = [seq.Value(i) for i in range(seq.Lower(), seq.Upper() + 1)]
    return {"degree": bs.Degree(), "poles": poles, "knots": knots}


def _fitted(pts, kind):
    """Any other curve type: least-squares B-spline through the samples, flagged as approximate."""
    arr = TColgp_Array1OfPnt(1, len(pts))
    for i, (x, y) in enumerate(pts, 1):
        arr.SetValue(i, gp_Pnt(x, -y, 0))
    bs = GeomAPI_PointsToBSpline(arr, 3, 3).Curve()
    return Edge2D("bspline", kind, {**_bspline_params(bs), "approx": True}, pts)
