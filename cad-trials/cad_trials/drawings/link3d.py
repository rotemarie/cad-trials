"""Link each drawn 2D edge back to the 3D model edge(s) it came from.

Open Cascade's hidden-line removal returns new 2D edges with no reference to the model, so the link is
rebuilt geometrically: every model edge is sampled, projected with the same camera as `project`, and
matched to the drawn edges. Where several model edges project onto the same drawn curve (a front edge
and the back edge hidden behind it), the one nearest the viewer is the visible one. Outline edges
(silhouettes) have no model edge and get none.

The link is what lets constraint labels be checked in 3D (see encyclopedia/pieces/vocabulary.md).
"""
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape

N_SAMPLES = 257  # per curved model edge; chord error ~ 7.5e-5 × radius
MATCH_TOL = 1.5e-4  # a drawn point lies on a projected model edge (normalized units); the projection
# is exact, and 257 samples keep the chord error of a unit circle at 7.5e-5
MIN_VOTES = 2  # interior samples a model edge must cover to count as a source
MIN_SHARE = 0.25  # ...and at least this share of the best source's samples (drops stray near-misses)
FRONTAL_TOL = 1e-4  # |cos| between a line and the view direction, or 1 - |cos| for a circle's normal


@dataclass
class Edge3D:
    index: int
    type: str  # line | circle | other
    points: np.ndarray  # (N, 3) samples from start to end
    closed: bool
    direction: np.ndarray | None = None  # unit, lines only
    center: np.ndarray | None = None  # circles (and arcs of circles)
    normal: np.ndarray | None = None
    radius: float | None = None
    plane_normal: np.ndarray | None = None  # planar curves of other types (for edge-on views)
    tangents: np.ndarray | None = None  # (N, 3) unit tangents at the samples (exact, from the curve)

    @property
    def ends(self):
        return [] if self.closed else [self.points[0], self.points[-1]]

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


def model_edges(shape) -> list:
    """Every non-degenerate edge of the shape, sampled, with line/circle parameters where they apply."""
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, m)
    out = []
    for i in range(1, m.Extent() + 1):
        edge = TopoDS.Edge_s(m.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        c = BRepAdaptor_Curve(edge)
        t0, t1 = c.FirstParameter(), c.LastParameter()
        typ = c.GetType()
        n = 2 if typ == GeomAbs_Line else N_SAMPLES
        ts = np.linspace(t0, t1, n)
        pts = np.array([_p(c.Value(t)) for t in ts])
        closed = np.linalg.norm(pts[0] - pts[-1]) < 1e-9 and typ != GeomAbs_Line
        e = Edge3D(len(out), "other", pts, closed)
        if typ != GeomAbs_Line:
            tan = np.array([_p(c.DN(t, 1)) for t in ts])
            e.tangents = tan / np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-30)
        if typ == GeomAbs_Line:
            e.type = "line"
            e.direction = _unit(pts[-1] - pts[0])
        elif typ == GeomAbs_Circle:
            circ = c.Circle()
            e.type = "circle"
            e.center = _p(circ.Location())
            e.normal = _unit(_p(circ.Axis().Direction()))
            e.radius = circ.Radius()
        else:
            _recognize(e)  # STEP files often store straight lines and circles as B-splines
        out.append(e)
    return out


def _recognize(e: Edge3D, tol=1e-6):
    """Give a curve of another type the line or circle parameters it really has, or at least its plane."""
    pts = e.points
    chord = pts[-1] - pts[0]
    span = np.ptp(pts, axis=0).max()
    if span < 1e-12:
        return
    if np.linalg.norm(chord) > 1e-9:
        u = chord / np.linalg.norm(chord)
        off = np.linalg.norm(np.cross(pts - pts[0], u), axis=1)
        if off.max() < tol * max(1.0, span):
            e.type, e.direction = "line", u
            return
    c = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - c)
    if sv[2] > tol * max(1.0, span) * np.sqrt(len(pts)):
        return  # not planar
    n = vt[2]
    e.plane_normal = n
    # circle fit in the plane: |p - c|² = r² is linear in (c, r² - |c|²)
    b1, b2 = vt[0], vt[1]
    xy = np.c_[(pts - c) @ b1, (pts - c) @ b2]
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
    cc = sol[:2]
    r = np.sqrt(sol[2] + cc @ cc)
    if np.abs(np.linalg.norm(xy - cc, axis=1) - r).max() < 1e-5 * max(1.0, r):
        e.type, e.center, e.normal, e.radius = "circle", c + cc[0] * b1 + cc[1] * b2, n, float(r)


def project_points(pts, view) -> np.ndarray:
    """3D points → 2D drawing coordinates, exactly as `project` places them (y pointing down)."""
    d, up = np.asarray(view.dir, float), np.asarray(view.up, float)
    x = np.cross(up, -d)
    pts = np.atleast_2d(pts)
    return np.c_[pts @ x, -(pts @ up)]


def depth(pts, view) -> np.ndarray:
    """Distance toward the viewer: larger is nearer."""
    return -np.atleast_2d(pts) @ np.asarray(view.dir, float)


@dataclass
class Link:
    src3d: list  # per 2D edge: sorted model-edge indices (empty for outlines / unmatched)
    model: list  # the Edge3D list
    view: object

    def lift(self, edge_index: int, p2d) -> np.ndarray | None:
        """The visible 3D point that the 2D point p2d of a drawn edge comes from, or None."""
        best = None
        for k in self.src3d[edge_index]:
            q, dist, dep = _closest_on_projection(self.model[k], p2d, self.view)
            if dist < MATCH_TOL and (best is None or dep > best[1]):
                best = (q, dep)
        return None if best is None else best[0]

    def model_edge_at(self, edge_index: int, p2d):
        """The visible model edge of a drawn edge at the 2D point p2d (or None)."""
        best = None
        for k in self.src3d[edge_index]:
            _, dist, dep = _closest_on_projection(self.model[k], p2d, self.view)
            if dist < MATCH_TOL and (best is None or dep > best[1]):
                best = (self.model[k], dep)
        return None if best is None else best[0]


def link(edges2d: list, shape, view) -> Link:
    """For each drawn edge, the model edges whose projections cover it (nearest the viewer wins)."""
    model = model_edges(shape)
    proj = [project_points(e.points, view) for e in model]
    deps = [depth(e.points, view) for e in model]
    boxes = [(p.min(0) - MATCH_TOL, p.max(0) + MATCH_TOL) for p in proj]
    src = []
    for e in edges2d:
        if e.kind != "sharp":
            src.append([])
            continue
        pts = _dense(np.asarray(e.points, float))
        lo, hi = pts.min(0), pts.max(0)
        cand = [k for k, (a, b) in enumerate(boxes) if (hi >= a).all() and (lo <= b).all()]
        # Interior samples only: at an endpoint, the neighbouring model edges meeting at the same
        # vertex pass through it too, at the same depth.
        q = pts[1:-1]
        best_dep = np.full(len(q), -np.inf)
        best_k = np.full(len(q), -1)
        for k in cand:  # per sample, the nearest-to-viewer model edge passing through it
            dep = _depth_where_near(q, proj[k], deps[k])
            better = dep > best_dep + 1e-9
            best_dep[better], best_k[better] = dep[better], k
        ks, counts = np.unique(best_k[best_k >= 0], return_counts=True)
        votes = dict(zip(ks.tolist(), counts.tolist()))
        top = max(votes.values(), default=0)
        src.append(sorted(k for k, n in votes.items() if n >= max(MIN_VOTES, MIN_SHARE * top)))
    return Link(src, model, view)


def is_frontal(e3: Edge3D, view) -> bool:
    """Lies in a plane parallel to the drawing: a line perpendicular to the view direction, or a circle
    whose normal is along it. Other curves are never frontal here."""
    d = np.asarray(view.dir, float)
    if e3.type == "line":
        return abs(float(e3.direction @ d)) < FRONTAL_TOL
    if e3.type == "circle":
        return 1 - abs(float(e3.normal @ d)) < FRONTAL_TOL
    return False


def view_type(view) -> str:
    d = np.abs(np.asarray(view.dir, float))
    return "orthographic" if 1 - d.max() < 1e-9 else "oblique"


def _dense(pts, n=24):
    """Resample a polyline to about n points, keeping the ends (lines come as just 2 points)."""
    if len(pts) >= n:
        return pts
    t = np.linspace(0, 1, n)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    seg /= seg[-1] if seg[-1] > 0 else 1
    return np.c_[np.interp(t, seg, pts[:, 0]), np.interp(t, seg, pts[:, 1])]


def _seg_closest(q, a, b):
    """Closest points on segments a[i]→b[i] to q: (points, parameter t, distances)."""
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", q - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
    c = a + t[:, None] * d
    return c, t, np.linalg.norm(c - q, axis=1)


def _depth_where_near(q, proj, dep):
    """For each query point, the largest depth of the projected polyline within MATCH_TOL of it
    (-inf where it doesn't pass). Vectorized over points and segments."""
    if len(proj) == 1:
        near = np.linalg.norm(q - proj[0], axis=1) < MATCH_TOL
        return np.where(near, dep[0], -np.inf)
    a, b = proj[:-1], proj[1:]
    d = b - a  # (s, 2)
    rel = q[:, None, :] - a[None]  # (m, s, 2)
    t = np.clip(np.einsum("msk,sk->ms", rel, d) / np.maximum(np.einsum("sk,sk->s", d, d), 1e-30), 0, 1)
    dist = np.linalg.norm(rel - t[..., None] * d[None], axis=2)  # (m, s)
    seg_dep = dep[:-1][None] + t * (dep[1:] - dep[:-1])[None]
    return np.where(dist < MATCH_TOL, seg_dep, -np.inf).max(axis=1)


def _dist_depth(q, proj, dep):
    if len(proj) == 1:
        return float(np.linalg.norm(proj[0] - q)), float(dep[0])
    c, t, dist = _seg_closest(q, proj[:-1], proj[1:])
    near = dist < MATCH_TOL
    if not near.any():
        return float(dist.min()), -np.inf
    i = np.flatnonzero(near)
    seg_dep = dep[:-1][i] + t[i] * (dep[1:][i] - dep[:-1][i])
    return float(dist[i].min()), float(seg_dep.max())


def _closest_on_projection(e3: Edge3D, p2d, view):
    """(3D point, 2D distance, depth) of the point of model edge e3 whose projection is nearest p2d,
    preferring the nearest-to-viewer among points that project onto p2d."""
    proj = project_points(e3.points, view)
    q = np.asarray(p2d, float)
    if len(proj) == 1:
        return e3.points[0], float(np.linalg.norm(proj[0] - q)), float(depth(e3.points[0], view)[0])
    c, t, dist = _seg_closest(q, proj[:-1], proj[1:])
    pts3 = e3.points[:-1] + t[:, None] * (e3.points[1:] - e3.points[:-1])
    deps = depth(pts3, view)
    near = dist < MATCH_TOL
    i = int(np.flatnonzero(near)[np.argmax(deps[near])]) if near.any() else int(np.argmin(dist))
    return pts3[i], float(dist[i]), float(deps[i])


def _p(v):
    return np.array([v.X(), v.Y(), v.Z()], float)


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-30)
