"""Constraint labels for an exported drawing, checked in 3D.

Implements encyclopedia/pieces/vocabulary.md: a relation is labelled when it holds in the exact 2D
drawing and has a reason (`basis`): it holds on the 3D part (`intent`), it comes from occlusion
(`visibility`), or it involves a silhouette (`silhouette`). Relations true in 2D for none of these
reasons are counted as accidental, not labelled. Relations between a silhouette line and a model edge
that can't be checked are counted as unverified.

Groups of the same relation are stored as a star: each member references the earliest member it is
related to, so n parallel lines give n-1 constraints, not n(n-1)/2.
"""
import math

import numpy as np

from .link3d import Link, is_frontal, view_type

TP = 1e-5  # 2D positions (normalized units)
TA = math.radians(0.01)  # 2D and 3D directions
TR = 1e-4  # relative lengths, radii, axis ratios
T3 = 2e-4  # 3D positions of lifted points (the lift is exact to ~1e-5 on lines, ~7.5e-5·r on curves)
TA3_SAMPLED = math.radians(1.0)  # 3D tangents of curves known only by samples
AXES = np.eye(3)
CURVES = ("circle", "arc", "ellipse", "ellipse_arc")


def label(edges: list, juncs: list, lk: Link) -> dict:
    lab = _Labeler(edges, juncs, lk)
    lab.run()
    return {"view_type": view_type(lk.view), "frontal": lab.frontal_list, "src3d": lk.src3d,
            "constraints": lab.out, "accidental": lab.accidental, "unverified": lab.unverified}


class _Labeler:
    def __init__(self, edges, juncs, lk):
        self.e, self.j, self.lk, self.v = edges, juncs, lk, lk.view
        self.d = np.asarray(self.v.dir, float)
        self.out, self.accidental, self.unverified = [], {}, {}
        self.lines = [i for i, e in enumerate(edges) if e.type == "line"]
        self.curves = [i for i, e in enumerate(edges) if e.type in CURVES]
        self.dir3 = {i: self._dir3(i) for i in self.lines}
        self.circ3 = {i: self._circ3(i) for i in self.curves}
        self.frontal = {i: self._frontal(i) for i in range(len(edges))}
        self.frontal_list = [i for i, f in self.frontal.items() if f]

    # ---- per-edge 3D facts -------------------------------------------------------------------
    def _sources(self, i):
        return [self.lk.model[k] for k in self.lk.src3d[i]]

    def _dir3(self, i):
        """3D direction of a drawn line: its model line, or for a circle seen edge-on, the circle's
        diameter perpendicular to the view direction."""
        src = self._sources(i)
        if not src:
            return None
        dirs = []
        for m in src:
            if m.type == "line":
                dirs.append(m.direction)
            elif m.type == "circle":
                dirs.append(_unit(np.cross(m.normal, self.d)))
            elif m.plane_normal is not None and abs(float(m.plane_normal @ self.d)) < 1e-4:
                dirs.append(_unit(np.cross(m.plane_normal, self.d)))  # planar curve seen edge-on
            else:
                return None
        return dirs[0] if all(_par(dirs[0], x) for x in dirs[1:]) else None

    def _circ3(self, i):
        src = self._sources(i)
        if not src or any(m.type != "circle" for m in src):
            return None
        m = src[0]
        same = all(np.linalg.norm(x.center - m.center) < T3 and _par(x.normal, m.normal) and
                   abs(x.radius - m.radius) < T3 for x in src[1:])
        return m if same else None

    def _frontal(self, i):
        if self.e[i].kind != "sharp":
            return False
        if self.e[i].type == "line" and self.dir3.get(i) is not None:
            return abs(float(self.dir3[i] @ self.d)) < 1e-4
        src = self._sources(i)
        return bool(src) and all(is_frontal(m, self.v) for m in src)

    # ---- bookkeeping ---------------------------------------------------------------------------
    def add(self, typ, refs, cls, basis):
        self.out.append({"type": typ, "refs": [list(r) for r in refs], "class": cls, "basis": basis})

    def miss(self, typ, why):
        bucket = self.accidental if why == "accidental" else self.unverified
        bucket[typ] = bucket.get(typ, 0) + 1

    def star(self, typ, members, related, basis, cls="core", ref=lambda i: (i, "whole")):
        """Link each member to the earliest earlier member it is related to with a basis."""
        for k, m in enumerate(members):
            why = None
            for a in members[:k]:
                if not related(a, m):
                    continue
                b = basis(a, m)
                if b in ("accidental", "unverified"):
                    why = why or b
                    continue
                self.add(typ, [ref(a), ref(m)], cls, b)
                why = "linked"
                break
            if why in ("accidental", "unverified"):
                self.miss(typ, why)

    # ---- the relations -------------------------------------------------------------------------
    def run(self):
        self.points()
        self.line_relations()
        self.curve_relations()
        self.tangents()

    def _ends(self, i):
        e = self.e[i]
        if e.type in ("circle", "ellipse"):
            return []
        return [("start", np.asarray(e.points[0], float)), ("end", np.asarray(e.points[-1], float))]

    def _is_cut(self, i, p):
        """The drawn endpoint is not a vertex of its model edge: HLR cut the edge (occlusion)."""
        m = self.lk.model_edge_at(i, p)
        p3 = self.lk.lift(i, p)
        if m is None or p3 is None:
            return False
        return all(np.linalg.norm(p3 - q) > T3 for q in m.ends)

    def _point_basis(self, a, b):
        (i, si, pi), (j, sj, pj) = a, b
        if self.e[i].kind != "sharp" or self.e[j].kind != "sharp":
            return "silhouette"
        p3a, p3b = self.lk.lift(i, pi), self.lk.lift(j, pj)
        if p3a is not None and p3b is not None and np.linalg.norm(p3a - p3b) < T3:
            return "intent"
        if self._is_cut(i, pi) or self._is_cut(j, pj):
            return "visibility"
        return "accidental"

    def points(self):
        ends = [(i, s, p) for i in range(len(self.e)) for s, p in self._ends(i)]
        for jn in self.j:
            p = np.asarray(jn["point"], float)
            if jn["type"] == "corner":
                grp = [x for x in ends if x[0] in jn["edges"] and np.linalg.norm(x[2] - p) < 1e-6]
                for k, m in enumerate(grp):
                    for a in grp[:k]:
                        b = self._point_basis(a, m)
                        if b != "accidental":
                            self.add("coincident", [(a[0], a[1]), (m[0], m[1])], "core", b)
                            break
                    else:
                        if k:
                            self.miss("coincident", "accidental")
            else:  # T: one edge's endpoint on the other's interior
                own = [x for x in ends if x[0] in jn["edges"] and np.linalg.norm(x[2] - p) < 1e-6]
                if not own:
                    continue
                i, s, pi = own[0]
                j = next(k for k in jn["edges"] if k != i)
                b = self._on_basis(i, pi, j)
                if b == "accidental":
                    self.miss("point_on", b)
                    continue
                if self.e[j].type == "line" and self._is_midpoint(pi, j):
                    if b == "intent" and self._mid3(i, pi, j):
                        self.add("midpoint", [(i, s), (j, "whole")], "core", "intent")
                        continue
                self.add("point_on", [(i, s), (j, "whole")], "core", b)

    def _on_basis(self, i, pi, j):
        if self.e[i].kind != "sharp" or self.e[j].kind != "sharp":
            return "silhouette"
        p3, m = self.lk.lift(i, pi), self.lk.model_edge_at(j, pi)
        if p3 is not None and m is not None and _dist_poly(p3, m.points) < T3:
            return "intent"
        return "visibility" if self._is_cut(i, pi) else "accidental"

    def _is_midpoint(self, p, j):
        a, b = (np.asarray(self.e[j].params[k], float) for k in ("p0", "p1"))
        return np.linalg.norm(p - (a + b) / 2) < TP

    def _mid3(self, i, p, j):
        e = self.e[j]
        a3, b3 = self.lk.lift(j, e.params["p0"]), self.lk.lift(j, e.params["p1"])
        p3 = self.lk.lift(i, p)
        return all(x is not None for x in (a3, b3, p3)) and np.linalg.norm(p3 - (a3 + b3) / 2) < T3

    # lines
    def _ang(self, i):
        p0, p1 = (np.asarray(self.e[i].params[k], float) for k in ("p0", "p1"))
        d = p1 - p0
        return math.atan2(d[1], d[0]) % math.pi, np.linalg.norm(d), p0, d / (np.linalg.norm(d) + 1e-30)

    def _len3(self, i):
        e = self.e[i]
        a3, b3 = self.lk.lift(i, e.params["p0"]), self.lk.lift(i, e.params["p1"])
        return None if a3 is None or b3 is None else float(np.linalg.norm(b3 - a3))

    def line_relations(self):
        L = self.lines
        A = {i: self._ang(i) for i in L}
        vert, horiz = set(), set()
        for i in L:
            ang = A[i][0]
            is_v = abs(ang - math.pi / 2) < TA
            is_h = min(ang, math.pi - ang) < TA
            if not (is_v or is_h):
                continue
            name = "vertical" if is_v else "horizontal"
            if self.e[i].kind != "sharp":
                if is_v:
                    self.add("vertical", [(i, "whole")], "core", "silhouette")
                    vert.add(i)
                else:
                    self.miss(name, "unverified")
                continue
            d3 = self.dir3[i]
            axis = None if d3 is None else next((k for k in range(3) if _par(d3, AXES[k])), None)
            if axis is None:
                self.miss(name, "accidental")
            elif is_v and axis == 2:
                self.add("vertical", [(i, "whole")], "core", "intent")
                vert.add(i)
            elif self.frontal[i]:
                self.add(name, [(i, "whole")], "view_dependent", "intent")
                (vert if is_v else horiz).add(i)
            else:
                self.miss(name, "accidental")

        par2d = lambda a, b: _angdiff(A[a][0], A[b][0]) < TA  # noqa: E731

        def par_basis(a, b):
            ka, kb = self.e[a].kind, self.e[b].kind
            if ka != "sharp" and kb != "sharp":
                return "silhouette"
            if ka != "sharp" or kb != "sharp":
                return "unverified"
            da, db = self.dir3[a], self.dir3[b]
            return "intent" if da is not None and db is not None and _par(da, db) else "accidental"

        self.star("parallel", [i for i in L if i not in vert and i not in horiz], par2d, par_basis)

        def col2d(a, b):
            if not par2d(a, b):
                return False
            p0, u = A[a][2], A[a][3]
            q = np.asarray(self.e[b].params["p0"], float) - p0
            return abs(q[0] * u[1] - q[1] * u[0]) < TP

        def col_basis(a, b):
            b0 = par_basis(a, b)
            if b0 != "intent":
                return b0
            pa, pb = self.lk.lift(a, self.e[a].params["p0"]), self.lk.lift(b, self.e[b].params["p0"])
            if pa is None or pb is None:
                return "accidental"
            return "intent" if np.linalg.norm(np.cross(pb - pa, self.dir3[a])) < T3 else "accidental"

        self.star("collinear", L, col2d, col_basis)

        def eq2d(a, b):
            return par2d(a, b) and abs(A[a][1] - A[b][1]) < TR * max(A[a][1], A[b][1])

        def eq_basis(a, b):
            b0 = par_basis(a, b)
            if b0 != "intent":
                return b0
            la, lb = self._len3(a), self._len3(b)
            return "intent" if la and lb and abs(la - lb) < max(T3, TR * max(la, lb)) else "accidental"

        self.star("equal_length", L, eq2d, eq_basis)

        # view-dependent: perpendicular and equal length between frontal lines
        F = [i for i in L if self.frontal[i]]

        def perp2d(a, b):
            return abs(_angdiff(A[a][0], A[b][0]) - math.pi / 2) < TA and not \
                ((a in vert and b in horiz) or (a in horiz and b in vert))

        def perp_basis(a, b):
            return "intent" if abs(float(self.dir3[a] @ self.dir3[b])) < math.sin(TA) else "accidental"

        reps = []  # one representative per direction among frontal lines
        for i in F:
            if not any(par2d(r, i) for r in reps):
                reps.append(i)
        self.star("perpendicular", reps, perp2d, perp_basis, cls="view_dependent")

        def eqf2d(a, b):
            return not par2d(a, b) and abs(A[a][1] - A[b][1]) < TR * max(A[a][1], A[b][1])

        def eqf_basis(a, b):
            la, lb = self._len3(a), self._len3(b)
            return "intent" if la and lb and abs(la - lb) < max(T3, TR * max(la, lb)) else "accidental"

        self.star("equal_length", F, eqf2d, eqf_basis, cls="view_dependent")

    # curves
    def _cparams(self, i):
        p = self.e[i].params
        c = np.asarray(p["center"], float)
        if "radius" in p:
            return c, (p["radius"], p["radius"]), 0.0
        return c, tuple(p["radii"]), math.radians(p["rotation_deg"]) % math.pi

    def curve_relations(self):
        C = self.curves
        P = {i: self._cparams(i) for i in C}

        def basis_with(test):
            def f(a, b):
                if self.e[a].kind != "sharp" or self.e[b].kind != "sharp":
                    return "unverified"
                ma, mb = self.circ3[a], self.circ3[b]
                return "intent" if ma is not None and mb is not None and test(ma, mb) else "accidental"
            return f

        def coaxial(ma, mb):
            return _par(ma.normal, mb.normal) and np.linalg.norm(np.cross(mb.center - ma.center, ma.normal)) < T3

        def equal_r(ma, mb):
            return _par(ma.normal, mb.normal) and abs(ma.radius - mb.radius) < max(T3, TR * ma.radius)

        conc2d = lambda a, b: np.linalg.norm(P[a][0] - P[b][0]) < TP  # noqa: E731
        self.star("concentric", C, conc2d, basis_with(coaxial), ref=lambda i: (i, "center"))

        def same_rot(a, b):
            ra, rb = P[a][2], P[b][2]
            circ = P[a][1][0] == P[a][1][1] and P[b][1][0] == P[b][1][1]
            return circ or _angdiff(ra, rb) < TA

        def eq2d(a, b):
            (a1, a2), (b1, b2) = P[a][1], P[b][1]
            return same_rot(a, b) and abs(a1 - b1) < TR * max(a1, b1) and abs(a2 - b2) < TR * max(a2, b2)

        self.star("equal", C, eq2d, basis_with(equal_r))

        E = [i for i in C if self.e[i].type in ("ellipse", "ellipse_arc")]

        def so2d(a, b):
            (a1, a2), (b1, b2) = P[a][1], P[b][1]
            return same_rot(a, b) and abs(a2 / a1 - b2 / b1) < TR and not eq2d(a, b)

        self.star("same_orientation", E, so2d, basis_with(lambda ma, mb: _par(ma.normal, mb.normal)))

    # tangency at shared endpoints
    def _tan2d(self, i, p):
        e = self.e[i]
        if e.type == "line":
            return _unit(np.subtract(e.params["p1"], e.params["p0"]))
        if e.type in ("arc", "circle", "ellipse", "ellipse_arc"):
            c, (a, b), rot = self._cparams(i)
            r = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
            loc = r.T @ (p - c)
            t = math.atan2(loc[1] / b, loc[0] / a)
            return _unit(r @ np.array([-a * math.sin(t), b * math.cos(t)]))
        # bspline: exact derivative at the matching end (sampled differences are ~1° off)
        from scipy.interpolate import BSpline
        k, d = np.asarray(e.params["knots"], float), e.params["degree"]
        der = BSpline(k, np.asarray(e.params["poles"], float), d).derivative()
        pts = np.asarray(e.points, float)
        t = k[d] if np.linalg.norm(pts[0] - p) < np.linalg.norm(pts[-1] - p) else k[-d - 1]
        return _unit(der(t))

    def _tan3(self, i, p):
        m, p3 = self.lk.model_edge_at(i, p), self.lk.lift(i, p)
        if m is None or p3 is None:
            return None, False
        if m.type == "line":
            return m.direction, True
        if m.type == "circle":
            return _unit(np.cross(m.normal, p3 - m.center)), True
        k = int(np.argmin(np.linalg.norm(m.points - p3, axis=1)))
        if m.tangents is not None:  # exact tangent at the nearest sample (≤ half a sample step off)
            return m.tangents[k], False
        k = min(max(k, 1), len(m.points) - 2)
        return _unit(m.points[k + 1] - m.points[k - 1]), False

    def tangents(self):
        """At corners (shared endpoints) and at T-junctions (an endpoint touching a curve's interior,
        e.g. a silhouette line meeting a full rim ellipse)."""
        for jn in self.j:
            if len(jn["edges"]) < 2:
                continue
            p = np.asarray(jn["point"], float)
            ids = jn["edges"]
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    i, j = ids[x], ids[y]
                    if self.e[i].type == "line" and self.e[j].type == "line":
                        continue
                    if _angle(self._tan2d(i, p), self._tan2d(j, p)) > TA:
                        continue
                    refs = [(i, self._end_name(i, p)), (j, self._end_name(j, p))]
                    if jn["type"] == "T":  # the edge whose interior is touched is referenced whole
                        refs = [(k, "whole" if not self._has_end_at(k, p) else n) for k, n in refs]
                    if self.e[i].kind != "sharp" or self.e[j].kind != "sharp":
                        self.add("tangent", refs, "core", "silhouette")
                        continue
                    (ti, ei), (tj, ej) = self._tan3(i, p), self._tan3(j, p)
                    p3i, p3j = self.lk.lift(i, p), self.lk.lift(j, p)
                    tol = TA if ei and ej else TA3_SAMPLED
                    ok = (ti is not None and tj is not None and p3i is not None and p3j is not None and
                          np.linalg.norm(p3i - p3j) < T3 and _angle(ti, tj) < tol)
                    if ok:
                        self.add("tangent", refs, "core", "intent")
                    elif self._is_cut(i, p) or self._is_cut(j, p):  # one edge ends behind the other
                        self.add("tangent", refs, "core", "visibility")
                    else:
                        self.miss("tangent", "accidental")

    def _has_end_at(self, i, p):
        return any(np.linalg.norm(q - p) < 1e-6 for _, q in self._ends(i))

    def _end_name(self, i, p):
        e = self.e[i]
        if e.type in ("circle", "ellipse"):
            return "whole"
        return "start" if np.linalg.norm(np.asarray(e.points[0]) - p) <= np.linalg.norm(
            np.asarray(e.points[-1]) - p) else "end"


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-30)


def _par(a, b, tol=TA):
    return np.linalg.norm(np.cross(_unit(a), _unit(b))) < math.sin(tol)


def _angle(a, b):
    """Angle between two directions as lines (0..90°), in radians."""
    c = abs(float(np.clip(_unit(a) @ _unit(b), -1, 1)))
    return math.acos(min(1.0, c))


def _angdiff(a, b):
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _dist_poly(p, pts):
    if len(pts) == 1:
        return float(np.linalg.norm(pts[0] - p))
    a, b = pts[:-1], pts[1:]
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * d - p, axis=1)))

