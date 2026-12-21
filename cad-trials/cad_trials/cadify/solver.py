"""A small geometric constraint solver for the cadification vocabulary.

Given primitives (in the exporter's edge-JSON form) and constraints (encyclopedia/pieces/vocabulary.md),
find the primitives closest to the given ones that satisfy every constraint: least squares on
[w · constraint residuals, parameter changes], with w raised in stages (1e3, 1e5, 1e7). Handles lines, circles, arcs,
ellipses and elliptical arcs; B-splines are held fixed and constraints on them are skipped.

    solved, report = solve(edges, constraints)

Why our own: our drawings need ellipses, which SolveSpace lacks, and FreeCAD is a heavy dependency.
The vocabulary is small and every constraint is a smooth equation, so scipy suffices.
"""
import math

import numpy as np
from scipy.optimize import least_squares

WEIGHTS = (1e3, 1e5, 1e7)  # continuation: constraint weight vs parameter change, raised in stages
SOLVED_TOL = 1e-7  # max |residual| for a constraint to count as satisfied

LAYOUT = {  # parameter vector of each primitive (angles in radians)
    "line": ["x0", "y0", "x1", "y1"],
    "circle": ["cx", "cy", "r"],
    "arc": ["cx", "cy", "r", "t0", "t1"],
    "ellipse": ["cx", "cy", "a", "b", "rot"],
    "ellipse_arc": ["cx", "cy", "a", "b", "rot", "t0", "t1"],
}


def to_vec(e: dict) -> np.ndarray:
    t, p = e["type"], e
    if t == "line":
        return np.r_[p["p0"], p["p1"]].astype(float)
    if t == "circle":
        return np.r_[p["center"], p["radius"]].astype(float)
    if t == "arc":
        return np.r_[p["center"], p["radius"], math.radians(p["start_deg"]), math.radians(p["end_deg"])]
    if t == "ellipse":
        return np.r_[p["center"], p["radii"], math.radians(p["rotation_deg"])]
    if t == "ellipse_arc":
        return np.r_[p["center"], p["radii"], math.radians(p["rotation_deg"]),
                     math.radians(p["start_deg"]), math.radians(p["end_deg"])]
    raise ValueError(t)


def from_vec(e: dict, x: np.ndarray) -> dict:
    t = e["type"]
    out = dict(e)
    if t == "line":
        out.update(p0=x[:2].tolist(), p1=x[2:4].tolist())
    elif t == "circle":
        out.update(center=x[:2].tolist(), radius=float(x[2]))
    elif t == "arc":
        out.update(center=x[:2].tolist(), radius=float(x[2]), start_deg=math.degrees(x[3]),
                   end_deg=math.degrees(x[4]))
    elif t == "ellipse":
        out.update(center=x[:2].tolist(), radii=x[2:4].tolist(), rotation_deg=math.degrees(x[4]))
    elif t == "ellipse_arc":
        out.update(center=x[:2].tolist(), radii=x[2:4].tolist(), rotation_deg=math.degrees(x[4]),
                   start_deg=math.degrees(x[5]), end_deg=math.degrees(x[6]))
    return out


# ---- geometry of one primitive from its parameter vector ----------------------------------------
def _ell_point(x, t):
    """Point at parametric angle t (circles: a = b = r, rot = 0). Exporter convention: y down, angles
    grow clockwise on screen, i.e. counter-clockwise in the (x, y) numbers."""
    cx, cy, a, b, rot = x
    c, s = math.cos(rot), math.sin(rot)
    u, v = a * math.cos(t), b * math.sin(t)
    return np.array([cx + u * c - v * s, cy + u * s + v * c])


def _ell_tangent(x, t):
    cx, cy, a, b, rot = x
    c, s = math.cos(rot), math.sin(rot)
    du, dv = -a * math.sin(t), b * math.cos(t)
    return np.array([du * c - dv * s, du * s + dv * c])


def _as_ellipse(typ, x):
    if typ in ("circle", "arc"):
        return np.array([x[0], x[1], x[2], x[2], 0.0])
    return x[:5]


def point(typ, x, sub):
    if sub == "center":
        return x[:2]
    if typ == "line":
        return x[:2] if sub == "start" else x[2:4]
    t = {"arc": (3, 4), "ellipse_arc": (5, 6)}[typ][0 if sub == "start" else 1]
    return _ell_point(_as_ellipse(typ, x), x[t])


def tangent(typ, x, sub=None, at=None):
    """Unit tangent at an endpoint (sub) or at the curve point nearest `at`."""
    if typ == "line":
        d = x[2:4] - x[:2]
        return d / (np.linalg.norm(d) + 1e-30)
    e = _as_ellipse(typ, x)
    if sub in ("start", "end"):
        t = x[{"arc": (3, 4), "ellipse_arc": (5, 6)}[typ][0 if sub == "start" else 1]]
    else:
        t = _param_of(e, at)
    d = _ell_tangent(e, t)
    return d / (np.linalg.norm(d) + 1e-30)


def _param_of(e, p):
    cx, cy, a, b, rot = e
    c, s = math.cos(rot), math.sin(rot)
    dx, dy = p[0] - cx, p[1] - cy
    u, v = dx * c + dy * s, -dx * s + dy * c
    return math.atan2(v / b, u / a)


def on_curve(typ, x, p):
    """Signed distance-like residual of point p from the (infinite) line or the full circle/ellipse."""
    if typ == "line":
        d = x[2:4] - x[:2]
        n = np.linalg.norm(d) + 1e-30
        q = p - x[:2]
        return (q[0] * d[1] - q[1] * d[0]) / n
    cx, cy, a, b, rot = _as_ellipse(typ, x)
    c, s = math.cos(rot), math.sin(rot)
    dx, dy = p[0] - cx, p[1] - cy
    u, v = dx * c + dy * s, -dx * s + dy * c
    return math.sqrt((u / a) ** 2 + (v / b) ** 2) * min(a, b) - min(a, b)  # ≈ distance near the curve


def direction(x):
    d = x[2:4] - x[:2]
    return d / (np.linalg.norm(d) + 1e-30)


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


# ---- residuals of each constraint ---------------------------------------------------------------
def residuals(c, E, X):
    """Residual vector of one constraint. E: edge dicts, X: per-edge parameter vectors."""
    t = c["type"]
    (i, si), *rest = c["refs"]
    ti, xi = E[i]["type"], X[i]
    if t == "vertical":
        d = direction(xi)
        return [d[0]]
    if t == "horizontal":
        d = direction(xi)
        return [d[1]]
    (j, sj) = rest[0]
    tj, xj = E[j]["type"], X[j]
    if t == "coincident":
        return list(point(ti, xi, si) - point(tj, xj, sj))
    if t == "point_on":
        return [on_curve(tj, xj, point(ti, xi, si))]
    if t == "midpoint":
        return list(point(ti, xi, si) - (xj[:2] + xj[2:4]) / 2)
    if t == "parallel":
        return [_cross(direction(xi), direction(xj))]
    if t == "perpendicular":
        return [float(direction(xi) @ direction(xj))]
    if t == "collinear":
        return [_cross(direction(xi), direction(xj)), on_curve("line", xi, xj[:2])]
    if t == "equal_length":
        return [np.linalg.norm(xi[2:4] - xi[:2]) - np.linalg.norm(xj[2:4] - xj[:2])]
    if t == "concentric":
        return list(xi[:2] - xj[:2])
    if t in ("equal", "same_orientation"):
        ei, ej = _as_ellipse(ti, xi), _as_ellipse(tj, xj)
        circles = ti in ("circle", "arc") and tj in ("circle", "arc")
        rot = [] if circles else [math.sin(ei[4] - ej[4])]  # axis directions agree (mod 180°)
        if t == "equal":
            return [ei[2] - ej[2], ei[3] - ej[3]] + rot
        return [ei[3] / ei[2] - ej[3] / ej[2]] + rot
    if t == "tangent":
        if si in ("start", "end") and sj in ("start", "end"):
            pi, ti_ = point(ti, xi, si), tangent(ti, xi, si)
            tj_ = tangent(tj, xj, sj)
            return list(pi - point(tj, xj, sj)) + [_cross(ti_, tj_)]
        # one endpoint touching the other's interior
        (k, sk), (m, _) = ((i, si), (j, sj)) if si in ("start", "end") else ((j, sj), (i, si))
        p = point(E[k]["type"], X[k], sk)
        return [on_curve(E[m]["type"], X[m], p),
                _cross(tangent(E[k]["type"], X[k], sk), tangent(E[m]["type"], X[m], at=p))]
    raise ValueError(t)


def _supported(c, E):
    return all(E[i]["type"] in LAYOUT for i, _ in c["refs"])


def solve(edges: list, constraints: list, x_init=None):
    """edges: exporter edge dicts. Returns (solved edge dicts, report)."""
    idx = [i for i, e in enumerate(edges) if e["type"] in LAYOUT]
    sizes = {i: len(LAYOUT[edges[i]["type"]]) for i in idx}
    offs, n = {}, 0
    for i in idx:
        offs[i], n = n, n + sizes[i]
    x0 = np.concatenate([to_vec(edges[i]) for i in idx]) if idx else np.zeros(0)
    start = x0 if x_init is None else np.asarray(x_init, float)
    cons = [c for c in constraints if _supported(c, edges)]

    def unpack(x):
        X = {i: x[offs[i]:offs[i] + sizes[i]] for i in idx}
        return X

    def fun(x, w):
        X = unpack(x)
        r = [w * np.asarray(residuals(c, edges, X), float) for c in cons]
        return np.concatenate(r + [x - x0]) if r else x - x0

    # Each constraint touches only its primitives' parameters: a sparse Jacobian makes the
    # finite-difference cost independent of the drawing's size.
    from scipy.sparse import lil_matrix
    rows = [len(residuals(c, edges, unpack(start))) for c in cons]
    jac = lil_matrix((sum(rows) + n, n), dtype=int)
    r0 = 0
    for c, k in zip(cons, rows):
        for i in {i for i, _ in c["refs"]}:
            jac[r0:r0 + k, offs[i]:offs[i] + sizes[i]] = 1
        r0 += k
    for q in range(n):
        jac[r0 + q, q] = 1
    x, nfev = start, 0
    for w in WEIGHTS:  # a soft penalty leaves residuals ~ move / w²; raising w removes them
        sol = least_squares(fun, x, args=(w,), method="trf", jac_sparsity=jac, x_scale=1.0,
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300)
        x, nfev = sol.x, nfev + sol.nfev
    X = unpack(x)
    res = [np.max(np.abs(residuals(c, edges, X))) for c in cons]
    out = [from_vec(e, X[i]) if i in X else dict(e) for i, e in enumerate(edges)]
    report = {"constraints": len(constraints), "solved": len(cons),
              "skipped": len(constraints) - len(cons),
              "max_residual": float(max(res)) if res else 0.0,
              "unsatisfied": int(sum(r > SOLVED_TOL for r in res)),
              "moved": float(np.max(np.abs(x - x0))) if n else 0.0,
              "nfev": int(nfev)}
    return out, report


def check(edges: list, constraints: list) -> dict:
    """Max residual of every supported constraint on the given geometry (no solving)."""
    X = {i: to_vec(e) for i, e in enumerate(edges) if e["type"] in LAYOUT}
    res = {}
    for c in constraints:
        if _supported(c, edges):
            res.setdefault(c["type"], []).append(float(np.max(np.abs(residuals(c, edges, X)))))
    return {t: max(v) for t, v in res.items()}
