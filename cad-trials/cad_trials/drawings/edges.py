"""Edge cleanup after projection, and the junctions (which edges meet) of a drawing.

HLR splits edges wherever visibility changes or a 3D vertex projects, so one drawn line can come out
as several pieces. Cleanup drops tiny pieces and merges contiguous pieces of the same line, circle
or ellipse. Junctions are rebuilt in 2D, since HLR output does not keep the model's vertices.
"""
import numpy as np

from .project import Edge2D

TOL = 1e-6  # geometric equality, normalized units
ANG_TOL = 1e-4  # degrees
CURVE_T_TOL = 1e-4  # endpoint-on-curve distance for curves known only by samples


def cleanup(edges: list, min_len_frac: float = 0.002) -> list:
    pts = [e.points for e in edges if len(e.points)]
    if not pts:
        return []
    extent = np.ptp(np.vstack(pts), axis=0).max()
    out = [e for e in edges if e.length > max(min_len_frac * extent, TOL)]
    # Only edges sharing an endpoint can merge; find those candidates with one vectorized distance
    # test per edge instead of trying every pair (dense views have hundreds of pieces).
    i = 0
    while i < len(out):
        j = _next_candidate(out, i, i + 1)
        while j is not None:
            m = _merge(out[i], out[j])
            if m is not None:
                out[i] = m
                del out[j]
                j = _next_candidate(out, i, i + 1)  # the merged edge has new endpoints
            else:
                j = _next_candidate(out, i, j + 1)
        i += 1
    return out


def _ends_array(edges):
    """(n, 2, 2) endpoints; closed curves get NaN so they never match."""
    a = np.full((len(edges), 2, 2), np.nan)
    for k, e in enumerate(edges):
        if e.type not in ("circle", "ellipse"):
            a[k] = (e.points[0], e.points[-1])
    return a


def _next_candidate(edges, i, start):
    """Smallest j ≥ start (j ≠ i) whose endpoints touch edge i's endpoints, or None."""
    if start >= len(edges) or edges[i].type in ("circle", "ellipse"):
        return None
    ends = _ends_array(edges[start:])
    mine = np.array([edges[i].points[0], edges[i].points[-1]])
    d = np.linalg.norm(ends[:, :, None, :] - mine[None, None, :, :], axis=-1)  # (m, 2, 2)
    hit = np.nanmin(np.where(np.isnan(d), np.inf, d), axis=(1, 2)) < TOL
    idx = np.flatnonzero(hit)
    return start + int(idx[0]) if len(idx) else None


def junctions(edges: list, tol: float = TOL) -> list:
    """Corners where ≥ 2 edge endpoints meet, and T-junctions where an endpoint lies on another edge."""
    ends = [(i, p) for i, e in enumerate(edges) for p in _endpoints(e)]
    out, used = [], set()
    for k, (i, p) in enumerate(ends):
        if k in used:
            continue
        group = [k] + [m for m in range(k + 1, len(ends))
                       if m not in used and np.linalg.norm(ends[m][1] - p) < tol]
        if len({ends[m][0] for m in group}) >= 2:
            used.update(group)
            out.append({"point": p.tolist(), "edges": sorted({ends[m][0] for m in group}),
                        "type": "corner"})
    for k, (i, p) in enumerate(ends):
        if k in used:
            continue
        for j, e in enumerate(edges):
            if j != i and _on_interior(p, e, tol):
                out.append({"point": p.tolist(), "edges": sorted([i, j]), "type": "T"})
                break
    return out


def _endpoints(e):
    if e.type in ("circle", "ellipse"):
        return []
    return [np.asarray(e.points[0], float), np.asarray(e.points[-1], float)]


def _on_interior(p, e, tol):
    ends = _endpoints(e)
    if any(np.linalg.norm(p - q) < tol for q in ends):
        return False
    if e.type == "line":
        a, b = np.array(e.params["p0"]), np.array(e.params["p1"])
        d = b - a
        t = np.dot(p - a, d) / np.dot(d, d)
        return 0 < t < 1 and np.linalg.norm(a + t * d - p) < tol
    if e.type in ("circle", "arc"):
        c = np.array(e.params["center"])
        if abs(np.linalg.norm(p - c) - e.params["radius"]) >= tol:
            return False
        if e.type == "circle":
            return True
        ang = np.degrees(np.arctan2(p[1] - c[1], p[0] - c[0]))
        rel = (ang - e.params["start_deg"]) % 360
        return rel < e.params["end_deg"] - e.params["start_deg"]
    seg_a, seg_b = e.points[:-1], e.points[1:]
    d = seg_b - seg_a
    t = np.clip(np.einsum("ij,ij->i", p - seg_a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
    return np.min(np.linalg.norm(seg_a + t[:, None] * d - p, axis=1)) < max(tol, CURVE_T_TOL)


def _merge(a, b):
    if a.kind != b.kind or a.type != b.type:
        return None
    if a.type == "line":
        return _merge_lines(a, b)
    if a.type == "arc":
        if np.linalg.norm(np.subtract(a.params["center"], b.params["center"])) < TOL and \
                abs(a.params["radius"] - b.params["radius"]) < TOL:
            return _merge_sweeps(a, b, "circle", {"center": a.params["center"], "radius": a.params["radius"]})
    if a.type == "ellipse_arc":
        same = (np.linalg.norm(np.subtract(a.params["center"], b.params["center"])) < TOL and
                np.allclose(a.params["radii"], b.params["radii"], atol=TOL) and
                abs((a.params["rotation_deg"] - b.params["rotation_deg"] + 90) % 180 - 90) < ANG_TOL)
        if same:
            base = {k: a.params[k] for k in ("center", "radii", "rotation_deg")}
            return _merge_sweeps(a, b, "ellipse", base)
    return None


def _merge_lines(a, b):
    pa = [np.array(a.params["p0"]), np.array(a.params["p1"])]
    pb = [np.array(b.params["p0"]), np.array(b.params["p1"])]
    for i in range(2):
        for j in range(2):
            if np.linalg.norm(pa[i] - pb[j]) < TOL:
                far_a, far_b = pa[1 - i], pb[1 - j]
                da, db = pa[i] - far_a, far_b - pb[j]
                cross = da[0] * db[1] - da[1] * db[0]
                if abs(cross) < TOL * np.linalg.norm(da) * np.linalg.norm(db) * 1e3 and np.dot(da, db) > 0:
                    pts = np.array([far_a, far_b])
                    return Edge2D("line", a.kind, {"p0": far_a.tolist(), "p1": far_b.tolist()}, pts)
    return None


def _merge_sweeps(a, b, full_type, base):
    for first, second in ((a, b), (b, a)):
        gap = (second.params["start_deg"] - first.params["end_deg"]) % 360
        if min(gap, 360 - gap) < ANG_TOL:
            s = first.params["start_deg"]
            sweep = (first.params["end_deg"] - s) + (second.params["end_deg"] - second.params["start_deg"])
            pts = np.vstack([first.points, second.points[1:]])
            if sweep >= 360 - ANG_TOL:
                return Edge2D(full_type, a.kind, dict(base), pts)
            return Edge2D(a.type, a.kind, {**base, "start_deg": s, "end_deg": s + sweep}, pts)
    return None
