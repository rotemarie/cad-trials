"""Synthetic rough sketches from clean SVG drawings, in Deep Sketch Vectorization's training layout.

Replaces the repo's Illustrator brush step (dataset/AI_add_brushes.jsx), which we can't run.
For each clean SVG writes:
  <out>/svg/<name>.svg            clean drawing rescaled to CANVAS x CANVAS (ground truth source)
  <out>/png/0K/<name>.png         one RGBA rough rendering per style K = 0..6
Training derives all targets from svg/, so geometry perturbations here teach the model to snap
back to the clean line. Sideways displacement and gaps stay within ~3 px (training clips distances
at 4.5); overshoots past line ends go up to 8 px, matching CADSketchNet corner crossings.

Usage: python make_rough.py <svg dir (searched recursively)> <out dir> [--n N] [--canvas 768] [--seed 0]
Source SVGs keep their path coordinates in user units (no transforms), as CAD-VGDrawing's do.
"""
import argparse, csv, random, zlib
from pathlib import Path
import numpy as np
import cv2
from svgpathtools import svg2paths

SS = 4  # supersampling factor for anti-aliased thin strokes
STYLES = {
    0: "clean pen",
    1: "pencil grain",
    2: "tapered pen",
    3: "tablet (CADSketchNet-like)",
    4: "tablet + wobble + over/undershoot",
    5: "tablet + doubled strokes",
    6: "tablet + breaks",
    7: "tablet sketch: length-scaled wobble, split and re-traced strokes, lumpy loops (Lee et al. 2019)",
    8: "Lee et al. 2019 line augmentation as described: quadratic Beziers, control-point noise, M_c x M_s",
}


def load_strokes(svg, canvas_px, rng, step=0.5, corner_deg=35):
    """Clean drawing fitted to the canvas, as polylines in canvas px.

    Each drawing is scaled so its long side fills 60-90% of the canvas (sources use only about
    half their viewBox), placed with a random offset, and split at sharp corners (pen lifts) at random.
    Returns (strokes, transformed svgpathtools paths, aspect ratio short/long side, canvas transform
    {"scale", "offset"} mapping source SVG units to canvas px).
    """
    paths, _ = svg2paths(str(svg))
    subs = [s for p in paths for s in p.continuous_subpaths() if s.length() > 0]
    if not subs:
        return [], [], 0.0
    boxes = np.array([s.bbox() for s in subs])  # xmin, xmax, ymin, ymax
    x0, x1, y0, y1 = boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max()
    span = max(x1 - x0, y1 - y0, 1e-6)
    scale = canvas_px * rng.uniform(0.6, 0.9) / span
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    off = complex(rng.uniform(0.05 * canvas_px, canvas_px - w - 0.05 * canvas_px) - x0 * scale,
                  rng.uniform(0.05 * canvas_px, canvas_px - h - 0.05 * canvas_px) - y0 * scale)
    aspect = min(x1 - x0, y1 - y0) / span
    strokes, scaled = [], []
    for sub in subs:
            scaled.append(sub.scaled(scale).translated(off))
            pts = []
            for seg in sub:
                n = max(2, int(seg.length() * scale / step))
                t = np.linspace(0, 1, n)
                z = np.array([seg.point(x) for x in t]) * scale + off
                pts.append(np.c_[z.real, z.imag])
                pts.append(None)  # segment boundary marker
            # merge segments, splitting at sharp corners with probability 0.6
            cur = []
            prev_dir = None
            for item in pts:
                if item is None:
                    continue
                d0 = item[1] - item[0]
                if cur and prev_dir is not None:
                    cosang = np.dot(prev_dir, d0) / (np.linalg.norm(prev_dir) * np.linalg.norm(d0) + 1e-9)
                    if cosang < np.cos(np.radians(corner_deg)) and rng.random() < 0.6:
                        strokes.append(np.vstack(cur))
                        cur = []
                cur.append(item if not cur else item[1:])
                prev_dir = item[-1] - item[-2]
            if cur:
                strokes.append(np.vstack(cur))
    return strokes, scaled, aspect, {"scale": float(scale), "offset": (float(off.real), float(off.imag))}


def normals(p):
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return np.c_[-d[:, 1], d[:, 0]]


def smooth_noise(n, rng, wavelength, amp):
    """1D low-frequency noise of length n samples (samples are ~0.5 px apart)."""
    k = max(2, int(n / (wavelength * 2)) + 2)
    ctrl = rng.normal(0, amp, k)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), ctrl)


def wobble(p, rng, amp):
    if len(p) < 4:
        return p
    return p + normals(p) * smooth_noise(len(p), rng, rng.uniform(30, 120), amp)[:, None]


def change_ends(p, rng, lo=-3.0, hi=8.0):
    """Overshoot (extend along the end tangent) or undershoot (trim) each end by a few px.

    Overshoots go further than undershoots: ink past a line end is simply marked empty by the
    targets, while undershoots must stay within the distance the targets cover.
    """
    closed = np.linalg.norm(p[0] - p[-1]) < 1.0
    out = p
    for end in (0, -1):
        delta = rng.uniform(lo, hi)
        if closed:
            delta = rng.uniform(-2.5, 2.5)
        if delta >= 0:
            a, b = (out[0], out[min(4, len(out) - 1)]) if end == 0 else (out[-1], out[max(-5, -len(out))])
            t = (a - b) / (np.linalg.norm(a - b) + 1e-9)
            ext = a + t * np.linspace(0, delta, max(2, int(delta / 0.5)))[:, None]
            out = np.vstack([ext[::-1], out]) if end == 0 else np.vstack([out, ext])
        else:
            k = int(-delta / 0.5)
            if 0 < k and len(out) > 2 * k + 4:
                out = out[k:] if end == 0 else out[:len(out) - k]
    return out


def breaks(p, rng, per_px=1 / 150):
    """Split a stroke at random short gaps (2-6 px)."""
    n = len(p)
    n_gaps = rng.poisson(n * 0.5 * per_px)
    if n_gaps == 0:
        return [p]
    cuts = sorted(rng.integers(8, max(9, n - 8), n_gaps))
    pieces, start = [], 0
    for c in cuts:
        gap = int(rng.uniform(2, 6) / 0.5)
        if c - start > 4:
            pieces.append(p[start:c])
        start = c + gap
    if n - start > 4:
        pieces.append(p[start:])
    return pieces


# --- style 07: sketching after Lee et al. 2019 ("Unpaired Sketch-to-Line Translation via Synthesis
# of Sketches"): each stroke deviates by an amount that grows with its length, long strokes are
# drawn as several independently perturbed pieces, and some pieces are traced more than once.
# Offsets are measured along the clean curve's normals and clipped to SKETCH_BAND, so the ink stays
# inside the ~4.5 px band the training targets cover; overshoots past a line's ends are allowed.
SKETCH_BAND = 3.6  # px
SKETCH_A = (0.3, 0.55)  # wobble amplitude = a * log(1 + length in px)


def _length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _is_closed(p):
    return len(p) > 8 and np.linalg.norm(p[0] - p[-1]) < 1.0


def _periodic_noise(n, rng, amp):
    """Smooth closed-loop noise: a few low lobes (2-4 per turn), as in lumpy hand-drawn ellipses."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = sum(rng.normal(0, 1) * np.sin(k * t + rng.uniform(0, 2 * np.pi)) for k in range(2, 5))
    return amp * out / (np.abs(out).max() + 1e-9)


def sketch_pieces(p, rng):
    """Split a long open stroke into pieces that overlap or leave a small gap (< 3 px) at each join."""
    L = _length(p)
    if _is_closed(p) or L < 60:
        return [p]
    m = min(1 + rng.poisson(0.8 if L < 200 else 1.5), int(L // 40))
    if m <= 1:
        return [p]
    n = len(p)
    cuts = np.sort(rng.uniform(0.15, 0.85, m - 1)) * n
    bounds = [0] + [int(c) for c in cuts] + [n]
    pieces = []
    for i in range(m):
        a, b = bounds[i], bounds[i + 1]
        if i > 0:  # join with the previous piece: overlap up to 5 px or a gap up to 3 px (0.5 px samples)
            a = int(np.clip(a - rng.uniform(-6, 10), 0, n - 2))
        if b - a >= 4:
            pieces.append(p[a:b])
    return pieces


def _move_end(p, rng, lo=-2.5, hi=6.0):
    """Overshoot (extend along the end tangent) or undershoot (trim) the last end by lo..hi px."""
    delta = rng.uniform(lo, hi)
    if delta >= 0:
        a, b = p[-1], p[max(-5, -len(p))]
        t = (a - b) / (np.linalg.norm(a - b) + 1e-9)
        return np.vstack([p, a + t * np.linspace(0, delta, max(2, int(delta / 0.5)))[1:, None]])
    k = int(-delta / 0.5)
    return p[:len(p) - k] if len(p) > 2 * k + 4 else p


def _offset(q, off):
    return q + normals(q) * np.clip(off, -SKETCH_BAND, SKETCH_BAND)[:, None]


def sketch_stroke(p, rng, a=None):
    """One clean stroke → list of polylines drawn the way a person sketches it."""
    a = rng.uniform(*SKETCH_A) if a is None else a
    if len(p) < 4 or _length(p) < 2.0:  # too small to sketch: draw as is
        return [p]
    closed = _is_closed(p)
    if closed:  # start somewhere else on the loop, and over- or under-close it
        p = np.roll(p[:-1] if np.linalg.norm(p[0] - p[-1]) < 1e-6 else p, -rng.integers(0, len(p) - 1), axis=0)
        extra = int(rng.uniform(-6, 14) / 0.5)
        # under-closing never removes more than a quarter of the loop (tiny holes kept > 1 point)
        p = np.vstack([p, p[:extra]]) if extra > 0 else p[:max(len(p) + extra, (3 * len(p)) // 4)]
    out = []
    pieces = [p] if closed else sketch_pieces(p, rng)  # a loop is drawn in one go
    for k, q in enumerate(pieces):
        n = len(q)
        amp = min(a * np.log1p(_length(q)), SKETCH_BAND - 0.4)
        if closed:  # small holes would turn into peanuts: keep the wobble under 10% of the radius
            amp = min(amp, 0.1 * np.linalg.norm(q - q.mean(0), axis=1).mean())
        if closed:
            off = _periodic_noise(n, rng, amp)
        else:
            off = smooth_noise(n, rng, n / rng.uniform(1.5, 3.0), amp / 2)
        line = _offset(q, off)
        if not closed:  # over/undershoot only at the stroke's own ends, not at joins between pieces
            if k == 0:
                line = _move_end(line[::-1], rng)[::-1]
            if k == len(pieces) - 1:
                line = _move_end(line, rng)
        out.append(line)
        for _ in range(min(rng.poisson(0.35), 2)):  # re-trace part of the piece, slightly off
            i0 = rng.integers(0, max(1, n // 3))
            i1 = rng.integers(min(n, i0 + n // 2), n + 1)
            if i1 - i0 < 4:
                continue
            shift = rng.uniform(-1.4, 1.4)
            redo = off[i0:i1] + shift + smooth_noise(i1 - i0, rng, (i1 - i0) / 2, 0.4)
            out.append(_offset(q[i0:i1], redo))
    return out


# --- style 08: Lee et al. 2019's rule-based line augmentation, as the paper describes it (no code
# was released). Each stroke is a chain of quadratic Beziers; each curve s is cut evenly into M_c
# pieces and drawn M_s times, every piece with Gaussian noise of std alpha * log(length(s)) added to
# its three control points; M_c, M_s ~ Poisson(3) (0 read as 1), alpha in {30, 40, 50}. The paper
# does not give the units of alpha * log(length); LEE_SCALE maps it to px on our 768 px canvas and
# is our choice, calibrated by eye and by how much ink leaves the training targets' band.
# Not included: their background colour / illumination changes and hatch-filled regions (the
# vectorizer's training code adds paper texture itself; hatching is not how CAD parts are sketched).
LEE_ALPHAS = (30, 40, 50)
LEE_SCALE = 0.01  # 0.6% of ink outside the 4.5 px band on our 7-drawing check; 0.02 -> 6%, 0.04 -> 19%
LEE_FIT_TOL = 0.4  # px, quadratic fit tolerance


def bezier2(c, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * c[0] + 2 * (1 - t) * t * c[1] + t ** 2 * c[2]


def _fit_quadratic(p):
    """Least-squares quadratic Bezier with fixed ends, chord-length parameters; (control pts, max error)."""
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = (cum / max(cum[-1], 1e-12))[:, None]
    w = 2 * (1 - t) * t
    r = p - (1 - t) ** 2 * p[0] - t ** 2 * p[-1]
    ww = float((w * w).sum())
    c1 = (w * r).sum(0) / ww if ww > 1e-9 else (p[0] + p[-1]) / 2  # 2-point stroke: a straight segment
    c = np.array([p[0], c1, p[-1]])
    err = np.linalg.norm((1 - t) ** 2 * c[0] + w * c[1] + t ** 2 * c[2] - p, axis=1).max()
    return c, err


def to_quadratics(p, tol=LEE_FIT_TOL):
    c, err = _fit_quadratic(p)
    if err <= tol or len(p) < 7:
        return [c]
    m = len(p) // 2
    return to_quadratics(p[:m + 1], tol) + to_quadratics(p[m:], tol)


def _quad_length(c):
    return _length(bezier2(c, 64))


def split_quadratic(c, k):
    """k pieces of equal parameter span (de Casteljau)."""
    def B(t):
        return (1 - t) ** 2 * c[0] + 2 * (1 - t) * t * c[1] + t ** 2 * c[2]

    out = []
    for a, b in zip(np.linspace(0, 1, k + 1)[:-1], np.linspace(0, 1, k + 1)[1:]):
        dB = 2 * ((1 - a) * (c[1] - c[0]) + a * (c[2] - c[1]))
        out.append(np.array([B(a), B(a) + (b - a) / 2 * dB, B(b)]))
    return out


def perturb_quadratic(c, rng, alpha, scale, length=None):
    L = _quad_length(c) if length is None else length
    sigma = scale * alpha * np.log(max(L, 1.0))
    return c + rng.normal(0, sigma, (3, 2))


def lee_counts(rng):
    return max(1, int(rng.poisson(3))), max(1, int(rng.poisson(3)))


def lee_stroke(p, rng, alpha, scale=None):
    scale = LEE_SCALE if scale is None else scale
    out = []
    for c in to_quadratics(p):
        mc, ms = lee_counts(rng)
        pieces = split_quadratic(c, mc)
        for _ in range(ms):
            for piece in pieces:
                q = perturb_quadratic(piece, rng, alpha, scale)
                out.append(bezier2(q, max(8, int(_quad_length(q) / 0.5))))
    return out


# --- --sketch-geometry: large-scale imprecision of the drawing itself (bowed lines, lumpy loops,
# drifting proportions). Applied before the target SVG is written, so target and every style share
# it; cadification gets the exact geometry back through the index's canvas transform. Every step
# keeps touching strokes touching: bows and lumps are pinned to zero where another stroke's end
# touches them, and the global warp is one continuous field.
GEO_BOW = (0.02, 8.0)  # peak bow: fraction of the bowed span, capped in px
GEO_LUMP = (0.03, 0.06)  # loop lumpiness, fraction of the loop's mean radius
GEO_ASPECT = 0.06  # loop aspect change, +-
GEO_PIN_WIDTH = 0.7  # rad; how gradually a loop eases into a point another stroke touches
GEO_WARP = (0.01, 0.025)  # global warp, fraction of the drawing's size
GEO_NODE = (0.004, 0.009)  # corner jitter (and loop shift), fraction of the drawing's size
TOUCH_PX = 1.0


def _project(poly, p):
    """(distance, arc-length fraction) of the point of poly nearest to p."""
    a, b = poly[:-1], poly[1:]
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-12)
    t = np.clip(((p - a) * d).sum(1) / dd, 0, 1)
    dist = np.linalg.norm(a + t[:, None] * d - p, axis=1)
    k = int(np.argmin(dist))
    seglen = np.sqrt(dd)
    cum = np.concatenate([[0], np.cumsum(seglen)])
    return dist[k], (cum[k] + t[k] * seglen[k]) / max(cum[-1], 1e-9)


def _pins(strokes):
    """For each stroke, arc-length fractions where another stroke's endpoint touches it."""
    ends = [(j, q[e]) for j, q in enumerate(strokes) if not _is_closed(q) for e in (0, -1)]
    pins = []
    for i, p in enumerate(strokes):
        lo, hi = p.min(0) - TOUCH_PX, p.max(0) + TOUCH_PX
        mine = []
        for j, q in ends:
            if j != i and (q >= lo).all() and (q <= hi).all():
                d, u = _project(p, q)
                if d < TOUCH_PX:
                    mine.append(u)
        pins.append(sorted(mine))
    return pins


def _bow(p, pins, rng):
    L = _length(p)
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) / max(L, 1e-9)
    chord = p[-1] - p[0]
    n = np.array([-chord[1], chord[0]]) / (np.linalg.norm(chord) + 1e-9)
    knots = [0.0] + [u for u in pins if 0.02 < u < 0.98] + [1.0]
    off = np.zeros(len(p))
    for u0, u1 in zip(knots[:-1], knots[1:]):
        span = (u1 - u0) * L
        peak = rng.uniform(-1, 1) * min(GEO_BOW[0] * span, GEO_BOW[1])
        m = (cum >= u0) & (cum <= u1)
        off[m] = peak * np.sin(np.pi * (cum[m] - u0) / max(u1 - u0, 1e-9))
    return p + off[:, None] * n


def _lump_params(rng):
    return {"amp": rng.uniform(*GEO_LUMP), "coef": rng.normal(0, 1, 3), "phase": rng.uniform(0, 2 * np.pi, 3),
            "phi": rng.uniform(0, np.pi), "s": 1 + rng.uniform(-GEO_ASPECT, GEO_ASPECT)}


def _lump(p, pin_angles, par):
    """Lumpy, slightly re-proportioned loop. Loops that share a centre get the same par and pins, so
    concentric rims distort together and never cross."""
    c = p[:-1].mean(0)
    rel = p - c
    R = np.linalg.norm(rel, axis=1).mean()
    th = np.arctan2(rel[:, 1], rel[:, 0])
    radial = sum(par["coef"][k - 2] * np.sin(k * th + par["phase"][k - 2]) for k in range(2, 5))
    radial = par["amp"] * R * radial / (np.abs(radial).max() + 1e-9)
    cph, sph = np.cos(par["phi"]), np.sin(par["phi"])
    along = rel @ np.array([cph, sph])
    disp = np.outer(along * (par["s"] - 1), [cph, sph])
    disp += rel / (np.linalg.norm(rel, axis=1, keepdims=True) + 1e-9) * radial[:, None]
    for tp in pin_angles:  # touching points stay put; a wide window eases the loop into them
        dth = np.angle(np.exp(1j * (th - tp)))
        disp *= (1 - np.exp(-dth ** 2 / (2 * GEO_PIN_WIDTH ** 2)))[:, None]
    return p + disp


def _node_jitter(strokes, size, rng):
    """Move each corner by its own small offset; open strokes follow their two end corners linearly
    (straight lines stay straight), loops shift as a whole, and an end that touches another stroke's
    interior (a T-junction, or a line ending on a loop) moves with that stroke."""
    amp = rng.uniform(*GEO_NODE) * size
    closed = [_is_closed(p) for p in strokes]
    shift = {i: rng.normal(0, amp / 1.5, 2) for i, c in enumerate(closed) if c}
    ends = [(i, e) for i, c in enumerate(closed) if not c for e in (0, 1)]
    pos = {(i, e): strokes[i][0 if e == 0 else -1] for i, e in ends}
    host = {}  # end -> (host stroke, arc fraction) when it touches another stroke's interior
    for i, e in ends:
        for j, q in enumerate(strokes):
            if j == i:
                continue
            d, u = _project(q, pos[(i, e)])
            if d < TOUCH_PX and (closed[j] or 0.01 < u < 0.99):
                host[(i, e)] = (j, u)
                break
    node_of, nodes = {}, []  # free ends that coincide share one offset
    for key in ends:
        if key in host:
            continue
        for n, members in enumerate(nodes):
            if np.linalg.norm(pos[members[0]] - pos[key]) < TOUCH_PX:
                members.append(key); node_of[key] = n
                break
        else:
            node_of[key] = len(nodes); nodes.append([key])
    disp = {key: None for key in ends}
    node_off = []
    for members in nodes:  # a corner moves at most 12% of its shortest stroke, so small features
        off = rng.normal(0, amp, 2)  # (a hole drawn as two arcs) keep their shape
        cap = 0.12 * min(_length(strokes[i]) for i, _ in members)
        node_off.append(off * min(1.0, cap / (np.linalg.norm(off) + 1e-9)))
    for key, n in node_of.items():
        disp[key] = node_off[n]
    for _ in range(6):  # resolve ends hosted by other strokes (hosts may themselves be hosted)
        for key, (j, u) in host.items():
            if disp[key] is not None:
                continue
            if closed[j]:
                disp[key] = shift[j]
            elif disp[(j, 0)] is not None and disp[(j, 1)] is not None:
                disp[key] = (1 - u) * disp[(j, 0)] + u * disp[(j, 1)]
    for key in ends:
        if disp[key] is None:
            disp[key] = np.zeros(2)
    out = []
    for i, p in enumerate(strokes):
        if closed[i]:
            out.append(p + shift[i])
            continue
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        u = (cum / max(cum[-1], 1e-9))[:, None]
        out.append(p + (1 - u) * disp[(i, 0)] + u * disp[(i, 1)])
    return out


def sketch_geometry(strokes, rng):
    """Large-scale hand-drawn imprecision for a whole drawing (canvas px polylines in and out)."""
    pins = _pins(strokes)
    closed = [_is_closed(p) for p in strokes]
    # loops sharing a centre (rims, counterbores) share one lump pattern and their pinned angles
    centre = {i: strokes[i][:-1].mean(0) for i, c in enumerate(closed) if c}
    radius = {i: np.linalg.norm(strokes[i] - centre[i], axis=1).mean() for i in centre}
    group = {}
    for i in centre:
        for j in group:
            if np.linalg.norm(centre[i] - centre[j]) < 0.25 * min(radius[i], radius[j]):
                group[i] = group[j]
                break
        else:
            group[i] = i
    par = {g: _lump_params(rng) for g in set(group.values())}
    angles = {g: [] for g in par}
    for i in centre:
        rel = strokes[i] - centre[i]
        angles[group[i]] += [float(np.arctan2(*rel[min(int(u * (len(rel) - 1)), len(rel) - 1)][::-1]))
                             for u in pins[i]]
    out = [_lump(p, angles[group[i]], par[group[i]]) if closed[i] else _bow(p, pins[i], rng)
           for i, p in enumerate(strokes)]
    pts = np.vstack(out)
    out = _node_jitter(out, float(np.ptp(pts, axis=0).max()), rng)
    pts = np.vstack(out)
    lo, hi = pts.min(0), pts.max(0)
    size = float((hi - lo).max())
    k = rng.integers(3, 6)
    centers = lo + rng.uniform(0, 1, (k, 2)) * (hi - lo)
    sig = rng.uniform(0.25, 0.6, k) * size
    vec = rng.normal(0, 1, (k, 2))

    def field(x):
        w = np.exp(-((x[:, None, :] - centers[None]) ** 2).sum(-1) / (2 * sig[None] ** 2))
        return w @ vec

    scale = rng.uniform(*GEO_WARP) * size / (np.linalg.norm(field(pts), axis=1).max() + 1e-9)
    return [q + scale * field(q) for q in out]


def write_polylines_svg(path, strokes, canvas_px):
    body = "\n".join('  <path d="M ' + " L ".join(f"{x:.2f} {y:.2f}" for x, y in q)
                     + '" fill="none" stroke="#000000" stroke-width="1"/>' for q in strokes)
    path.write_text(f'<?xml version="1.0" ?>\n<svg xmlns="http://www.w3.org/2000/svg" '
                    f'width="{canvas_px}" height="{canvas_px}" version="1.1">\n{body}\n</svg>\n')


def draw(canvas, p, widths):
    q = np.round(p * SS * 16).astype(np.int32)  # cv2 fixed-point coords (shift=4)
    for i in range(len(q) - 1):
        th = max(1, int(round(widths[i] * SS)))
        cv2.line(canvas, tuple(q[i]), tuple(q[i + 1]), 255, th, cv2.LINE_AA, shift=4)


def grain(shape, rng, strength):
    g = rng.normal(0, 1, shape).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 0.7)
    g /= g.std() + 1e-9
    return np.clip(1 - strength * np.abs(g), 0, 1)


def render(strokes, canvas_px, style, rng):
    big = np.zeros((canvas_px * SS, canvas_px * SS), np.uint8)
    tablet = style >= 3
    sketch_a = rng.uniform(*SKETCH_A) if style == 7 else None  # one hand per drawing
    lee_alpha = float(rng.choice(LEE_ALPHAS)) if style == 8 else None
    if style == 0:
        base_w, ink = rng.uniform(0.8, 2.0), rng.uniform(0, 40)
    elif style == 1:
        base_w, ink = rng.uniform(0.7, 1.6), rng.uniform(40, 120)
    elif style == 2:
        base_w, ink = rng.uniform(1.0, 2.2), rng.uniform(0, 60)
    else:  # tablet, matched by eye to CADSketchNet at 768 px: solid dark-grey ~1 px strokes
        base_w, ink = rng.uniform(0.8, 1.6), rng.uniform(30, 110)
    for p in strokes:
        if style == 4:
            p = change_ends(wobble(p, rng, rng.uniform(0.3, 2.0)), rng)
        pieces = (breaks(p, rng) if style == 6 else sketch_stroke(p, rng, sketch_a) if style == 7
                  else lee_stroke(p, rng, lee_alpha) if style == 8 else [p])
        for q in pieces:
            n = len(q)
            w = np.full(n, base_w * rng.uniform(0.85, 1.15))
            if style == 2:  # pressure taper at both ends
                t = np.linspace(0, 1, n)
                w *= np.clip(np.minimum(t, 1 - t) * 8, 0.25, 1.0)
            draw(big, q, w)
            if style == 5 and rng.random() < 0.5 and n > 20:  # retrace part of the stroke
                a = rng.integers(0, n // 2)
                b = rng.integers(a + n // 3, n + 1)
                r = wobble(q[a:b] + normals(q[a:b]) * rng.uniform(0.6, 2.0) * rng.choice([-1, 1]), rng, 0.5)
                draw(big, r, w[a:b] * 0.9)
    cov = cv2.resize(big, (canvas_px, canvas_px), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if style == 1:
        cov *= grain(cov.shape, rng, rng.uniform(0.25, 0.5))
    elif tablet:
        cov *= grain(cov.shape, rng, rng.uniform(0.03, 0.15))
    alpha = np.clip(cov * 254, 0, 254).astype(np.uint8)
    rgba = np.zeros((canvas_px, canvas_px, 4), np.uint8)
    rgba[..., :3] = int(ink)
    rgba[..., 3] = alpha
    return rgba


def write_svg(path, scaled, canvas_px):
    body = "\n".join(f'  <path d="{p.d()}" fill="none" stroke="#000000" stroke-width="1"/>' for p in scaled)
    path.write_text(f'<?xml version="1.0" ?>\n<svg xmlns="http://www.w3.org/2000/svg" '
                    f'width="{canvas_px}" height="{canvas_px}" version="1.1">\n{body}\n</svg>\n')


def usable(strokes, aspect):
    # drop near-empty drawings and slivers (thin rods, whose short side is a few px once fitted)
    return len(strokes) >= 2 and aspect >= 0.1


def main():
    global LEE_SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("svg_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=0, help="use only the first N source files after shuffling (0 = all)")
    ap.add_argument("--canvas", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0, help="this process's shard index")
    ap.add_argument("--nshards", type=int, default=1, help="total number of parallel processes")
    ap.add_argument("--parts", default="",
                    help="parts.csv from cad_trials.drawings.finalize: use only kept parts (status ok); "
                         "the input must then be the exporter's <out> folder")
    ap.add_argument("--split", default="", help="with --parts: only parts of this split (train, val, test)")
    ap.add_argument("--lee-scale", type=float, default=LEE_SCALE,
                    help="style 08: px per unit of Lee et al.'s alpha * log(length) (our rescaling)")
    ap.add_argument("--sketch-geometry", action="store_true",
                    help="also make the large-scale geometry hand-drawn (bowed lines, lumpy loops, drifting "
                         "proportions); applied to the target SVG and every style")
    ap.add_argument("--exclude-views", default="",
                    help="comma-separated view names to skip, e.g. front,top,right (files view_<name>.svg)")
    a = ap.parse_args()
    LEE_SCALE = a.lee_scale

    out = Path(a.out_dir)
    (out / "svg").mkdir(parents=True, exist_ok=True)
    for k in STYLES:
        (out / "png" / f"{k:02d}").mkdir(parents=True, exist_ok=True)
    src = Path(a.svg_dir)
    skip = {f"view_{v.strip()}" for v in a.exclude_views.split(",") if v.strip()}
    files = sorted(f for f in src.rglob("*.svg") if f.stem not in skip)
    if a.parts:
        with open(a.parts) as pf:
            keep = {(r["source"], r["id"]) for r in csv.DictReader(pf)
                    if r["status"] == "ok" and (not a.split or r["split"] == a.split)}
        files = [f for f in files if tuple(f.relative_to(src).parts[:2]) in keep]
    random.Random(a.seed).shuffle(files)
    if a.n:
        files = files[:a.n]
    # Output names are the 7-digit position in the shuffled list: the repo's ground-truth script
    # parses names as integers. index_<shard>.csv maps them back to the source drawings by their path
    # relative to svg_dir.
    done = skipped = 0
    index_path = out / f"index_{a.shard:02d}.csv"
    new_index = not index_path.exists()
    last = f"{max(STYLES):02d}"
    with open(index_path, "a", newline="") as fh:
        index = csv.writer(fh)
        if new_index:
            index.writerow(["name", "source", "scale", "offset_x", "offset_y", "sketch_geometry", "geo_seed"])
        for i in range(a.shard, len(files), a.nshards):
            f, name = files[i], f"{i:07d}"
            rel = f.relative_to(src).as_posix()  # unique even when many parts share view_front.svg
            if (out / "png" / last / f"{name}.png").exists():
                done += 1
                continue
            rng = np.random.default_rng(zlib.crc32(f"{a.seed}:{rel}".encode()))
            strokes, scaled, aspect, fit = load_strokes(f, a.canvas, rng)
            if not usable(strokes, aspect):
                skipped += 1
                continue
            geo_seed = zlib.crc32(f"geo:{a.seed}:{rel}".encode())  # own generator: style noise unchanged
            if a.sketch_geometry:
                strokes = sketch_geometry(strokes, np.random.default_rng(geo_seed))
                write_polylines_svg(out / "svg" / f"{name}.svg", strokes, a.canvas)
            else:
                write_svg(out / "svg" / f"{name}.svg", scaled, a.canvas)
            for k in STYLES:
                img = render(strokes, a.canvas, k, rng)
                cv2.imwrite(str(out / "png" / f"{k:02d}" / f"{name}.png"), img[..., [2, 1, 0, 3]])
            index.writerow([name, rel, f"{fit['scale']:.6g}", f"{fit['offset'][0]:.4f}", f"{fit['offset'][1]:.4f}",
                            int(a.sketch_geometry), geo_seed])
            fh.flush()
            done += 1
            if done % 500 == 0:
                print(f"shard {a.shard}: {done} drawings, {skipped} skipped", flush=True)
    print(f"shard {a.shard} done: {done} drawings, {skipped} skipped (too small / sliver / empty)")


if __name__ == "__main__":
    main()
