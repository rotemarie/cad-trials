"""The proposal's figures.

main_figure.pdf: freehand sketch → vectorized strokes → editable 2D CAD drawing, and a row showing an
interactive edit (strokes erased and added → the drawing updates locally).
data_figure.pdf: how synthetic training pairs are made (3D part → projected drawing → rough sketch).

    .venv/bin/python proposal/figures/make_main_figure.py      # writes both PDFs here

Reads only proposal/figures/src/ (made by prepare_inputs.py), so it needs no CAD libraries.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"

INK = "#1b1b1b"
MUTED = "#6b6b6b"
ACCENT = "#1f5fa8"  # stage 2 (this thesis)
ERASE = "#c0392b"
TYPE_COLOR = {"line": INK, "arc": "#1f5fa8", "circle": "#1f5fa8",
              "ellipse": "#c8611e", "ellipse_arc": "#c8611e", "bspline": "#7a3e9d"}
TYPE_LABEL = {"line": "line", "arc": "circular arc", "ellipse": "ellipse / elliptical arc"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8, "pdf.fonttype": 42,
})


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def draw_edges(ax, edges, lw=0.9, by_type=True, color=None, ls="-"):
    for e in edges:
        p = np.asarray(e["points"]) if "points" in e else None
        if p is None:
            continue
        c = color or (TYPE_COLOR.get(e["type"], INK) if by_type else INK)
        ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, ls=ls, solid_capstyle="round")


def draw_constraints(ax, edges, cons, scale):
    h, gap = 0.022 * scale, 0.014 * scale
    for k, group in enumerate(cons["parallel"], start=1):  # k ticks per parallel group
        for i in group:
            p0, p1 = np.array(edges[i]["params"]["p0"]), np.array(edges[i]["params"]["p1"])
            u = _unit(p1 - p0)
            n = np.array([-u[1], u[0]])
            m = (p0 + p1) / 2
            for t in (np.arange(k) - (k - 1) / 2) * gap:
                c = m + t * u
                a, b = c - h * (n + 0.35 * u), c + h * (n + 0.35 * u)
                ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.7)
    for c in cons["concentric"]:
        x, y = c["center"]
        ax.plot(x, y, marker="o", ms=6, mfc="none", mec=INK, mew=0.7)
        ax.plot(x, y, marker=".", ms=3, color=INK)
    seen = set()
    for x, y in cons["tangent"]:
        key = (round(x, 4), round(y, 4))
        if key in seen:
            continue
        seen.add(key)
        ax.plot(x, y, marker="^", ms=4.2, mfc="white", mec=INK, mew=0.7, zorder=5)
    tangent_pts = seen
    for x, y in cons["coincident"]:
        if (round(x, 4), round(y, 4)) in tangent_pts:
            continue
        ax.plot(x, y, marker="o", ms=2.2, color=INK, zorder=4)


def show_image(ax, path, frame=True, darken=1.0, thicken=0):
    im = Image.open(path).convert("RGB")
    if thicken:  # 1-px strokes vanish when a large image is shrunk to a small panel
        im = im.filter(ImageFilter.MinFilter(thicken))
    if darken != 1.0:  # thin anti-aliased strokes print too faint; deepen the ink, keep white paper
        a = np.asarray(im).astype(float) / 255
        im = Image.fromarray((255 * a ** darken).astype(np.uint8))
    ax.imshow(im, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(frame)
        s.set_linewidth(0.5); s.set_color("#bbbbbb")


def show_drawing(ax, edges, pad=0.04):
    pts = np.vstack([np.asarray(e["points"]) for e in edges])
    lo, hi = pts.min(0), pts.max(0)
    span = (hi - lo).max()
    ax.set_xlim(lo[0] - pad * span, hi[0] + pad * span)
    ax.set_ylim(hi[1] + pad * span, lo[1] - pad * span)  # y down
    ax.set_aspect("equal", adjustable="datalim")  # fill the panel box
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color("#bbbbbb")
    return span


def arrow(fig, x0, x1, y, text, color=MUTED, weight="normal", dy=0.03):
    fig.patches.append(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=9, lw=1.0, color=color))
    fig.text((x0 + x1) / 2, y - dy, text, ha="center", va="top", fontsize=7.2, color=color,
             fontweight=weight, linespacing=1.15)


# Both figures are laid out on the same canvas (inches below are fractions of H) and saved with a
# tight bounding box, so each keeps the geometry it had when they were one figure.
W, H = 6.5, 5.45
K = 3.3 / H  # vertical offsets were tuned for a 3.3 in tall figure; keep them in inches


def build(out_pdf: Path) -> Path:
    out_pdf = Path(out_pdf)
    target = json.loads((SRC / "target_drawing.json").read_text())
    edited = json.loads((SRC / "edited_drawing.json").read_text())

    k = K
    fig = plt.figure(figsize=(W, H))
    # top row: three equal panels with room for arrows between them; height follows the sketch's
    # aspect (416 x 324 px) so the images fill their boxes
    pw = 0.265
    ph = pw * W * (324 / 416) / H
    top_y = 3.85 / H
    xs = [0.005, 0.3675, 0.73]
    labels = ["(a) Freehand sketch", "(b) Vectorized strokes", "(c) Editable 2D CAD drawing"]
    axes = [fig.add_axes([x, top_y, pw, ph]) for x in xs]
    show_image(axes[0], SRC / "sketch.png")
    show_image(axes[1], SRC / "vectorized.png", darken=6.0)
    span = show_drawing(axes[2], target["edges"])
    draw_edges(axes[2], target["edges"])
    draw_constraints(axes[2], target["edges"], target["constraints"], span)
    for ax, lab in zip(axes, labels):
        ax.set_title(lab, fontsize=8.5, pad=3, loc="left")
    axes[2].title.set_color(ACCENT)
    for s in axes[2].spines.values():
        s.set_color(ACCENT); s.set_linewidth(0.8)

    ay = top_y + ph / 2 + 0.04 * k
    arrow(fig, xs[0] + pw + 0.008, xs[1] - 0.008, ay, "vectorization\n(existing)", dy=0.03 * k)
    arrow(fig, xs[1] + pw + 0.008, xs[2] - 0.008, ay, "cadification\n(this thesis)", ACCENT, "bold", dy=0.03 * k)

    # captions under the top panels
    fig.text(xs[0], top_y - 0.02 * k, "real hand-drawn sketch (CADSketchNet)", fontsize=6.6, color=MUTED, va="top")
    fig.text(xs[1], top_y - 0.02 * k, "clean curves; no primitives,\nconstraints or connectivity",
             fontsize=6.6, color=MUTED, va="top")
    _legend(fig, xs[2], top_y - 0.02 * k, {e["type"].replace("ellipse_arc", "ellipse").replace("circle", "arc")
                                            for e in target["edges"]}, k)

    # interaction row: the drawing in (c) is edited by strokes and updated locally
    mid_y = 1.45 / H
    rule_y = 3.25 / H
    fig.add_artist(plt.Line2D([0.005, 0.995], [rule_y, rule_y], transform=fig.transFigure, color="#cccccc", lw=0.6))
    fig.text(0.005, rule_y - 0.02 * k, "Interactive editing:", fontsize=7.6, va="center", fontweight="bold")
    fig.text(0.005, mid_y + ph / 2, "The user keeps sketching on\nthe drawing. Here they erase\nthe raised "
             "ring and draw a\nsmall hole. Only the affected\nprimitives change: the ring\ngoes, the bore "
             "edge moves\nback to the housing face\n(still concentric), the hole\nis added. Everything else\n"
             "and its constraints stay.", fontsize=6.6, color=MUTED, va="center", linespacing=1.3)
    d_ax = fig.add_axes([xs[1], mid_y, pw, ph])
    e_ax = fig.add_axes([xs[2], mid_y, pw, ph])
    for ax in (d_ax, e_ax):
        show_drawing(ax, target["edges"])
    kept = [e for e in target["edges"] if not any(e["points"] == f["points"] for f in edited["erased"])]
    draw_edges(d_ax, kept, lw=0.7, color="#9a9a9a")
    draw_edges(d_ax, edited["erased"], lw=1.1, color=ERASE, ls=(0, (2.2, 1.6)))
    for e in edited["edges"]:
        if e["status"] == "new" and e["kind"] == "sharp" and _is_user_stroke(e, edited):
            d_ax.plot(*_rough(np.asarray(e["points"])).T, color=ACCENT, lw=1.1, solid_capstyle="round")
    draw_edges(e_ax, [e for e in edited["edges"] if e["status"] == "kept"], lw=0.7, color="#9a9a9a")
    new = [e for e in edited["edges"] if e["status"] == "new"]
    draw_edges(e_ax, new, lw=1.2, color=ACCENT)
    new_ids = {i for i, e in enumerate(edited["edges"]) if e["status"] == "new"}
    for c in edited["constraints"]["concentric"]:
        if new_ids & set(c["edges"]):
            x, y = c["center"]
            e_ax.plot(x, y, marker="o", ms=6, mfc="none", mec=INK, mew=0.7)
            e_ax.plot(x, y, marker=".", ms=3, color=INK)
    d_ax.set_title("(d) Edit: erase and add strokes", fontsize=8.5, pad=3, loc="left")
    e_ax.set_title("(e) Updated drawing", fontsize=8.5, pad=3, loc="left", color=ACCENT)
    for s in e_ax.spines.values():
        s.set_color(ACCENT); s.set_linewidth(0.8)
    arrow(fig, xs[1] + pw + 0.008, xs[2] - 0.008, mid_y + ph / 2 + 0.04 * k, "local update\n(this thesis)",
          ACCENT, "bold", dy=0.03 * k)
    _key(fig, xs[1], mid_y - 0.02 * k, [("erased", ERASE, (0, (2.2, 1.6))), ("user stroke", ACCENT, "-")])
    _key(fig, xs[2], mid_y - 0.02 * k, [("unchanged", "#9a9a9a", "-"), ("new or updated", ACCENT, "-")])

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_pdf


def build_data(out_pdf: Path) -> Path:
    """Training pairs: 3D CAD part → projected drawing (exact primitives) → rough sketch."""
    out_pdf = Path(out_pdf)
    clean = json.loads((SRC / "abc_clean.json").read_text())
    for e in clean["edges"]:  # the exporter's JSON holds parameters; sample them for drawing
        e["points"] = _sample(e)

    k = K
    fig = plt.figure(figsize=(W, H))
    sy, sh = 0.0, 0.36 * k
    bx = [0.0, 0.37, 0.74]
    bw = 0.26
    b0 = fig.add_axes([bx[0], sy, bw, sh]); show_image(b0, SRC / "abc_part3d.png", frame=False)
    b1 = fig.add_axes([bx[1], sy, bw, sh]); show_drawing(b1, clean["edges"], pad=0.06); draw_edges(b1, clean["edges"], lw=0.6)
    b2 = fig.add_axes([bx[2], sy, bw, sh]); show_image(b2, SRC / "abc_rough.png", darken=2.0, thicken=5)
    for s in b1.spines.values():
        s.set_visible(True)
    my = sy + sh / 2
    arrow(fig, bx[0] + bw + 0.012, bx[1] - 0.012, my + 0.035 * k, "projection", dy=0.03 * k)
    arrow(fig, bx[1] + bw + 0.012, bx[2] - 0.012, my + 0.035 * k, "roughening", dy=0.03 * k)
    for ax, lab in zip((b0, b1, b2), ("3D CAD part", "projected drawing", "rough sketch")):
        ax.set_title(lab, fontsize=7.6, pad=2, loc="left")

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_pdf


def _key(fig, x, y, items):
    xx = x
    for name, col, ls in items:
        fig.add_artist(plt.Line2D([xx, xx + 0.022], [y - 0.008, y - 0.008], transform=fig.transFigure,
                                  color=col, lw=1.1, ls=ls))
        fig.text(xx + 0.026, y, name, fontsize=6.6, va="top", color=MUTED)
        xx += 0.026 + 0.0105 * len(name) + 0.02


def _is_user_stroke(e, edited):
    """The hole is the edge the user drew; the moved bore edge is a consequence the system infers."""
    return e["params"]["radii"][0] < 0.05 if "radii" in e["params"] else False


def _rough(p, seed=3):
    """A hand-drawn-looking copy of a closed curve: low-frequency wobble and a small overshoot."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, len(p))
    span = np.ptp(p, axis=0).max()
    wob = sum(rng.normal(0, 0.05) * np.sin(2 * np.pi * (f * t + rng.random())) for f in (1, 2, 3))
    c = p.mean(0)
    q = c + (p - c) * (1 + wob)[:, None]
    return np.vstack([q, q[: len(q) // 6] * 1.0 + (q[: len(q) // 6] - c) * 0.12])


def _legend(fig, x, y, present, k=1.0):
    items = [(n, TYPE_COLOR[n]) for n in ("line", "arc", "ellipse") if n in present]
    t = fig.text(x, y, "", fontsize=6.6, va="top")
    parts = []
    for name, col in items:
        parts.append((name, col))
    xx = x
    for name, col in parts:
        fig.add_artist(plt.Line2D([xx, xx + 0.018], [y - 0.012 * k, y - 0.012 * k], transform=fig.transFigure,
                                  color=col, lw=1.2))
        fig.text(xx + 0.022, y, name, fontsize=6.6, va="top", color=MUTED)
        xx += 0.022 + 0.012 * len(name) + 0.012
    fig.text(x, y - 0.045 * k, "constraints:  ticks = parallel,  $\\odot$ = concentric,\n"
             "$\\triangle$ = tangent,  $\\bullet$ = coincident", fontsize=6.6, va="top", color=MUTED,
             linespacing=1.25)
    del t


def _sample(e):
    """Points on an edge from its JSON parameters (same conventions as the exporter's writers)."""
    n = 120
    if e["type"] == "line":
        return np.linspace(e["p0"], e["p1"], 2)
    if e["type"] in ("circle", "arc"):
        s, f = (0, 360) if e["type"] == "circle" else (e["start_deg"], e["end_deg"])
        t = np.radians(np.linspace(s, f, n))
        return np.c_[np.cos(t), np.sin(t)] * e["radius"] + e["center"]
    if e["type"] in ("ellipse", "ellipse_arc"):
        s, f = (0, 360) if e["type"] == "ellipse" else (e["start_deg"], e["end_deg"])
        t = np.radians(np.linspace(s, f, n))
        a, b = e["radii"]
        r = np.radians(e["rotation_deg"])
        x, y = a * np.cos(t), b * np.sin(t)
        return np.c_[x * np.cos(r) - y * np.sin(r), x * np.sin(r) + y * np.cos(r)] + e["center"]
    from scipy.interpolate import BSpline
    k, d = np.asarray(e["knots"], float), e["degree"]
    return BSpline(k, np.asarray(e["poles"], float), d)(np.linspace(k[d], k[-d - 1], n))


if __name__ == "__main__":
    print(build(HERE / "main_figure.pdf"))
    print(build_data(HERE / "data_figure.pdf"))
