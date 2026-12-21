"""Prepare the data files for the proposal's main figure (run once; make_main_figure.py reads them).

    PYTHONPATH=cad-trials .venv/bin/python proposal/figures/prepare_inputs.py

Writes into proposal/figures/src/:
  target_drawing.json  panel (c): a pillow block modelled by hand in cadquery to match the sketch in
                       sketch.png, projected with the thesis exporter from a camera matched to the
                       sketch (azimuth 316°, elevation 26°), plus the constraints that hold in that
                       drawing (parallel, concentric, tangent, coincident)
  abc_part3d.png       training strip: ABC part 00000035 rendered in 3D (its obl0 view direction)
  abc_clean.json       its exported clean drawing (obl0)
  abc_rough.png        the same drawing roughened by make_rough.py (doubled-strokes style)
sketch.png and vectorized.png are crops of cad-trials/envs/assets/fig_vectorization_example.png.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent / "src"
ABC_ID = "00000035"
CAMERA = (316.0, 26.0)  # azimuth, elevation (deg), matched to the sketch by eye

sys.path.insert(0, str(ROOT / "cad-trials"))
import cadquery as cq  # noqa: E402

from cad_trials.drawings.edges import cleanup, junctions  # noqa: E402
from cad_trials.drawings.export import export_part  # noqa: E402
from cad_trials.drawings.filters import load_part  # noqa: E402
from cad_trials.drawings.project import normalize, project  # noqa: E402
from cad_trials.drawings.views import _view, views_for  # noqa: E402
from cad_trials.drawings.writers import sample_edge  # noqa: E402


def pillow_block(ring=True, hole=False):
    """Pillow block in the proportions of the CADSketchNet sketch: base with counterbored slots,
    arched housing, bore, and a raised ring around the bore on the front face. ring=False, hole=True
    is the edited part of the figure's interaction row: ring erased, a small hole added on the front."""
    base = cq.Workplane("XY").box(2.0, 0.7, 0.15, centered=(True, True, False))
    for sx in (-1, 1):
        base = (base.faces(">Z").workplane(centerOption="CenterOfBoundBox").center(sx * 0.75, 0)
                .slot2D(0.34, 0.18).cutBlind(-0.05))
        base = (base.faces(">Z").workplane(centerOption="CenterOfBoundBox").center(sx * 0.75, 0)
                .slot2D(0.24, 0.09).cutThruAll())
    housing = (cq.Workplane("XZ").moveTo(-0.45, 0).lineTo(0.45, 0).lineTo(0.45, 0.75)
               .threePointArc((0, 1.2), (-0.45, 0.75)).close().extrude(0.275, both=True))
    body = base.union(housing)
    if ring:
        body = body.union(cq.Workplane("XZ", origin=(0, -0.275, 0.75)).circle(0.36).extrude(0.05))
    if hole:  # blind hole into the housing's front face, upper left of the bore
        body = body.cut(cq.Workplane("XZ", origin=(-0.3, -0.275, 0.42)).circle(0.07).extrude(-0.15))
    body = body.cut(cq.Workplane("XZ", origin=(0, 0.6, 0.75)).circle(0.22).extrude(1.2))
    return body.val().wrapped


def camera(az, el):
    a, e = math.radians(az), math.radians(el)
    cam = (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))
    return _view("sketch", tuple(-c for c in cam), az, el)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def constraints(edges, juncs, extent):
    """Constraints that survive a parallel projection: parallel lines, concentric curves, lines
    tangent to curves at a shared point, coincident endpoints. (Perpendicularity does not survive.)"""
    out = {"parallel": [], "concentric": [], "tangent": [], "coincident": []}
    lines = [(i, e) for i, e in enumerate(edges) if e.type == "line" and e.length > 0.06 * extent]
    groups = []
    for i, e in lines:
        d = np.subtract(e.params["p1"], e.params["p0"])
        ang = math.degrees(math.atan2(d[1], d[0])) % 180
        for g in groups:
            if min(abs(ang - g["ang"]), 180 - abs(ang - g["ang"])) < 0.5:
                g["edges"].append(i)
                break
        else:
            groups.append({"ang": ang, "edges": [i]})
    groups = [g for g in groups if len(g["edges"]) >= 2]
    groups.sort(key=lambda g: -sum(edges[i].length for i in g["edges"]))
    out["parallel"] = [g["edges"] for g in groups[:3]]

    curves = [(i, e) for i, e in enumerate(edges) if e.type in ("circle", "arc", "ellipse", "ellipse_arc")]
    seen = set()
    for i, e in curves:
        if i in seen:
            continue
        grp = [j for j, f in curves if np.linalg.norm(np.subtract(e.params["center"], f.params["center"])) < 1e-3]
        if len(grp) >= 2:
            seen.update(grp)
            out["concentric"].append({"center": list(e.params["center"]), "edges": grp})

    for j in juncs:
        if j["type"] != "corner":
            continue
        if all(edges[i].length > 0.05 * extent for i in j["edges"]):  # skip tiny slot features
            out["coincident"].append(j["point"])
        p = np.array(j["point"])
        kinds = {i: edges[i] for i in j["edges"]}
        for a, ea in kinds.items():
            for b, eb in kinds.items():
                # only major curves, so small features (slot ends) don't crowd the figure
                if ea.type == "line" and eb.type != "line" and eb.length > 0.25 * extent:
                    da = _unit(np.subtract(ea.params["p1"], ea.params["p0"]))
                    pts = eb.points
                    k = int(np.argmin(np.linalg.norm(pts - p, axis=1)))
                    k2 = min(k + 1, len(pts) - 1) if k < len(pts) - 1 else k - 1
                    db = _unit(pts[k2] - pts[k])
                    if abs(da[0] * db[1] - da[1] * db[0]) < math.sin(math.radians(2)):
                        out["tangent"].append(j["point"])
    return out


def drawing_doc(shape):
    edges = cleanup(project(shape, camera(*CAMERA)))
    juncs = junctions(edges)
    pts = np.vstack([e.points for e in edges])
    extent = float(np.ptp(pts, axis=0).max())
    return {"camera": {"azimuth_deg": CAMERA[0], "elevation_deg": CAMERA[1]},
            "edges": [{"type": e.type, "kind": e.kind, "params": e.params,
                       "points": sample_edge(e.type, e.params, 120).tolist()} for e in edges],
            "constraints": constraints(edges, juncs, extent)}


def _same(a, b, tol=2e-3):
    """Two sampled edges trace the same curve (symmetric Hausdorff distance under tol)."""
    a, b = np.asarray(a), np.asarray(b)
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return max(d.min(1).max(), d.min(0).max()) < tol


def edited_drawing(before):
    """The interaction example: panel (c)'s part with the ring erased and a hole added, seen from the
    same camera. Neither change alters the bounding box, so both parts share one normalization frame.
    Each edge is marked kept (same curve in both drawings), new (only after) or erased (only before)."""
    after = drawing_doc(normalize(pillow_block(ring=False, hole=True)))
    for e in after["edges"]:
        e["status"] = "kept" if any(_same(e["points"], f["points"]) for f in before["edges"]) else "new"
    after["erased"] = [f for f in before["edges"]
                       if not any(_same(f["points"], e["points"]) for e in after["edges"])]
    (SRC / "edited_drawing.json").write_text(json.dumps(after))
    n = sum(e["status"] == "new" for e in after["edges"])
    print(f"edited: {len(after['edges'])} edges ({n} new), {len(after['erased'])} erased")


def target_drawing():
    doc = drawing_doc(normalize(pillow_block()))
    edges = doc["edges"]
    (SRC / "target_drawing.json").write_text(json.dumps(doc))
    c = doc["constraints"]
    print(f"target: {len(edges)} edges; parallel groups {[len(g) for g in c['parallel']]}, "
          f"concentric {len(c['concentric'])}, tangent {len(c['tangent'])}, coincident {len(c['coincident'])}")
    return doc


def render_part(shape, view, path, size=900):
    """Flat-shaded orthographic render of a solid, seen along view.dir (back faces culled)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    verts, tris = cq.Shape.cast(shape).tessellate(0.002, 0.2)
    v = np.array([[p.x, p.y, p.z] for p in verts])
    t = np.array(tris)
    d, up = np.array(view.dir), np.array(view.up)
    right = np.cross(up, -d)
    tri = v[t]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    keep = nrm @ d < 0
    tri, nrm = tri[keep], nrm[keep]
    order = np.argsort(-(tri.mean(1) @ d))  # far first
    tri, nrm = tri[order], nrm[order]
    xy = np.stack([tri @ right, -(tri @ up)], axis=-1)
    light = _unit(np.array([0.3, -0.5, 0.8]))
    shade = 0.55 + 0.45 * np.clip(nrm @ light, 0, 1)
    col = np.clip(np.array([0.80, 0.84, 0.90])[None] * shade[:, None], 0, 1)
    fig, ax = plt.subplots(figsize=(size / 100, size / 100), dpi=100)
    ax.add_collection(PolyCollection(xy, facecolors=col, edgecolors=col, linewidths=0.2))
    ax.autoscale(); ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def training_strip():
    step = next((ROOT / "data" / "abc" / "step_0000" / ABC_ID).glob("*.step"))
    shape, _ = load_part(step)
    obl0 = views_for(ABC_ID)[3]
    render_part(normalize(shape), obl0, SRC / "abc_part3d.png")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        status, _, _ = export_part(step, tmp / "drawings", "abc", set())
        assert status == "ok", status
        part = tmp / "drawings" / "abc" / ABC_ID
        (SRC / "abc_clean.json").write_text((part / "view_obl0.json").read_text())
        src = tmp / "svg_in" / "abc" / ABC_ID
        src.mkdir(parents=True)
        (src / "view_obl0.svg").write_text((part / "view_obl0.svg").read_text())
        subprocess.run([sys.executable, str(ROOT / "cad-trials" / "synthetic" / "make_rough.py"),
                        str(tmp / "svg_in"), str(tmp / "rough")], check=True, capture_output=True)
        im = Image.open(next((tmp / "rough" / "png" / "05").glob("*.png"))).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        box = bg.convert("L").point(lambda x: 255 if x < 250 else 0).getbbox()
        bg.crop((box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8)).convert("RGB").save(SRC / "abc_rough.png")
    print("training strip inputs written")


if __name__ == "__main__":
    SRC.mkdir(exist_ok=True)
    edited_drawing(target_drawing())
    training_strip()
