"""Edit tests for interactive generation, made from exported drawings with exact geometry.

    python cad-trials/experiments/doodleassist/make_edit_pairs.py <drawings_out> <pairs_dir> [--n 30]

For each chosen drawing, one feature is removed: all circles / arcs / ellipses sharing one center (a
hole, a boss, a rim), among groups that contain a full circle or ellipse at least 4% of the drawing. Both versions are drawn on the same 512 px canvas with the same transform:
<name>_a.png (without the feature) and <name>_b.png (with it), dark 2 px lines on white, like a clean
tablet sketch. <name>.json keeps the exact edges of _b, which edges were added, and the canvas
transform, so generated results can be scored against the true drawing.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cad_trials.drawings.writers import sample_edge

SIZE = 512
CURVES = ("circle", "arc", "ellipse", "ellipse_arc")


def features(edges):
    """Groups of curve edges sharing a center (rounded to 1e-4)."""
    groups = defaultdict(list)
    for i, e in enumerate(edges):
        if e["type"] in CURVES:
            groups[tuple(np.round(e["center"], 4))].append(i)
    return list(groups.values())


def render(edges, keep, tf, path, width=2):
    im = Image.new("L", (SIZE, SIZE), 255)
    d = ImageDraw.Draw(im)
    s, ox, oy = tf
    for i in keep:
        p = sample_edge(edges[i]["type"], edges[i], 120) * s + (ox, oy)
        d.line([tuple(q) for q in p], fill=30, width=width, joint="curve")
    im.convert("RGB").save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("drawings")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-edges", type=int, default=150, help="skip drawings busier than this")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cands = []
    for j in sorted(Path(a.drawings).glob("*/*/view_*.json")):
        if j.name.endswith(".constraints.json"):
            continue
        edges = json.loads(j.read_text())["edges"]
        if len(edges) > a.max_edges:
            continue
        ext = np.ptp(np.vstack([sample_edge(e["type"], e, 30) for e in edges]), axis=0).max()
        feats = [f for f in features(edges) if len(f) < len(edges) // 2 and any(
            edges[i]["type"] in ("circle", "ellipse") and
            min(edges[i].get("radii", [edges[i].get("radius", 0)])) > 0.02 * ext for i in f)]
        if feats:
            cands.append((j, edges, feats))
    rng = random.Random(a.seed)
    rng.shuffle(cands)
    for j, edges, feats in cands[:a.n]:
        feat = rng.choice(feats)
        pts = np.vstack([sample_edge(e["type"], e, 60) for e in edges])
        lo, hi = pts.min(0), pts.max(0)
        s = SIZE * 0.88 / (hi - lo).max()
        tf = (s, (SIZE - (hi - lo)[0] * s) / 2 - lo[0] * s, (SIZE - (hi - lo)[1] * s) / 2 - lo[1] * s)
        name = f"{j.parent.parent.name}_{j.parent.name}_{j.stem[5:]}"
        rest = [i for i in range(len(edges)) if i not in feat]
        render(edges, rest, tf, out / f"{name}_a.png")
        render(edges, range(len(edges)), tf, out / f"{name}_b.png")
        (out / f"{name}.json").write_text(json.dumps(
            {"source": str(j), "added": feat, "transform": tf, "edges": edges}))
        print(name, f"{len(edges)} edges, adds {len(feat)}")


if __name__ == "__main__":
    main()
