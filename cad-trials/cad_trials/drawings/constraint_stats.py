"""Statistics and a visual review sheet for the constraint labels of an export.

    python -m cad_trials.drawings.constraint_stats <out> [--sheet 12] [--seed 0] [--solver 20]

Prints label counts by type, class, basis and view type, plus what was not labelled (accidental,
unverified), and writes <out>/constraints_sheet.png: random drawings with their labels drawn on top
(blue = intent, orange = visibility, purple = silhouette). With --solver N it also checks the labels
with the solver: every label's residual on the exact geometry, and for N random drawings whether the
solver restores all constraints after perturbing every parameter.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .writers import sample_edge

COLORS = {"intent": "#1f5fa8", "visibility": "#d9822b", "silhouette": "#7a3e9d"}


def collect(out: Path):
    rows = []
    for cpath in sorted(out.glob("*/*/view_*.constraints.json")):
        epath = cpath.with_name(cpath.name.replace(".constraints.json", ".json"))
        rows.append((cpath, epath))
    return rows


def stats(rows):
    by = defaultdict(Counter)
    acc, unv = Counter(), Counter()
    n_edges = Counter()
    per_drawing = []
    for cpath, epath in rows:
        c = json.loads(cpath.read_text())
        e = json.loads(epath.read_text())
        vt = c["view_type"]
        n_edges[vt] += len(e["edges"])
        per_drawing.append((vt, len(e["edges"]), len(c["constraints"])))
        for x in c["constraints"]:
            by["type"][x["type"]] += 1
            by["class"][(vt, x["class"])] += 1
            by["basis"][x["basis"]] += 1
            by["type_by_view"][(vt, x["type"])] += 1
        acc.update(c["accidental"])
        unv.update(c["unverified"])
    return by, acc, unv, n_edges, per_drawing


def report(rows):
    by, acc, unv, n_edges, per = stats(rows)
    total = sum(by["type"].values())
    print(f"drawings: {len(rows)}   edges: {dict(n_edges)}   constraints: {total}")
    for vt in ("orthographic", "oblique"):
        d = [p for p in per if p[0] == vt]
        if d:
            print(f"  {vt}: {len(d)} drawings, {np.mean([p[1] for p in d]):.1f} edges and "
                  f"{np.mean([p[2] for p in d]):.1f} constraints per drawing")
    print("by type (orthographic / oblique):")
    for t, n in by["type"].most_common():
        o, b = by["type_by_view"][("orthographic", t)], by["type_by_view"][("oblique", t)]
        print(f"  {t:17s} {n:7d}   ({o} / {b})   accidental {acc.get(t, 0)}   unverified {unv.get(t, 0)}")
    print("by class:", dict(by["class"]))
    print("by basis:", dict(by["basis"]))
    a, u = sum(acc.values()), sum(unv.values())
    print(f"not labelled: accidental {a} ({a / max(1, total + a + u):.1%}), unverified {u}")


def sheet(rows, path: Path, n: int = 12, seed: int = 0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = random.Random(seed).sample(rows, min(n, len(rows)))
    cols = 4
    fig, axes = plt.subplots((len(pick) + cols - 1) // cols, cols, figsize=(4 * cols, 4 * ((len(pick) + cols - 1) // cols)))
    for ax, (cpath, epath) in zip(np.ravel(axes), pick):
        e = json.loads(epath.read_text())["edges"]
        c = json.loads(cpath.read_text())
        pts = {}
        for i, x in enumerate(e):
            p = sample_edge(x["type"], x, 80)
            pts[i] = p
            ax.plot(p[:, 0], p[:, 1], color="#bbbbbb", lw=0.8)
        for x in c["constraints"]:
            col = COLORS[x["basis"]]
            (i, si), *rest = x["refs"]
            t = x["type"]
            if t in ("coincident", "point_on", "midpoint"):
                q = _sub_point(e[i], pts[i], si)
                ax.plot(*q, "o", ms=2.5, color=col, mfc=col if t == "coincident" else "white")
            elif t in ("parallel", "equal_length", "collinear", "perpendicular", "vertical", "horizontal"):
                m = pts[i].mean(0)
                ax.plot(*m, marker={"parallel": "|", "equal_length": "_", "collinear": "x",
                                    "perpendicular": "+", "vertical": "^", "horizontal": ">"}[t], ms=4, color=col)
            elif t in ("concentric", "equal", "same_orientation"):
                q = np.asarray(e[i]["center"])
                ax.plot(*q, marker={"concentric": "o", "equal": "s", "same_orientation": "D"}[t], ms=4,
                        mfc="none", color=col)
            elif t == "tangent":
                q = _sub_point(e[i], pts[i], si)
                ax.plot(*q, "v", ms=4, mfc="white", color=col)
        ax.set_title(f"{cpath.parent.name} {cpath.name.split('.')[0][5:]} · {len(c['constraints'])} labels",
                     fontsize=8)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    for ax in np.ravel(axes)[len(pick):]:
        ax.axis("off")
    fig.suptitle("labels: blue = intent, orange = visibility, purple = silhouette · "
                 "● coincident ○ point-on ▽ tangent | parallel – equal length ^ vertical > horizontal "
                 "□ equal ◇ same orientation", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _sub_point(edge, pts, sub):
    if sub == "start":
        return pts[0]
    if sub == "end":
        return pts[-1]
    if sub == "center" and "center" in edge:
        return np.asarray(edge["center"])
    return pts[len(pts) // 2]


def solver_check(rows, n=20, seed=0, sigma=0.005):
    from ..cadify.solver import LAYOUT, check, from_vec, solve, to_vec
    worst = Counter()
    bad = 0
    for cpath, epath in rows:
        e = json.loads(epath.read_text())["edges"]
        c = json.loads(cpath.read_text())["constraints"]
        r = check(e, c)
        for t, v in r.items():
            worst[t] = max(worst[t], v)
        bad += any(v > 2e-4 for v in r.values())  # labelling tolerances: 0.01° ≈ 1.7e-4, 1e-5, 1e-4 rel
    print(f"exact geometry: {bad} of {len(rows)} drawings have a label outside the labelling tolerances; "
          f"worst by type: { {t: f'{v:.1e}' for t, v in worst.most_common()} }")
    rng = np.random.default_rng(seed)
    pick = random.Random(seed).sample(rows, min(n, len(rows)))
    ok, moved, skipped = 0, [], 0
    for cpath, epath in pick:
        e = json.loads(epath.read_text())["edges"]
        c = json.loads(cpath.read_text())["constraints"]
        noisy = [from_vec(x, to_vec(x) + rng.normal(0, sigma, len(LAYOUT[x["type"]])))
                 if x["type"] in LAYOUT else x for x in e]
        _, rep_ = solve(noisy, c)
        ok += rep_["unsatisfied"] == 0
        moved.append(rep_["moved"])
        skipped += rep_["skipped"]
    print(f"perturbed (sigma {sigma}): solver restored all constraints in {ok} of {len(pick)} drawings; "
          f"max move median {np.median(moved):.3f}; constraints skipped (on B-splines): {skipped}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--sheet", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solver", type=int, default=0, help="also run the solver check on N drawings")
    a = ap.parse_args()
    out = Path(a.out)
    rows = collect(out)
    report(rows)
    if a.solver and rows:
        solver_check(rows, a.solver, a.seed)
    if a.sheet and rows:
        sheet(rows, out / "constraints_sheet.png", a.sheet, a.seed)
        print("sheet:", out / "constraints_sheet.png")


if __name__ == "__main__":
    main()
