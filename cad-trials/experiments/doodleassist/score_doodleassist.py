"""Score DoodleAssist outputs against their inputs and, for edits, against the exact geometry.

    python cad-trials/experiments/doodleassist/score_doodleassist.py oneshot <out_dir>
    python cad-trials/experiments/doodleassist/score_doodleassist.py edit <out_dir> <pairs_dir>

oneshot (per sample, vs <name>_input.png):
  recall    share of drawn ink within TOL px of generated ink (lines kept)
  precision share of generated ink within TOL px of drawn ink (nothing invented)
  --thin     compare 1 px centrelines instead of all ink (so bolder lines aren't counted as invented)
edit (per sample):
  changed_outside  share of pixels outside the regenerated region whose gray level changed by > 64
                   between step 1 and step 2 (0 = untouched, as DoodleAssist intends)
  feature_err      mean distance (px) from the true added edges to the nearest generated ink inside
                   the region (how well the new feature follows the exact geometry)
  feature_recall   share of the true added edges within TOL px of generated ink
Writes <out_dir>/scores_<mode>.csv and prints the means.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TOL = 4.0  # px at 512


def ink(path_or_img, thr=128):
    a = np.asarray(Image.open(path_or_img).convert("L")) if not isinstance(path_or_img, np.ndarray) else path_or_img
    return a < thr


def thin(mask):
    """Zhang-Suen thinning to 1 px centrelines, so line weight doesn't count as invented ink."""
    m = mask.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(m, 1)
            n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            b = sum(n)
            a = sum((n[k] == 0) & (n[(k + 1) % 8] == 1) for k in range(8))
            if step == 0:
                c = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                c = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            kill = (m == 1) & (b >= 2) & (b <= 6) & (a == 1) & c
            if kill.any():
                m[kill] = 0
                changed = True
        if not changed:
            return m.astype(bool)


def dist_to(mask):
    """Distance (px) from every pixel to the nearest True pixel of mask."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def share_within(src, ref, tol=TOL):
    if not src.any():
        return float("nan")
    return float((dist_to(ref)[src] <= tol).mean())


def true_feature_pixels(pair_json, shape):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cad_trials.drawings.writers import sample_edge
    d = json.loads(Path(pair_json).read_text())
    s, ox, oy = d["transform"]
    pts = np.vstack([sample_edge(d["edges"][i]["type"], d["edges"][i], 400) * s + (ox, oy) for i in d["added"]])
    pts = np.round(pts).astype(int)
    keep = (pts[:, 0] >= 0) & (pts[:, 0] < shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < shape[0])
    return pts[keep]


def score_oneshot(out: Path, thinned=False):
    rows = []
    for inp in sorted(out.glob("*_input.png")):
        name = inp.stem[:-6]
        drawn = ink(inp)
        drawn = thin(drawn) if thinned else drawn
        for g in sorted(out.glob(f"{name}_s*.png")):
            gen = thin(ink(g)) if thinned else ink(g)
            rows.append({"name": name, "sample": g.stem.split("_")[-1],
                         "recall": share_within(drawn, gen), "precision": share_within(gen, drawn)})
    return rows


def score_edit(out: Path, pairs: Path):
    rows = []
    for m in sorted(out.glob("*_mask.png")):
        name = m.stem[:-5]
        region = np.asarray(Image.open(m).convert("L")) > 127
        true_px = true_feature_pixels(pairs / f"{name}.json", region.shape)
        for s1 in sorted(out.glob(f"{name}_step1_s*.png")):
            k = s1.stem.split("_")[-1]
            a = np.asarray(Image.open(s1).convert("L")).astype(int)
            b = np.asarray(Image.open(out / f"{name}_step2_{k}.png").convert("L")).astype(int)
            changed = (np.abs(a - b) > 64) & ~region
            gen_in = ink(b.astype(np.uint8)) & region
            d = dist_to(gen_in)[true_px[:, 1], true_px[:, 0]]
            rows.append({"name": name, "sample": k,
                         "changed_outside": float(changed.sum() / max(1, (~region).sum())),
                         "feature_err": float(np.mean(np.minimum(d, 50))),
                         "feature_recall": float((d <= TOL).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["oneshot", "edit"])
    ap.add_argument("out")
    ap.add_argument("pairs", nargs="?")
    ap.add_argument("--thin", action="store_true", help="oneshot: compare 1 px centrelines")
    a = ap.parse_args()
    out = Path(a.out)
    rows = score_oneshot(out, a.thin) if a.mode == "oneshot" else score_edit(out, Path(a.pairs))
    if not rows:
        print("nothing to score")
        return
    with open(out / f"scores_{a.mode}{'_thin' if a.thin else ''}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k not in ("name", "sample")]
    print(f"{len(rows)} samples: " + ", ".join(f"{k} {np.nanmean([r[k] for r in rows]):.3f}" for k in keys))


if __name__ == "__main__":
    main()
