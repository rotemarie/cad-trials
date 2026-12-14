"""A PNG grid for visual QA: one row per random exported part, its 5 views side by side.

    python -m cad_trials.drawings.contact_sheet <out> --source abc [--n 50] [--seed 0]
"""
import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .writers import sample_edge  # noqa: E402

VIEWS = ["front", "top", "right", "obl0", "obl1"]


def contact_sheet(out, source: str, n: int = 50, seed: int = 0) -> Path:
    out = Path(out)
    parts = sorted(p for p in (out / source).iterdir() if p.is_dir() and not p.name.endswith(".tmp"))
    if not parts:
        raise ValueError(f"no exported parts in {out / source}")
    parts = random.Random(seed).sample(parts, min(n, len(parts)))
    fig, axes = plt.subplots(len(parts), len(VIEWS), figsize=(2 * len(VIEWS), 2 * len(parts)), squeeze=False)
    for row, part in zip(axes, parts):
        for ax, view in zip(row, VIEWS):
            doc = json.loads((part / f"view_{view}.json").read_text())
            for e in doc["edges"]:
                p = sample_edge(e["type"], e, 100)
                ax.plot(p[:, 0], p[:, 1], color="black" if e["kind"] == "sharp" else "tab:blue", lw=0.6)
            ax.set_aspect("equal")
            ax.invert_yaxis()  # drawings are y-down
            ax.axis("off")
        row[0].set_title(part.name, fontsize=7, loc="left")
    fig.tight_layout()
    path = out / f"contact_{source}.png"
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--source", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(contact_sheet(a.out, a.source, a.n, a.seed))


if __name__ == "__main__":
    main()
