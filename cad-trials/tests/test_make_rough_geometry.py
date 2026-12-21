"""make_rough.py --sketch-geometry: large-scale imprecision applied to the target and every style,
without breaking shared corners, T-junctions or lines that end on loops."""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("svgpathtools")

SCRIPT = Path(__file__).resolve().parents[1] / "synthetic" / "make_rough.py"
spec = importlib.util.spec_from_file_location("make_rough", SCRIPT)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def seg(a, b, step=0.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / step))
    return np.linspace(a, b, n)


def circle(c, r, step=0.5):
    n = int(2 * np.pi * r / step)
    t = np.linspace(0, 2 * np.pi, n)  # closed: last point repeats the first
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def dist_to(poly, p):
    a, b = poly[:-1], poly[1:]
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(a + t[:, None] * d - p, axis=1).min()


SCENE = [
    seg((100, 100), (500, 100)),          # 0: top edge
    seg((500, 100), (500, 400)),          # 1: shares a corner with 0
    seg((300, 100), (300, 300)),          # 2: T-junction, starts on the interior of 0
    circle((300, 500), 80),               # 3: a loop
    seg((380, 500), (650, 500)),          # 4: ends on the loop
    seg((100, 650), (650, 650)),          # 5: parallel to 6
    seg((100, 700), (650, 700)),          # 6
]


def run(seed):
    return mr.sketch_geometry([s.copy() for s in SCENE], np.random.default_rng(seed))


def test_shared_corner_stays_shared():
    for seed in range(30):
        out = run(seed)
        assert np.linalg.norm(out[0][-1] - out[1][0]) < 1e-6, seed


def test_t_junction_stays_on_the_edge():
    for seed in range(30):
        out = run(seed)
        assert dist_to(out[0], out[2][0]) < 0.5, seed


def test_line_ending_on_loop_stays_on_it():
    for seed in range(30):
        out = run(seed)
        assert dist_to(out[3], out[4][0]) < 0.5, seed


def test_loop_stays_closed():
    for seed in range(30):
        loop = run(seed)[3]
        assert np.linalg.norm(loop[0] - loop[-1]) < 1e-6, seed


def test_displacement_is_visible_but_bounded():
    pts = np.vstack(SCENE)
    size = np.ptp(pts, axis=0).max()
    moved = []
    for seed in range(30):
        d = np.linalg.norm(np.vstack(run(seed)) - pts, axis=1)
        moved.append(d.mean())
        assert d.max() <= 0.06 * size + 8, seed
    assert np.mean(moved) > 2.0


def test_parallel_lines_stop_being_parallel():
    def angle(p):
        v = p[-1] - p[0]
        return np.degrees(np.arctan2(v[1], v[0]))
    diffs = [abs(angle(o[5]) - angle(o[6])) for o in (run(s) for s in range(30))]
    assert np.median(diffs) > 0.2


def make_tree(root):
    p = root / "abc" / "a" / "view_obl0.svg"
    p.parent.mkdir(parents=True)
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg">'
                 '<path d="M 0 0 L 100 0" fill="none" stroke="black"/>'
                 '<path d="M 100 0 L 100 60" fill="none" stroke="black"/>'
                 '<path d="M 0 0 L 0 60 L 100 60" fill="none" stroke="black"/>'
                 '<path d="M 70 30 A 15 15 0 1 1 40 30 A 15 15 0 1 1 70 30" fill="none" stroke="black"/></svg>')


def cli(src, out, *extra):
    r = subprocess.run([sys.executable, str(SCRIPT), str(src), str(out), "--canvas", "256", *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def index(out):
    with open(out / "index_00.csv") as f:
        return list(csv.DictReader(f))


def test_cli_flag_changes_target_and_records_it(tmp_path):
    make_tree(tmp_path / "src")
    cli(tmp_path / "src", tmp_path / "plain")
    cli(tmp_path / "src", tmp_path / "geo", "--sketch-geometry")
    a = (tmp_path / "plain" / "svg" / "0000000.svg").read_text()
    b = (tmp_path / "geo" / "svg" / "0000000.svg").read_text()
    assert a != b
    plain, geo = index(tmp_path / "plain")[0], index(tmp_path / "geo")[0]
    assert plain["sketch_geometry"] == "0" and geo["sketch_geometry"] == "1"
    for row in (plain, geo):
        assert row["source"] == "abc/a/view_obl0.svg"
        assert float(row["scale"]) > 0 and row["offset_x"] and row["offset_y"]


def test_geometry_flag_leaves_style_noise_stream_alone(tmp_path):
    # the distortion draws from its own generator, so with the flag the per-style noise is the same
    make_tree(tmp_path / "src")
    cli(tmp_path / "src", tmp_path / "geo1", "--sketch-geometry")
    cli(tmp_path / "src", tmp_path / "geo2", "--sketch-geometry")
    for k in ("00", "07"):
        assert (tmp_path / "geo1" / "png" / k / "0000000.png").read_bytes() == \
               (tmp_path / "geo2" / "png" / k / "0000000.png").read_bytes()


def test_concentric_loops_never_cross():
    # a rim drawn as two close concentric ellipses must stay two non-crossing loops
    outer, inner = circle((400, 400), 150), circle((400, 400), 141)
    for seed in range(30):
        o, i = mr.sketch_geometry([outer.copy(), inner.copy()], np.random.default_rng(seed))
        gaps = [dist_to(o, p) for p in i[::10]]
        assert min(gaps) > 2.0, seed


def test_no_kink_where_lines_meet_a_loop():
    # pinning a loop where lines end on it must not bend it sharply there (seen on a cylinder's rim,
    # where both outline lines touch the same ellipse)
    loop = circle((400, 400), 150)
    a = np.array([550.0, 400.0])
    b = np.array([400 + 150 * np.cos(0.9), 400 + 150 * np.sin(0.9)])
    scene = [loop, seg(a, a + [200, 0]), seg(b, b + [200, 0])]
    for seed in range(30):
        out = mr.sketch_geometry([s.copy() for s in scene], np.random.default_rng(seed))[0][:-1]
        d = np.diff(out, axis=0)
        turn = np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
        assert turn.max() / np.median(turn) < 1.8, seed


def test_style7_small_loops_keep_their_shape():
    for seed in range(30):
        polys = mr.sketch_stroke(circle((300, 300), 15), np.random.default_rng(seed))
        r = np.linalg.norm(polys[0] - 300, axis=1)
        assert np.abs(r - 15).max() <= 0.15 * 15, seed


def test_small_hole_made_of_two_arcs_keeps_its_shape():
    # holes often come as two half-ellipse arcs meeting at two points; corner jitter sized to the
    # whole drawing pinched them into peanuts, so it must scale with the strokes at each corner
    t = np.linspace(0, np.pi, 100)
    top = np.c_[300 + 15 * np.cos(t), 300 - 15 * np.sin(t)]
    bottom = np.c_[300 + 15 * np.cos(t[::-1]), 300 + 15 * np.sin(t[::-1])]
    big = [seg((0, 0), (700, 0)), seg((700, 0), (700, 600)), seg((700, 600), (0, 600)), seg((0, 600), (0, 0))]
    for seed in range(30):
        out = mr.sketch_geometry([top.copy(), bottom.copy()] + [b.copy() for b in big], np.random.default_rng(seed))
        hole = np.vstack(out[:2])
        c = hole.mean(0)
        r = np.linalg.norm(hole - c, axis=1)
        assert (r.max() - r.min()) <= 0.4 * 15, seed
