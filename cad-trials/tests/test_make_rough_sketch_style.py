"""Style 07 of make_rough.py: Lee et al. 2019-style sketching (length-scaled wobble, split strokes,
re-traces, lumpy closed loops) that still stays inside the training targets' distance band."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("svgpathtools")

spec = importlib.util.spec_from_file_location(
    "make_rough", Path(__file__).resolve().parents[1] / "synthetic" / "make_rough.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

BAND = 4.0  # px; training targets cover about 4.5 px around each clean line


def line(length, step=0.5):
    x = np.arange(0, length + step, step)
    return np.c_[x + 100, np.full_like(x, 200.0)]


def circle(r, step=0.5):
    n = int(2 * np.pi * r / step)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[300 + r * np.cos(t), 300 + r * np.sin(t)]


def off_line(polys, length):
    """Perpendicular distance from the line y=200, for points whose projection lies on the segment."""
    pts = np.vstack(polys)
    inside = (pts[:, 0] >= 100) & (pts[:, 0] <= 100 + length)
    return np.abs(pts[inside, 1] - 200)


def test_registered():
    assert 7 in mr.STYLES


def test_stays_inside_target_band():
    for seed in range(40):
        rng = np.random.default_rng(seed)
        assert off_line(mr.sketch_stroke(line(400), rng), 400).max() <= BAND
        polys = mr.sketch_stroke(circle(80), rng)
        d = np.abs(np.linalg.norm(np.vstack(polys) - 300, axis=1) - 80)
        assert d.max() <= BAND


def test_wobble_grows_with_length():
    def mean_dev(length):
        return np.mean([off_line(mr.sketch_stroke(line(length), np.random.default_rng(s)), length).max()
                        for s in range(60)])
    assert mean_dev(400) > 1.3 * mean_dev(40)


def test_long_strokes_split_short_ones_do_not():
    pieces_long = [len(mr.sketch_pieces(line(400), np.random.default_rng(s))) for s in range(60)]
    pieces_short = [len(mr.sketch_pieces(line(30), np.random.default_rng(s))) for s in range(60)]
    assert max(pieces_long) >= 2 and np.mean(pieces_long) > 1.3
    assert max(pieces_short) == 1


def test_some_strokes_are_retraced():
    counts = [len(mr.sketch_stroke(line(60), np.random.default_rng(s))) for s in range(60)]
    assert max(counts) >= 2 and min(counts) == 1


def test_split_pieces_cover_the_line():
    # pieces may overlap or leave small gaps, but never drop a long stretch of the line
    for seed in range(40):
        polys = mr.sketch_stroke(line(400), np.random.default_rng(seed))
        xs = np.sort(np.concatenate([p[:, 0] for p in polys]))
        inside = xs[(xs >= 100) & (xs <= 500)]
        assert np.diff(inside).max() < 8


def test_render_style7_deterministic():
    strokes = [line(300), circle(60)]
    a = mr.render(strokes, 768, 7, np.random.default_rng(1))
    b = mr.render(strokes, 768, 7, np.random.default_rng(1))
    assert a.shape == (768, 768, 4) and (a == b).all() and a[..., 3].max() > 100


def test_no_notches_where_points_repeat():
    # Polylines from SVG segments can repeat a point at segment joins; the wobble must stay smooth
    # there (the bug: a zero-length normal snapped the offset back to the clean curve -> notches).
    c = circle(80)
    c = np.insert(c, [100, 300, 500, 700], c[[100, 300, 500, 700]], axis=0)  # duplicated points
    for seed in range(20):
        polys = mr.sketch_stroke(c, np.random.default_rng(seed))
        r = np.linalg.norm(polys[0] - 300, axis=1) - 80
        assert np.abs(np.diff(r)).max() < 0.35, seed


def test_closed_loops_are_one_smooth_stroke():
    # a loop is drawn in one go: rotating its start and over/under-closing it must not make it
    # look open and get it split into independently offset pieces (which looked torn)
    for seed in range(40):
        polys = mr.sketch_stroke(circle(120), np.random.default_rng(seed))
        main = polys[0]
        assert mr._length(main) > 0.9 * 2 * np.pi * 120, seed
        r = np.linalg.norm(main - 300, axis=1) - 120
        assert np.abs(np.diff(r)).max() < 0.1, seed


def test_tiny_strokes_never_crash_any_style():
    # found on the cluster: style 07 under-closed a ~1 px loop down to < 2 points and crashed the
    # whole shard; every style must cope with tiny loops and 2-3 point strokes
    t = np.linspace(0, 2 * np.pi, 13)
    tiny_loop = np.c_[100 + np.cos(t), 100 + np.sin(t)]
    small_loop = circle(4)
    two_pts = np.array([[200.0, 200.0], [200.6, 200.3]])
    three_pts = np.array([[300.0, 300.0], [300.5, 300.2], [301.0, 300.1]])
    strokes = [tiny_loop, small_loop, two_pts, three_pts]
    for style in mr.STYLES:
        for seed in range(60):
            img = mr.render(strokes, 512, style, np.random.default_rng(seed))
            assert img.shape == (512, 512, 4), (style, seed)
