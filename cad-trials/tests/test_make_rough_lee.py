"""Style 08: Lee et al. 2019's rule-based line augmentation, implemented as described in the paper
(quadratic Bezier strokes, Gaussian control-point noise with sigma = alpha * log(length), M_c pieces
and M_s re-draws, both Poisson(3)), with alpha rescaled to our 768 px canvas."""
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


def line(a, b, step=0.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / step)))


def arc(c, r, t0, t1, step=0.5):
    n = max(8, int(abs(t1 - t0) * r / step))
    t = np.linspace(t0, t1, n)
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def dist_to(poly, pts):
    a, b = poly[:-1], poly[1:]
    d = b - a
    out = []
    for p in pts:
        t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
        out.append(np.linalg.norm(a + t[:, None] * d - p, axis=1).min())
    return np.array(out)


def test_registered():
    assert 8 in mr.STYLES


def test_straight_line_is_one_quadratic_with_midpoint_control():
    q = mr.to_quadratics(line((0, 0), (200, 100)))
    assert len(q) == 1
    assert np.allclose(q[0][1], (100, 50), atol=1e-6)


def test_curves_are_fitted_by_quadratics_within_half_a_pixel():
    p = arc((300, 300), 120, 0.2, 4.5)
    curves = mr.to_quadratics(p)
    assert len(curves) > 1
    pts = np.vstack([mr.bezier2(c, 50) for c in curves])
    assert dist_to(p, pts).max() < 0.5 and dist_to(pts, p).max() < 0.5


def test_no_noise_reproduces_the_stroke():
    p = arc((300, 300), 120, 0.2, 4.5)
    for seed in range(5):
        polys = mr.lee_stroke(p, np.random.default_rng(seed), alpha=40, scale=0.0)
        pts = np.vstack(polys)
        assert dist_to(p, pts).max() < 0.5


def test_control_point_noise_follows_alpha_log_length():
    # sigma = scale * alpha * log(length); measured on the middle control point of a single piece
    rng = np.random.default_rng(0)
    c = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    moved = np.array([mr.perturb_quadratic(c, rng, alpha=40, scale=0.02)[1] - c[1] for _ in range(4000)])
    expected = 0.02 * 40 * np.log(200.0)
    assert abs(moved.std() - expected) / expected < 0.08


def test_pieces_and_redraws_are_poisson3_never_zero():
    rng = np.random.default_rng(1)
    mc = [mr.lee_counts(rng)[0] for _ in range(4000)]
    ms = [mr.lee_counts(rng)[1] for _ in range(4000)]
    for m in (mc, ms):
        assert min(m) >= 1
        assert 2.85 < np.mean(m) < 3.25  # E[max(1, Poisson(3))] = 3.05


def test_render_style8_deterministic():
    strokes = [line((100, 100), (600, 300)), arc((400, 500), 90, 0, 2 * np.pi)]
    a = mr.render(strokes, 768, 8, np.random.default_rng(3))
    b = mr.render(strokes, 768, 8, np.random.default_rng(3))
    assert a.shape == (768, 768, 4) and (a == b).all() and a[..., 3].max() > 100


def test_two_point_stroke_keeps_its_control_point_on_the_segment():
    # very short strokes arrive as just two points; the fit's weights are all zero there, and the
    # control point fell to the canvas origin, drawing a long curve out to the corner
    c = mr.to_quadratics(np.array([[300.0, 200.0], [300.8, 200.4]]))[0]
    assert np.allclose(c[1], (300.4, 200.2))
