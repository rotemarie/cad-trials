"""The 5 views drawn for every part: front, top, right and two seeded oblique views."""
import math
import random
import zlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class View:
    name: str
    dir: tuple  # unit vector from the camera toward the part
    up: tuple  # unit vector pointing up in the drawing
    azimuth_deg: float
    elevation_deg: float


def _up_for(d):
    z = np.array([0.0, 0.0, 1.0])
    u = z - np.dot(z, d) * d
    if np.linalg.norm(u) < 1e-9:  # looking straight down: +Y is up
        u = np.array([0.0, 1.0, 0.0])
    return u / np.linalg.norm(u)


def _view(name, d, az, el):
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    return View(name, tuple(d.tolist()), tuple(_up_for(d).tolist()), float(az), float(el))


def views_for(part_id: str) -> list:
    """[front, top, right, obl0, obl1]; the oblique views depend only on part_id."""
    rng = random.Random(zlib.crc32(part_id.encode()))
    out = [
        _view("front", (0, 1, 0), 270, 0),
        _view("top", (0, 0, -1), 0, 90),
        _view("right", (-1, 0, 0), 0, 0),
    ]
    for k, q in enumerate(rng.sample(range(4), 2)):
        az = rng.uniform(q * 90 + 15, q * 90 + 75)  # keep away from quadrant borders, so 3 faces show
        el = rng.uniform(20, 40)
        a, e = math.radians(az), math.radians(el)
        cam = (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))
        out.append(_view(f"obl{k}", tuple(-c for c in cam), az, el))
    return out
