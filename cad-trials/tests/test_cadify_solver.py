import numpy as np
import pytest

cq = pytest.importorskip("cadquery")

from cad_trials.cadify.solver import LAYOUT, check, solve, to_vec  # noqa: E402
from cad_trials.drawings.constraints import label  # noqa: E402
from cad_trials.drawings.edges import cleanup, junctions  # noqa: E402
from cad_trials.drawings.link3d import link  # noqa: E402
from cad_trials.drawings.project import normalize, project  # noqa: E402
from cad_trials.drawings.views import views_for  # noqa: E402

V = {v.name: v for v in views_for("test-part")}
PARTS = {
    "box": lambda: cq.Workplane().box(1, 0.6, 0.4),
    "cyl": lambda: cq.Workplane().cylinder(1.0, 0.3),
    "plate": lambda: cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3),
    "slot": lambda: cq.Workplane().box(1, 0.6, 0.2).faces(">Z").workplane().slot2D(0.5, 0.2).cutBlind(-0.1),
}


def drawing(part, view):
    s = normalize(PARTS[part]().val().wrapped)
    edges = cleanup(project(s, V[view]))
    out = label(edges, junctions(edges), link(edges, s, V[view]))
    dicts = [{"type": e.type, "kind": e.kind, **e.params} for e in edges]
    return dicts, out["constraints"]


@pytest.mark.parametrize("part", sorted(PARTS))
@pytest.mark.parametrize("view", ["obl0", "front", "top"])
def test_labels_hold_on_exact_geometry(part, view):
    edges, cons = drawing(part, view)
    worst = check(edges, cons)
    assert all(r < 1e-6 for r in worst.values()), worst


@pytest.mark.parametrize("part", sorted(PARTS))
def test_solver_restores_constraints_after_perturbation(part):
    edges, cons = drawing(part, "obl0")
    rng = np.random.default_rng(0)
    noisy = []
    for e in edges:
        if e["type"] not in LAYOUT:
            noisy.append(e)
            continue
        x = to_vec(e)
        x = x + rng.normal(0, 0.005, len(x))
        from cad_trials.cadify.solver import from_vec
        noisy.append(from_vec(e, x))
    solved, rep = solve(noisy, cons)
    assert rep["unsatisfied"] == 0, rep
    assert rep["moved"] < 0.05, rep  # the fix is a small adjustment, not a different drawing
