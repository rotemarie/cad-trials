# Thesis: freehand sketch → editable 2D CAD, interactively

Direction C (chosen 2026-12-21): one-shot sketch → 2D CAD pipeline first, then interactive
accumulative cadification (add/erase strokes, the CAD drawing updates locally). Plan:
[`encyclopedia/work-plan.md`](encyclopedia/work-plan.md).

Start every session by reading [`encyclopedia/README.md`](encyclopedia/README.md): the plan, the status
board, and links to the pages on datasets, pipeline pieces, literature and file types.

- Add new results, decisions, datasets, papers and file formats to the matching encyclopedia page,
  with the date, and update the status board.
- Superseded work goes to `archive/` with a README saying what it was and why it stopped. Don't delete.
- `archive/3d-pipeline/` is earlier 3D work (Problem 1 probe, BrepGen/StrokeFusion, Drawing2CAD + GIFT).
  It is not the current plan; GIFT is not used.
- The proposal (`proposal/proposal.tex`) is the formal statement of the plan.
- Tests: `python -m pytest` from the repo root (`probe-common` env or `.venv`).
