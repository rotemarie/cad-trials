# Thesis encyclopedia

The single place to catch up on the thesis: the idea, the pieces, the data, the literature and the
vocabulary. Start here every session. Code-level runbooks stay next to the code and are linked from
these pages.

*Started 2026-12-15. Update the "Last updated" line of a page whenever you change it.*

## The project in one paragraph

**Freehand sketch of a mechanical part → editable 2D CAD drawing, interactively.** The input is a
hand-drawn sketch of a 3D part in any parallel view — usually 3/4 (real examples: CADSketchNet), also
front/top/side. Not strong perspective or multi-view sheets. The output is a set
of exact **primitives** (lines, arcs, circles, ellipses) plus the **constraints** between them
(these meet, these are parallel, this is tangent to that), so the drawing can be edited without losing
its intent. **Direction C (chosen 2026-12-21):** build the one-shot pipeline first, then make it
interactive and accumulative — the user keeps adding and erasing strokes, and the CAD drawing is
updated locally after each edit, with constraints carrying the consequences. Rotem Arie, advisor Andrei Sharf, Mechanical Engineering, Ben-Gurion University. The
formal statement is [`proposal/proposal.tex`](../proposal/proposal.tex).

```
raster sketch ──► 1. VECTORIZATION ──► clean vector strokes ──► 2. CADIFICATION ──► 2D CAD drawing
                  existing method,                              the thesis's own        │      ▲
                  released, 768 px                              contribution       user edit   │
                       ▲                                              ▲             (add/erase)│
                       │                                              │                 ▼      │
                       │                                              │      3. INTERACTIVE UPDATE
                       └──────── synthetic training pairs ────────────┘         local, constrained
                                 (3D CAD parts → exact 2D drawings → roughened; edits from recipes)
```

![Proposal Figure 1](assets/proposal_main_figure.png)
*The proposal's Figure 1 (updated 2026-12-21). (a) A real CADSketchNet sketch of a pillow block. (b)
The vectorizer's output: clean curves, no primitives, constraints or connectivity. (c) The intended
one-shot output, illustrated (not produced by any method yet): lines and ellipses linked by
constraints. (d)–(e) An interactive edit: erase the raised ring and sketch a hole; only the affected
primitives change. Bottom: how training pairs are made from 3D parts (projection → roughening). Source:
[`proposal/figures/make_main_figure.py`](../proposal/figures/make_main_figure.py).*

A 3D branch (sketch → 3D CAD model) may be added later. Earlier 3D attempts are archived in
[`archive/3d-pipeline/`](../archive/3d-pipeline/README.md).

## Research questions (from the proposal)

- **RQ1.** How well does deep vectorization recover the intended strokes of real mechanical
  sketches, and which of its errors matter for cadification? (Decided 2026-12-21: released model at
  768 px, no fine-tuning unless cadification's errors trace back to it.)
- **RQ2.** How should vectorized strokes of a parallel view (oblique or orthographic) become CAD
  primitives and constraints? Core constraints hold in every view; view-dependent ones (perpendicular,
  horizontal/vertical, equal length) only for faces seen straight on.
  Compared: geometric fitting, image-based baselines (Vitruvion; a DAVINCI reimplementation), a
  learned stroke-to-CAD model.
- **RQ3.** How can the CAD drawing be updated after each added or erased stroke so the change stays
  local, accepted geometry is kept, and constraints carry the edit's consequences?
- **RQ4.** How do we evaluate on real sketches that have no ground truth? Fidelity to the drawn
  strokes, validity, simplicity, a hand-annotated subset; for the interactive part also locality,
  preservation, per-step accuracy and a small user study.

The step-by-step plan is [work-plan.md](work-plan.md).

## Status board

| Piece | Status (2026-12-21) | Page |
|---|---|---|
| Vectorizer (Deep Sketch Vectorization) | **Done for now:** released model at 768 px, no fine-tuning (decided 2026-12-21). Baseline catalogue on 84 real sketches. | [pieces/vectorizer.md](pieces/vectorizer.md) |
| Synthetic rough-sketch generator (`make_rough.py`) | 9 styles incl. Lee et al. 2019 (style 08) and hand-drawn geometry (`--sketch-geometry`). Training set generated (2026-12-18): 19,750 drawings. | [pieces/vectorizer.md](pieces/vectorizer.md#fine-tuning-data-the-synthetic-rough-sketch-generator) |
| Drawing exporter (3D CAD → labelled 2D drawings) | Built. Pilot done: 11,232 parts × 5 views from ABC + DeepCAD. | [pieces/drawing-exporter.md](pieces/drawing-exporter.md) |
| [pieces/vocabulary.md](pieces/vocabulary.md) | **Cadification's output language:** primitives, core and view-dependent constraints, why each holds (`basis`), tolerances, file format (draft 2026-12-21) |
| One-shot cadification | Not started. Vocabulary drafted ([pieces/vocabulary.md](pieces/vocabulary.md)), under review. Next: exporter 3D link + constraint labeler, then the fitting baseline (work plan phases 2–3). | [work-plan.md](work-plan.md) |
| Interactive cadification | Not started (phases 7–9). Before/after edit diff (kept / new / erased primitives) works on the proposal figure's hand-modelled part; DeepCAD recipes are the planned source of edits. | [work-plan.md](work-plan.md) |
| Evaluation protocol | Planned in the proposal; nothing built (phase 4). | [work-plan.md](work-plan.md) |

## Pages

| Page | What it answers |
|---|---|
| [datasets.md](datasets.md) | What each dataset is, how they relate, sample images, what we did with each, and where the files are |
| [pieces/vectorizer.md](pieces/vectorizer.md) | The vectorization paper explained, our setup, the failure catalogue and its results, why we don't fine-tune, and the rough-sketch generator |
| [pieces/drawing-exporter.md](pieces/drawing-exporter.md) | How 3D parts become exact, labelled 2D drawings, what the labels are, and pilot results |
| [literature.md](literature.md) | Every paper we cite, explained plainly, and the role each plays for us |
| [work-plan.md](work-plan.md) | **The plan:** phases, steps, information to collect, risks |
| [deep-dives/](deep-dives/README.md) | **Learning the field:** concepts primer and detailed notes on the closest papers, in reading order |
| [proposals/three-directions.md](proposals/three-directions.md) | Andrei's interactive-diffusion draft vs. our sketch → 2D CAD vs. a combination; closest prior work (2026-12-21) |
| [file-types.md](file-types.md) | What each file format actually contains (PNG, SVG, STEP, STL, our JSON, …) and the 2D/3D representation vocabulary |

## Open questions for Andrei (2026-12-21)

1. Confirm direction C (one-shot first, then interactive). See
   [three directions](proposals/three-directions.md).
2. Target venue and timeline; does the thesis need the user study, or only a paper?
3. Vectorizer: we decided to use the released model at 768 px without fine-tuning (reasons on the
   [vectorizer page](pieces/vectorizer.md#decision-no-fine-tuning-for-now)). Any objection?
4. Image-based baselines: Vitruvion only (has code), or also reimplement DAVINCI?
5. Is the evaluation plan for real sketches convincing?

Earlier questions (December update): [`related_work/advisor_update_2026-12.md`](../related_work/advisor_update_2026-12.md).

## Where things live in the repo

| Path | Contents |
|---|---|
| `proposal/` | The research proposal (LaTeX) and its bibliography |
| `related_work/` | Advisor updates and summaries, LaTeX related-work drafts |
| `cad-trials/cad_trials/drawings/` | Drawing exporter code |
| `cad-trials/synthetic/` | Rough-sketch generator and the export runbook (`EXPORT.md`) |
| `cad-trials/catalogue/` | Vectorizer failure catalogue: scripts, metric tables |
| `cad-trials/envs/` | Environment setup notes (`probe-common`, `deep-sketch-vectorization`) and figures (`assets/`) |
| `cad-trials/slurm/` | Cluster job scripts for the exporter |
| `docs/superpowers/` | Design specs and implementation plans |
| `data/` (not in git) | Local downloads: ABC chunk 0000, DeepCAD JSON, contact sheets |
| `archive/` | Superseded work, kept for the record |

## How to keep this up to date

- New finding, result or decision → add it to the page it belongs to, with the date, and update the
  status board above if a piece changed state.
- New paper → [literature.md](literature.md): plain summary plus its role for us.
- New dataset or derived dataset → [datasets.md](datasets.md).
- New piece of the pipeline → a new file in `pieces/`, linked from the status board.
- New file format → [file-types.md](file-types.md).
- Superseded work → move it under `archive/` with a README saying what it was and why it stopped.
- Images go in `encyclopedia/assets/` (or reuse `cad-trials/envs/assets/`).
