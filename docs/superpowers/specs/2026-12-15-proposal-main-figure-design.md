# Proposal main figure — design (short)

Date: 2026-12-15. Status: approved by Rotem in conversation (2D only; the 3D variant is dropped).

**Intent.** A teaser figure (a paper's "Figure 1") for `proposal/proposal.tex` that shows at a glance
what the thesis does: a real freehand sketch of a mechanical part becomes an editable 2D CAD
drawing, through vectorization (existing method) and cadification (this thesis).

**Approaches.** (A, chosen) a real CADSketchNet sketch, its real Deep Sketch Vectorization output,
and a hand-constructed target CAD drawing for the same sketch, labeled as the intended output;
plus a strip showing how training pairs are made. (B, rejected) a fully real synthetic example
(ABC rough sketch → exact exported primitives): every pixel real, but the input is not a human
sketch, which undersells the real-sketch focus. Build tool: a matplotlib script producing a vector
PDF (chosen) rather than TikZ, because the target panel fits ellipses and arcs to the sketch's
coordinates.

**Design.**
- Top row, three panels: (a) freehand sketch (CADSketchNet pillow block); (b) vectorized strokes,
  with unconnected stroke ends marked; (c) editable 2D CAD drawing: lines, arcs and ellipses colored
  by type, with constraint marks (parallel, perpendicular, tangent, concentric). Stage labels under
  the arrows: "Stage 1: vectorization (existing)" and "Stage 2: cadification (this thesis)".
- Bottom strip: training pairs: ABC part 00000035 rendered in 3D → its exported clean drawing with
  exact primitives → its roughened sketch (all from the 2026-12-14 pilot).
- Caption states that (c) is the intended output, constructed by hand for this sketch.
- Placement: Figure 1 at the start of Background, referenced from the abstract; the existing TikZ
  pipeline diagram stays in Methodology.
- Files: `proposal/figures/make_main_figure.py` → `proposal/figures/main_figure.pdf`; image inputs
  copied to `proposal/figures/src/`.

**Constraints.** Full text width (6.5 in, article, 1 in margins); legible at print size; grayscale-
safe (constraint marks distinguishable by shape, not only color).

**My calls.** Panels (a) and (b) are cropped from `cad-trials/envs/assets/fig_vectorization_example.png`
(about 420 px per panel), replaceable by the full-resolution originals from the cluster later.
Unconnected stroke ends in (b) are marked from the vectorized image's own endpoints (detected on the
crop), not copied from another sketch's overlay.
