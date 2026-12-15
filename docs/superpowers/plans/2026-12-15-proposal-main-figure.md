# Proposal Main Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Figure 1 for the proposal: freehand sketch → vectorized strokes → editable 2D CAD drawing, with a training-pair strip.

**Architecture:** One matplotlib script composes real image crops and a hand-constructed vector CAD drawing into `main_figure.pdf`; the proposal includes it with `\includegraphics`.

**Tech Stack:** Python 3.12 (`.venv`), matplotlib, Pillow, numpy; LaTeX (`latexmk`, graphicx).

**Spec:** `docs/superpowers/specs/2026-12-15-proposal-main-figure-design.md`

## Global Constraints

- Width 6.5 in (full text width); vector PDF; legible when printed.
- Constraint marks distinguishable by shape, not only color (grayscale-safe).
- Panel (c) captioned as the intended output, constructed by hand for this sketch.
- Inputs copied into `proposal/figures/src/`; script `proposal/figures/make_main_figure.py`; output `proposal/figures/main_figure.pdf`.

## Review Focus

1. Running the script from another folder: paths must resolve relative to the script, not the cwd. → test runs it from `tmp_path`.
2. Panel (c) primitives must sit on the sketch's geometry; checked by an overlay debug image (Task 2 Step 3), not by a test.
3. Fonts in the PDF must match the proposal's (serif); `rcParams` set to Computer Modern-like serif.

---

### Task 1: Inputs and figure script

**Files:**
- Create: `proposal/figures/src/` (sketch.png, vectorized.png cropped from `cad-trials/envs/assets/fig_vectorization_example.png`; pair_clean.png, pair_rough.png from the pilot make_rough output of ABC 00000035 obl0; part3d.png rendered from ABC 00000035's STEP with the exporter's normalize + a mesh render)
- Create: `proposal/figures/make_main_figure.py`
- Test: `proposal/figures/test_make_main_figure.py`

**Interfaces:**
- Produces: `build(out_pdf: Path) -> Path`; CLI `python proposal/figures/make_main_figure.py` writes `main_figure.pdf` next to the script.

- [ ] **Step 1: Write the failing test** `test_builds_pdf(tmp_path)`: `build(tmp_path/"f.pdf")` exists, starts with `%PDF`, and the run works with cwd = `tmp_path`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest proposal/figures -q` — expect FAIL (module missing).
- [ ] **Step 3: Implement** inputs + `build`: top row (a)(b)(c) with arrows and stage labels; panel (c) = lines/arcs/ellipses in drawing coordinates of the sketch crop, colored by type, constraint glyphs (‖ ⊥ tangent-dot concentric-rings); bottom strip with 3 images + arrows; legend for primitive types and constraints. Save an overlay of (c) on (a) to scratch for the visual check.
- [ ] **Step 4: Run** the test — PASS; look at the PDF rendered to PNG and the overlay; adjust primitives until they sit on the sketch.
- [ ] **Step 5: Commit** `git commit -m "feat(proposal): main figure script and inputs"`.

### Task 2: Include in the proposal

**Files:** Modify `proposal/proposal.tex` (preamble: `\usepackage{graphicx}`; Figure 1 at the start of Background; reference from the abstract).

- [ ] **Step 1:** Add the figure environment with caption and `\label{fig:main}`; abstract sentence ends "(Figure~\ref{fig:main})".
- [ ] **Step 2: Run** `cd proposal && latexmk -pdf -interaction=nonstopmode proposal.tex` — expect exit 0, no undefined references; view page 1–2 as PNG.
- [ ] **Step 3: Commit** `git commit -m "docs(proposal): add main figure"`.
