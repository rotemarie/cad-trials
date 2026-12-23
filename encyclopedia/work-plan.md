# Work plan

*Last updated: 2026-12-21 (scope: any parallel view). Direction C, chosen 2026-12-21: interactive accumulative cadification,
with the one-shot pipeline (B) built first. Formal statement: [`proposal/proposal.tex`](../proposal/proposal.tex).*

Phases run roughly in order; each lists its goal, the steps, what it produces, what information we
still need, and when it counts as done. Sizes are rough guesses for planning, not commitments.
Tick items here as they're done, and record results on the matching encyclopedia page.

```
0 Setup ─► 1 Vectorizer decision ─► 2 Data & vocabulary ─► 3 Fitting baseline ─► 4 Evaluation protocol
                                              │                   │                      │
                                              ▼                   ▼                      ▼
                                   7 Edit simulator ──► 8 Interactive update ◄── 6 Learned model ◄── 5 Image baselines
                                                                  │
                                                                  ▼
                                                        9 Prototype + user study ─► 10 Writing
```

The first end-to-end result is phase 3: real sketch → vectorized strokes → fitted CAD drawing.
Everything after it improves on that result or makes it interactive.

---

## Phase 0. Setup and alignment (days)

- [ ] Share [Three directions for the thesis](https://claude.ai/artifact/RaE5aN68BUHfFTXTfPBKhT) with
      Andrei and confirm direction C.
- [ ] Send him the updated proposal (`proposal/proposal.pdf`).
- [ ] Merge the `docs/encyclopedia-and-archive` branch into `main` and push.
- [ ] Ask Andrei: target venue and timeline (thesis deadline, paper deadline), and whether the
      interactive part needs a user study for the thesis or only for a paper.
- [ ] Get BGU's official proposal format and deadline; convert the LaTeX title block.
- [ ] Fix cluster storage: `/groups/asharf_group` was over quota, so outputs live in
      `/home/ariero/cad-trials`. Ask for quota or a scratch area before generating more data.

**Information to collect:** BGU proposal format and due date · target venue · cluster GPU and storage
quotas · whether a user study needs ethics approval at BGU.

## Phase 1. Vectorizer — closed 2026-12-21: released model at 768 px, no fine-tuning

See [pieces/vectorizer.md](pieces/vectorizer.md#decision-no-fine-tuning-for-now).

- [x] Baseline catalogue on 84 real CADSketchNet sketches; 768 px chosen.
- [x] Synthetic rough-sketch generator, two-level (sketched geometry + stroke noise), 9 styles.
- [x] First set of rough sketches: 19,750 drawings from 11,232 parts.
- [x] **Decision:** use the released model at 768 px. Its remaining errors (unconnected strokes,
      small junction gaps, the sketch's own imprecision) are what cadification handles anyway; the
      benefit of fine-tuning can't be measured until cadification exists; pen input in the
      interactive mode doesn't need vectorization.
- [ ] Tell Andrei (it answers his question 1 from the December update).

The rough sketches are now cadification's realistic input (phase 2). Fine-tuning moves to an
optional step after phase 3.

## Phase 2. Cadification data and vocabulary (2–3 weeks)

Goal: training and test data for cadification, in a representation that fits any parallel view:
oblique (3/4), isometric and orthographic (front/top/side). Out of scope: strong perspective,
multi-view sheets.

- [x] **Vocabulary drafted 2026-12-21:** [pieces/vocabulary.md](pieces/vocabulary.md) (primitives,
      core + view-dependent constraints, 3D-verified labels with a `basis`). Under review.
- [x] **Implemented 2026-12-21** (details on the vocabulary page): 3D link, labeler, export
      integration, statistics and review sheet, solver spike. Steps below are done unless open.
- [x] **Define the primitive set:** line, circular arc, circle, ellipse, elliptical arc; B-spline as a
      fallback. Write it down with parameterizations (one page in the encyclopedia).
- [x] **Define the constraint vocabulary in two parts.**
      - *Core* (holds in every parallel view): coincident (endpoint–endpoint, endpoint-on-curve),
        parallel, collinear, tangent, concentric, midpoint, equal length *of parallel segments*,
        "same-plane circles" (ellipses with the same shape and orientation).
      - *View-dependent* (holds only for faces seen straight on): perpendicular, horizontal/vertical,
        equal length in different directions, true circles, angles. All of them in orthographic views
        for faces parallel to the drawing; equal length along the three axes in isometric views;
        none in a general oblique view.
      See [concepts](deep-dives/concepts.md#what-survives-a-parallel-projection).
- [ ] **Decide how the model knows which view-dependent constraints apply** (labels carry
      `view_type` and `frontal`, so both options are possible): classify the view type
      (orthographic / isometric / oblique) per drawing, or decide per region whether a face is
      frontal. The exporter knows the camera and each face's normal, so both can be labelled.
- [x] **Constraint labeler:** compute these constraints from the exporter's edge JSON with
      tolerances in normalized units, view-dependent ones only where they truly hold in 3D (the
      exporter's camera and source faces tell us); unit tests on hand-built shapes (box, cylinder, plate with
      holes). Store as `view_<view>.constraints.json` next to each drawing.
- [ ] **Link rough sketches back to exact labels:** `make_rough.py`'s index CSV already records the
      canvas transform and distortion seed; write the loader that returns (rough PNG, vectorized
      strokes, exact primitives, constraints) for one training sample.
- [ ] **Run the released vectorizer (768 px) on the synthetic rough sketches** (train/val/test
      splits, oblique **and** orthographic views) so cadification trains on realistic stroke input
      with the vectorizer's real errors, not on clean SVG.
- [ ] Compare the vectorizer's errors on synthetic rough sketches with the real-sketch catalogue
      (junction gaps, tangles): this measures the synthetic-to-real gap.
- [ ] **Statistics:** primitives and constraints per drawing, by type and source (ABC vs DeepCAD).
      Local sample done 2026-12-21 (115 drawings; see the vocabulary page); full numbers after the
      cluster re-export. Tool: `python -m cad_trials.drawings.constraint_stats <out> --solver 25`.
- [x] **Choose a constraint solver** — our own least-squares solver (`cad_trials/cadify/solver.py`)
      works for the whole vocabulary including ellipses; FreeCAD as a cross-check later. that handles ellipses. Candidates: FreeCAD's sketcher solver
      (planegcs; supports ellipses and elliptical arcs), SolveSpace (python-solvespace; check ellipse
      support), Onshape's API (what Vitruvion used; network-bound). Try the simplest end to end on
      one drawing.

**Information to collect:** **how many CADSketchNet sketches are orthographic** (front/top/side)
vs. oblique — decides whether we must collect real orthographic sketches for testing · solver
ellipse support and Python usability · licence terms of
SketchGraphs (if used for pretraining) · how many exported drawings exceed what a model can take
(edge-count distribution). **Done when:** a training triple loader exists and constraint labels are
checked by eye on 20 drawings.

## Phase 3. One-shot baseline 1: geometric fitting (3–4 weeks) — first end-to-end result

Goal: real sketch → constrained 2D CAD drawing, with no learning beyond the vectorizer.

- [ ] **Stroke graph:** cluster endpoints and find T-junctions on the vectorizer's output (it
      returns unconnected strokes; the catalogue's failure 1).
- [ ] **Segmentation:** split strokes at corners (curvature peaks, as ShipShape does with RDP).
- [ ] **Primitive fitting:** least-squares line, circle and ellipse fits; choose by fit error with a
      complexity penalty (e.g. Fréchet distance, as in ShipShape); merge collinear and co-elliptical
      pieces.
- [ ] **Rule-based constraint inference:** tests with tolerances for each constraint in the
      vocabulary, as in interactive beautification (see
      [deep-dives/interactive-beautification.md](deep-dives/interactive-beautification.md)).
- [ ] **Solve** with the chosen solver; report unsatisfiable constraint sets.
- [ ] **Run** on the synthetic test split (ground truth known) and on the 84 real sketches.

**Produces:** the baseline every later method is compared against; the first figure of real results.
**Done when:** numbers on synthetic test and real sketches exist (phase 4 metrics).

**Optional after phase 3: vectorizer fine-tuning.** Only if the error analysis traces cadification's
failures mainly to vectorization. Everything is ready: compute the repo's targets
(`junction_detection.py` → `keypt/`, `ndc_tools.py` → `gt/*.npz`), fine-tune stage S3 from the released
weights at 768 px (one timeboxed run), and judge it by the change in **cadification** results, not
only junction gaps.

## Phase 4. Evaluation protocol (RQ4) — start alongside phase 3 (2 weeks)

- [ ] **Synthetic metrics:** primitive precision/recall after Hungarian matching with a tolerance;
      constraint precision/recall (a constraint counts only if its primitives matched, as DAVINCI's
      CF1); Chamfer distance between drawings.
- [ ] **Real-sketch metrics:** fidelity (distance from rendered CAD drawing to the drawn ink,
      both directions), validity (connected drawing, satisfiable constraints), simplicity (primitive
      count vs. a manual count).
- [ ] **Annotation protocol:** for 20–30 real sketches, record the intended primitives (count by
      type) and the obvious constraints; for 5–10, draw the full intended CAD drawing by hand.
      Decide the tool (Inkscape / a small labeling script).
- [ ] Check the real-sketch metrics agree with the annotations (rank correlation).

**Done when:** one script evaluates any method on both sets and writes a table.

## Phase 5. One-shot baseline 2: image-based models (2–3 weeks, timeboxed)

Goal: test whether working from vector strokes beats working from the raster image (RQ2).

- [ ] **Vitruvion** (only method with released code, <https://github.com/PrincetonLIPS/vitruvion>;
      **its pretrained weights are gone** since 2024 — 404, GitHub issues #8/#9/#11 unanswered — so it
      must be retrained, from SketchGraphs (still downloadable, 6 GB) or directly on our data; or ask
      the authors for the weights): set up, run the released model on our raster
      sketches as-is (expected to fail on oblique views: no ellipses; should do better on
      orthographic ones, its native setting), then retrain on our synthetic drawings with ellipse
      added to its primitive set. Report oblique and orthographic results separately.
- [ ] **DAVINCI** (no code): decide with Andrei whether a reimplementation is worth it. If yes,
      reimplement its joint primitive/constraint head on our data; its architecture is fully
      described (see [deep-dives/davinci-picasso.md](deep-dives/davinci-picasso.md)).
- [ ] Not planned: PICASSO, PHT-CAD, Wang et al. 2024 (no code; flat profiles). Cite their numbers.

- [ ] **DoodleAssist comparison** (side experiment, 2026-12-23): ready to run on the cluster —
      `cad-trials/envs/doodleassist.md` (setup), `cad-trials/slurm/doodleassist.sbatch`. One-shot on
      the 84 CADSketchNet sketches; edit sessions on 30 pairs from exported drawings (a hole or boss
      added, exact geometry known); scored by `score_doodleassist.py` (ink kept / invented; change
      outside the edited region; distance of the new feature to its true geometry).
- [ ] Vitruvion weights: email sent to the authors? (rpa@princeton.edu, cc aseff@princeton.edu,
      wz2247@nyu.edu; 2026-12-23)

**Information to collect:** Vitruvion repo state and licence; CPTSketchGraphs licence and size.

## Phase 6. One-shot method 3: learned stroke-to-CAD model (6–8 weeks)

Goal: the thesis's own one-shot model.

- [ ] Design: input = vectorized strokes (sampled points per stroke); output = a set of primitives
      (type + parameters, set prediction with Hungarian matching, as DAVINCI/PICASSO) plus an
      adjacency list (which primitives meet, as CLR-Wire) plus constraints (pair head over primitive
      embeddings, as DAVINCI). Train constraint parts on noisy primitives (Vitruvion's lesson).
- [ ] Optional: pretrain on SketchGraphs flat profiles (≈ orthographic faces), fine-tune on our
      oblique and orthographic drawings.
- [ ] Optional: rendering self-supervision on unlabelled real sketches (PICASSO's idea) to narrow
      the synthetic-to-real gap.
- [ ] Optional: constraint-preserving augmentation (DAVINCI's CPT) on DeepCAD recipes: perturb a
      parameter, rebuild, re-project.
- [ ] Compare with phases 3 and 5.

## Phase 7. Edit simulator for interactive data (3 weeks)

Goal: training and test sessions for the interactive update.

- [ ] **Additive sessions:** reveal a drawing's edges in a plausible order (outline first, then
      features; Free2CAD's coarse-to-fine finding) as stroke-by-stroke additions.
- [ ] **Feature edits from DeepCAD recipes:** drop the last k operations of a construction
      sequence, build and project before/after with the existing `deepcad_step.py` and exporter, and
      diff the edge lists (kept / added / removed / moved), as done for the proposal's figure.
- [ ] **Erasures:** the same pairs reversed.
- [ ] Roughen the strokes of each edit with `make_rough.py` styles.

**Information to collect:** how many DeepCAD recipes have ≥ 2 operations with visible effect.

## Phase 8. Interactive update method (RQ3) (6–8 weeks)

- [ ] State model: strokes (with ids), primitives, constraints, stroke→primitive map, accepted flags.
- [ ] Locate → re-infer locally (current drawing as context, as Sketch2CAD) → propagate through
      constraints and the solver; candidate suggestions when ambiguous (Igarashi, ShipShape).
- [ ] Rule-based version first (phase 3's fitting applied per edit), then the learned model (phase 6)
      with context.
- [ ] Metrics on simulated sessions: locality, preservation, accuracy after each step, update time
      (target: interactive, < ~200 ms per edit).

## Phase 9. Prototype and user study (4–6 weeks)

- [ ] A drawing prototype on a tablet (pen strokes are already vectors).
- [ ] Small study (5–10 participants, as in Sketch2CAD / Free2CAD / ShipShape): draw and edit 2–3
      parts; measure time, number of corrections, satisfaction; compare with the one-shot mode.

**Information to collect:** tablet hardware; ethics approval requirement and lead time.

## Phase 10. Writing (continuous)

- [ ] Keep the encyclopedia current after every phase.
- [ ] Paper draft after phase 6 (one-shot) and after phase 9 (interactive), depending on the venue.
- [ ] Thesis chapters follow the proposal's structure.

---

## Master list: information to collect

| What | Why | Where / who |
|---|---|---|
| BGU proposal format and deadline | Submit the proposal | Department |
| Target venue and timeline | Scope and order of phases | Andrei |
| Cluster GPU and storage quotas | Phases 1, 2, 6 | Cluster admins |
| Constraint solver with ellipse support | Phases 2, 3, 8 | FreeCAD planegcs / SolveSpace docs; try both |
| Vitruvion code and licence | Phase 5 | github.com/PrincetonLIPS/vitruvion |
| SketchGraphs / CPTSketchGraphs licences and formats | Optional pretraining | github.com/PrincetonLIPS/SketchGraphs, github.com/cvi2snt/CPTSketchGraphs |
| CADSketchNet licence terms (CC BY-NC-SA) | Publishing figures of its sketches | Dataset README |
| Ethics approval for a user study | Phase 9 | BGU ethics committee |
| ParaCAD's real drawings: what they are | Possible extra test data | modelscope.cn/datasets/yuwenbonnie/ParaCAD-Dataset |
| CADSketchNet sketches by view type | Real orthographic test data, or the need to collect it | Count on the cluster (`ESB_Sketches/`) |

## Risks

| Risk | Mitigation |
|---|---|
| Vectorizer errors turn out to dominate cadification failures | Optional fine-tuning run (data ready); judged by cadification results |
| Constraint inference on oblique views is ambiguous (near-parallel lines in perspective-ish sketches) | Core vocabulary that holds in every parallel view; tolerances for mild perspective; candidates for the user to pick in the interactive mode |
| Few real orthographic test sketches | Count CADSketchNet by view type; collect a small set ourselves if needed |
| Synthetic-to-real gap | Two-level roughening; rendering self-supervision on real sketches; annotated real subset |
| No solver handles ellipses well | Keep ellipses as fitted primitives with geometric (not solver) constraints; or represent them through the circle in 3D |
| Scope: interactive part runs late | Phases 3–6 alone answer RQ1, RQ2 and RQ4 and stand as a thesis |
