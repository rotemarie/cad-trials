# Three directions for the thesis

*Rotem Arie, for discussion with Andrei Sharf. 2026-12-21. Shareable version: [Three directions for the thesis](https://claude.ai/artifact/RaE5aN68BUHfFTXTfPBKhT).*

## The options

**A. Interactive accumulative diffusion (Andrei's draft).** The user sketches over many rounds (add,
erase, refine); a ControlNet-conditioned diffusion model regenerates a clean raster engineering
illustration each round, conditioned on the accumulated sketch, the previous result, and maps of added
and erased strokes, changing only the edited region. No claim of geometric CAD validity.

**B. Sketch → 2D CAD (current proposal).** Raster sketch → vectorization (Deep Sketch Vectorization,
fine-tuned) → *cadification*: exact primitives (lines, arcs, circles, ellipses) and constraints
(parallel, tangent, concentric, coincident). One shot. Evaluated on real CADSketchNet sketches.

**C. Interactive accumulative cadification (combination).** A's interaction model on B's representation:
the user adds and erases strokes, and the system keeps a 2D CAD drawing (primitives + constraints) that
it updates after each edit.

## Closest prior work to A (read 2026-12-21)

| | DoodleAssist (TVCG 2025) | SketchAssist (CVPR 2026) | CoProSketch (arXiv 2025) |
|---|---|---|---|
| Multi-round sketching | **Yes**: draw / edit / delete strokes in an SVG editor, round after round | Yes, by feeding each output back in | Two stages only (rough → detailed) |
| Previous result kept | **Yes**: unchanged region copied from the last result's latent | Learned, not enforced | — |
| Only edited region regenerated | **Yes**: mask computed automatically from changed strokes | Yes, user mask | — |
| Erase as design intent | No (deletion only changes the mask) | "Remove" via text instruction only | No |
| User strokes vs generated content tracked | No | No | No |
| Domain | Anime, characters, animals, objects, scenes | Character / illustration line art | General objects, anime |
| Geometric regularity measured | No | No | No |
| Model, code | SD 1.5 line-art + ControlNeXt; **code public** | FLUX.1-Kontext + LoRA MoE; no code found | SDXL; no code found |

Also related: Smart Inker (Simo-Serra et al., SIGGRAPH 2018), real-time interactive inking of rough
sketches, with a context-aware eraser.

**What remains new in A:** explicit added/erased-stroke conditioning, bookkeeping of user vs. generated
lines, and the engineering domain. The domain only counts if the method or the evaluation depends on
it. As drafted, the architecture would work unchanged on doodles, and DoodleAssist is a direct,
public baseline.

## Side by side

| | A. Interactive diffusion | B. Sketch → 2D CAD | C. Interactive cadification |
|---|---|---|---|
| Output | Raster illustration | Primitives + constraints | Primitives + constraints, updated per edit |
| Core research problem | Consistency across edits | Inferring primitives and constraints from rough strokes | B's problem, plus mapping each edit to changes in primitives and constraints |
| Closest competitor | DoodleAssist (close) | PICASSO, DAVINCI (image → CAD sketch, flat profiles) | None found |
| Why mechanical drawings? | Must be argued | Essential: exact geometry | Essential |
| Consistency across edits | Hard (the problem two of A's cited papers attack) | n/a | Built in: untouched primitives are literally unchanged |
| What an erase means | A pixel region to regenerate | n/a | Remove a primitive; constraints show what else is affected (the concentric circle, the parallel edge) |
| Evaluation | Needs definition; likely a user study | Fidelity to strokes, validity, simplicity on real sketches; synthetic ground truth | B's measures, plus how much each edit changes the drawing |
| Reuses existing work | Training-pair generator (CAD → drawings → roughened) | Everything: vectorizer + catalogue, exporter, roughener | Everything, plus edit sequences simulated from the exporter's per-edge labels |
| Compute | High (fine-tune a diffusion ControlNet) | Moderate | Moderate |
| Main risk | Overlap with DoodleAssist / SketchAssist; "structure-preserving" unmeasured | Cadification on oblique views is hard | Scope: needs B working first |

## What we already have that serves all three

- **Drawing exporter:** 11,232 ABC + DeepCAD parts × 5 views, each an exact SVG plus labels for every
  edge (type, parameters, junctions).
- **Roughener:** 7 sketch styles, checked against real CADSketchNet strokes.
- **Vectorizer baseline:** failure catalogue on 84 real sketches; 768 px operating size.
- **Per-edge labels:** they let us simulate drawing sessions (reveal edges in order, delete and redraw),
  which none of the papers above can do with their data.

## Questions for the meeting

1. In A, what depends on the drawings being mechanical: the method, the training signal, or the
   evaluation?
2. How is A different from DoodleAssist, which already regenerates only changed regions over many
   rounds and has public code?
3. Should the output stay raster (A), or carry exact geometry (B, C)?
4. Is C a direction worth taking: A's interaction idea on B's representation?

**My recommendation:** C, staged. Build B's one-shot cadification first (it is C's core and already
the proposal), then add the accumulative interaction. This keeps the interaction idea from A, keeps
the engineering domain essential, and avoids competing with DoodleAssist on its own ground.

## Sources

- DoodleAssist: Mo, Shen, Simo-Serra, Wang. IEEE TVCG 2025.
  [Project page](https://markmohr.github.io/DoodleAssist), [code](https://github.com/MarkMoHR/DoodleAssist),
  [paper PDF](https://cislab.hkust-gz.edu.cn/media/documents/TVCG_DoodleAssist_final.pdf). Read: page 1 of the
  paper, project page, code README and interface guide. Sections after page 1 (training data,
  metrics) were not read.
- SketchAssist: Zou et al., Baidu. CVPR 2026, [arXiv 2512.14140](https://arxiv.org/abs/2512.14140).
  Read in full except the last supplementary sections.
- CoProSketch: Zhan, Li, et al., Zhejiang University / Alibaba.
  [arXiv 2504.08259](https://arxiv.org/abs/2504.08259). Read in full.
