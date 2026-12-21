# Interactive beautification: Pegasus (1997) and ShipShape (2015–16)

*Last updated: 2026-12-21. Both read in full from the papers' text (Igarashi UIST'97; ShipShape's
Computers & Graphics 2016 version; the SBIM 2015 PDF was not accessible).*

**Papers.**
- Igarashi, Matsuoka, Kawachiya, Tanaka. "Interactive Beautification: A Technique for Rapid Geometric
  Design." UIST 1997, pp. 105–114. [PDF](https://www-ui.is.s.u-tokyo.ac.jp/~takeo/papers/uist97.pdf).
  System: **Pegasus**.
- Fišer, Asente, Schiller, Sýkora. "Advanced Drawing Beautification with ShipShape." Computers &
  Graphics 56, 2016 (extends Fišer, Asente, Sýkora, SBIM 2015).
  [Project](https://dcgi.fel.cvut.cz/~sykorad/shipshape). Adobe Illustrator plugin; US patent 9,984,481.

**Why they matter to us:** these are the ancestors of interactive cadification. They already do
"draw a stroke → infer constraints with what's there → show clean geometry", stroke by stroke, with
candidates for ambiguity. They are also the model for our rule-based fitting baseline (phase 3).

---

## Pegasus (Igarashi et al., 1997)

**Interaction.** The user draws a free stroke with a pen. When the pen lifts, the system turns it into
a **straight line segment** that satisfies geometric relations with the segments already drawn, and
shows it. If the stroke is ambiguous, it shows **several candidates**; the user taps one or simply
draws the next stroke to accept the primary one. **Earlier segments never change** — this is the key
design choice: "a single stroke is beautified one after another, preventing accumulation of
recognition errors or catastrophic deformation". A scribble gesture erases the nearest segment;
because segments are split at every crossing, erasing trims cleanly.

**Inferred relations** (between the new stroke and existing segments): connection (to a vertex or onto
a segment), parallelism, perpendicularity, vertical/horizontal alignment of endpoints, congruence
(same length and direction), symmetry (flipped congruence), and equal spacing between parallel lines.

**Algorithm (three modules).**
1. **Inference:** compare the stroke's 5 parameters (endpoint coordinates, slope) with sorted tables of
   existing values, plus pairwise checks for congruence, symmetry, intervals; every match becomes a
   linear equation on the new segment's 4 coordinates (e.g. parallel: y1−y0 = k(x1−x0)).
2. **Solving:** the equations are usually over-determined. A modified equality solver applies them one
   by one but keeps every partial solution ("valuation") in a tree, so it finds all consistent subsets:
   each fully solved one is a candidate.
3. **Evaluation:** rank candidates by how close they are to the drawn stroke and which constraints
   they satisfy; the best is shown as primary. Satisfied constraints are shown visually.

**Evaluation.** 18 students drew 3 diagrams in Pegasus, a CAD program (AutoSketch) and a drawing
program, 5-minute limit. All Pegasus sessions finished; many in the other tools didn't. Estimated
total time: 48% faster than the drawing program, 54% faster than CAD, and more diagrams with every
required relation exactly satisfied. 80% of beautifications took < 100 ms; 62% gave < 5 candidates,
but 17% gave > 20, which made picking hard.

**Limitations.** Lines only (no arcs, circles, text); candidate clutter in complex drawings; a
preliminary study.

## ShipShape (Fišer et al., 2015–16)

**What it adds.** Arcs, circles and general Bézier paths, not just lines; scale independence; undo;
running inside Adobe Illustrator.

**Interaction.** Strokes are processed **incrementally**; each new stroke is beautified against the
already-resolved paths (which are fixed), and a small set of suggestions (≤ 10) is offered. Visual
hints show which rules were applied.

**Algorithm: independent rules + best-first search.**
- Each **rule** is a black box: given the new path and the resolved paths, it outputs zero or more
  modified versions with a likelihood in [0, 1] (and always the "rule didn't apply" option). Rules can
  mark properties as fixed (an snapped endpoint) so later rules don't undo them.
- Rules: line detection (length vs endpoint distance), arc/circle detection (least-squares circle fit
  checked with the discrete Fréchet distance), endpoint snapping (to endpoints and onto paths),
  end-tangent alignment, line parallelism and perpendicularity, equal line length, arc/circle centre
  snapping (with a search radius that grows for short arcs, which are drawn imprecisely), path
  identity (same shape as an existing path, via Fréchet distance after alignment), transformation
  adjustment (symmetries, aligned copies, equal spacing), and path offset (generalized parallelism).
- **Search:** applying rules one after another forms a tree; a path's score is the product of its rule
  likelihoods. Best-first search with pruning (skip subtrees whose properties are already covered by
  a found suggestion) stops after 10 unique results.
- Multi-segment strokes are split at corners (RDP simplification) and each segment processed.

**Evaluation.** 6 participants who use CAD daily: positive feedback; useful mostly for simpler
drawings; several preferred undo-and-redraw over browsing alternative suggestions.

**Limitations (stated).** Suggestions multiply in complex drawings; **changing a resolved path treats
it as new, without updating the paths related to it** (e.g. its mirrored copies).

---

## What we take

- **The interaction model:** stroke by stroke, accepted geometry fixed, candidates when ambiguous.
  This is the baseline behaviour of our interactive mode.
- **A rule catalogue with tolerances** for our fitting baseline: snapping, parallel, tangent,
  concentric (centre snapping), equal length, offset — minus the rules that don't survive an oblique
  view.
- **Fréchet distance** for "is this stroke an arc/ellipse?" and **adaptive search radii** for short,
  imprecise arcs.
- **Independent rules with likelihoods + best-first search** as a way to combine many weak cues.

## Where we go beyond them

- **Learned recognition** of messy hand-drawn strokes, instead of thresholds.
- **Oblique views of 3D parts:** ellipses, and a constraint vocabulary without perpendicular/horizontal.
- **Updating related geometry after an edit** — exactly ShipShape's stated limitation, and our RQ3:
  constraints tell us what an edit affects.
- **Raster input** (paper sketches) as well as pen strokes.

## Questions to think about

1. Pegasus fixes earlier geometry forever; ShipShape notes that's a limitation. When should an
   accepted primitive be allowed to change in our system?
2. Is "show candidates" good UX? ShipShape's users preferred redrawing. Maybe candidates only for
   high-ambiguity cases.
3. How many of Pegasus's relations survive an oblique view? (Parallel, connection, congruence of
   parallel segments, equal spacing: yes. Perpendicular, horizontal/vertical alignment, symmetry
   in general: no.)
