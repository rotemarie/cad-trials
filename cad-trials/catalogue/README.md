# Vectorization failure catalogue (RQ1)

Off-the-shelf Deep Sketch Vectorization (released `udf_full`/`ndc_full` checkpoints,
`--refine --rdp`) on real hand-drawn CADSketchNet sketches. This is the baseline
the fine-tuned model is compared against, on the same sketches.

## Sample

84 sketches: 2 per category for all 42 CADSketchNet categories, fixed seed
(`make_sample.py`, list in `sample.csv` of the run folder). 82 are 2048×1536 and 2 (Nuts) are
1920×976. Cluster job: `run_baseline.sbatch` (RTX 3090), 512 px and 1024 px long-edge input.

## Tools

| Script | What it does |
|---|---|
| `make_sample.py` | Builds the stratified sample |
| `run_baseline.sbatch` | Runs the model at 512 and 1024 px |
| `review_grid.py` | Input / 512 / 1024 side-by-side pages |
| `measure.py` | Ink recall/precision (6 px tolerance at 2048 wide) |
| `gaps.py` | Unclosed junctions (stroke end 3–20 px short of another stroke), same raster procedure on input and output |
| `overlay.py` | Input (grey) + output (blue) + open stroke ends (red) |

The outputs are drawn on a width-scaled, padded frame (1920×976 → 1024×512), so all
scripts align by width only (`measure_utils.render_aligned`).

## Results at 512 px (default)

**Ink fidelity is near perfect.** Recall ≥ 0.993 and precision ≥ 0.988 on every sketch:
the model never drops or invents whole strokes (`metrics_512.csv`).

**It closes about half the gaps already in the drawings.** Unclosed junctions: 1,003 in the
inputs vs. 489 in the outputs (median 7 → 4 per sketch). Output has more gaps than the input in
16/84 sketches, fewer in 57, same in 11 (`gaps_512.csv`).

**Failure types**, in order of what they mean for cadification:

1. **No topology.** Strokes are split at every corner and junction into separate paths whose
   ends touch but are not connected. Cadification has to rebuild the graph, i.e. infer
   coincidence. ![split corners](../envs/assets/catalogue512_split_corners.png)
2. **Close parallel strokes get tangled.** Where two strokes run a few pixels apart, the
   output adds short false connectors, merges the two lines, or breaks one of them. This
   accounts for the new gaps in the 16 sketches above.
   ![close parallel](../envs/assets/catalogue512_close_parallel.png)
3. **Concentric circles merge.** A special case of 2 that matters a lot for mechanical
   parts: ring-and-hole bolt holes get bridged, and the inner circle becomes a polygon with a
   flat chord (all four corner holes of Machined_Plates 032).
   ![concentric holes](../envs/assets/catalogue512_concentric_holes.png)
4. **Sketch imprecision is kept, not removed.** Wobble, overshoots past corners, doubled
   strokes and non-closing ellipses come through faithfully. That's expected from a vectorizer
   and is cadification's job, but it means stage 1 output is not "clean CAD-like" input.

## Results at 1024 px

Run with `run_1024.sbatch`, one process per sketch. In a single process the run ran out of GPU
memory on the 9th sketch: reserved memory piles up across sketches. About 1 min per sketch on an RTX 3090.

**Resolution trades one failure for another; neither setting is good.**

| | 512 px | 1024 px |
|---|---|---|
| Unclosed junctions (input total: 1,003) | 489 | 1,600 |
| Sketches where output has more gaps than input | 16 / 84 | 45 / 84 |
| Min ink recall | 0.993 | 0.934 |
| Close parallel lines / concentric circles | bridged, merged | kept separate, correct |
| Long smooth strokes | continuous | chopped into short pieces |

- At 1024 px, types 2–3 disappear: concentric bolt holes come out exactly, and double rings stay
  as two lines.
- But a new type appears: **fragmentation**. Long curves, especially where the pen line is
  faint, break into many short pieces with small gaps.

| 512 px: ladder of false connectors on the double ring | 1024 px: ring correct, curves fragmented |
|---|---|
| ![512](../envs/assets/catalogue512_oilpan.png) | ![1024](../envs/assets/catalogue1024_oilpan.png) |

## What causes the fragmentation: stroke appearance or drawing scale?

Strokes are ~2.4 px wide at 2048 px and mid-grey with a grainy texture. So at 512 px they're thinner
(0.6 px) than at 1024 px (1.2 px), and "too thin at 1024" can't be the explanation. Test
(`make_variants.py`, `run_variant.sbatch`): same 84 sketches, strokes made heavier, plus a
middle resolution.

| Setting | Stroke width at 2048 | Unclosed junctions (input 1,003) | Sketches worse than input |
|---|---|---|---|
| 512 px | 2.4 px | 489 | 16 |
| **768 px** | 2.4 px | **649** | **21** |
| 1024 px | 2.4 px | 1,600 | 45 |
| 1024 px, darkened (gamma 3) | 3.7 px | 1,437 | 44 |
| 1024 px, thickened + darkened | 6.5 px | 3,116 | 66 |

Darkening also widens strokes, because the faint edges become ink, so the two variants form one
series of heavier strokes rather than separating darkness from width.

**Drawing scale is the cause, not stroke appearance.** Heavier strokes don't help at 1024 px, and
much heavier strokes make it twice as bad: the model chops them into dozens of pieces and drops
sections, presumably because it never saw strokes that thick.

**768 px is the best trade-off.** Junction gaps are close to 512 px, and the close-line failures of
512 px are mostly gone: the oil pan's double ring has no false connectors, all concentric bolt
holes are correct, and the wheel's spoke cross-links disappear. The tangle in Curved_Housings
(bottom right) persists at every setting.

| 768 px: double ring clean, few breaks | 1024 px thickened: heavy fragmentation |
|---|---|
| ![768](../envs/assets/catalogue768_oilpan.png) | ![thick](../envs/assets/catalogue_thick1024_oilpan.png) |

False connectors couldn't be counted reliably: `short_strokes.py` (short strokes whose midpoint is off the
ink) finds 7 at 512 px, but the oil pan alone visibly has ~20, probably because connectors get merged
into longer strokes. The comparison above is from overlays of the four sketches where connectors
appeared (Oil_Pans 005, Machined_Plates 032, Curved_Housings 002, Cylindrical_Parts 005).

## Implications for fine-tuning

- **Use 768 px as the operating resolution** for the off-the-shelf model, and fine-tune at the
  resolution we'll run at. The off-the-shelf model is sensitive to how large the drawing is in
  pixels, so training and inference scale must match.
- Stroke appearance (width, darkness) is not the bottleneck at the scales tested, so the
  synthetic sketches don't need to push stroke weight. Keep it near CADSketchNet's (~2.4 px at
  2048, mid-grey with grain) rather than heavier.
- The synthetic sketches must include closely spaced parallel lines and concentric circles
  (bolt holes, rings, flanges), which CAD-VGDrawing has, and many line ends meeting at
  junctions.
- Measure fine-tuning by junction gaps (`gaps.py`) plus overlays of close-line features.
  Ink recall is saturated and can't show improvement, and the automatic connector count
  undercounts.
