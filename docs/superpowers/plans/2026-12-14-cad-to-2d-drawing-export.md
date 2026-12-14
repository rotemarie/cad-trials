# CAD → 2D Drawing Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export 5 clean 2D views (2 oblique + front/top/right) of ABC and DeepCAD parts as SVG plus exact per-edge JSON, ready for `make_rough.py`.

**Architecture:** A small package `cad_trials/drawings/` with one file per responsibility: views, hidden-line projection, edge cleanup/junctions, filters, writers. A CLI module drives it per shard, and a Slurm array script runs it on the cluster. Projection uses Open Cascade's `HLRBRep_Algo`, which already separates visible sharp edges, outlines, smooth edges and seams.

**Tech Stack:** Python 3.11, cadquery 2.5.2 / OCP (already in `probe-common`), numpy, svgpathtools (reading back for checks), pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-cad-to-2d-drawing-export-design.md`

## Global Constraints

- Environment: cluster `probe-common` (Python 3.11, cadquery 2.5.2). No new conda env for the exporter.
- Views: `front` (camera along +Y, i.e. looking from −Y), `top` (from +Z), `right` (from +X), Z up; `obl0`, `obl1`: azimuth uniform within two different quadrants, elevation 20°–40°, seeded by part ID.
- Lines kept: visible sharp edges + visible outlines. Dropped: hidden, seam, smooth (tangent) edges.
- Defaults: edge cap 400 per view, min edge length 0.002 × view extent, junction tolerance 1e-6 (normalized units), per-part timeout 60 s.
- Normalize each part: bbox center at origin, longest bbox side = 1.
- Edge types: `line`, `circle`, `arc`, `ellipse`, `ellipse_arc`, `bspline` (other curve types sampled into a B-spline with `"approx": true`).
- SVG: one `<path>` per edge, absolute coordinates, y down, no transforms, stroke only; circles/ellipses as `A`, B-splines as cubic `C`.
- Output layout: `<out>/<src>/<id>/view_<name>.{svg,json}`; `<out>/<src>/index_<shard>.csv`.
- Splits by part (ABC ID), never by view; a part present in both sources is kept once.
- Tests: `python -m pytest cad-trials/tests/test_drawings_*.py -v`, from the repo root with `PYTHONPATH=cad-trials`. Locally in `.venv` (cadquery 2.8.0; first import takes over 2 minutes; needs `pip install svgpathtools`) or on the cluster in `probe-common`.

## Review Focus

1. **A part whose solid touches the view direction edge-on** (a flat plate seen from the side): projection gives degenerate zero-length edges. Expect them dropped, not a crash or an empty-but-"ok" view. → test in Task 3.
2. **STEP files with several solids or a compound of shells (common in ABC):** expect `skipped: multi_body` / `no_solid`, never exported. → test in Task 4.
3. **Pathological part that makes HLR hang:** expect the part logged `skipped: timeout` and the shard continues. → test in Task 6.
4. **Re-running a shard after a crash:** expect parts already done to be skipped, the index not to get duplicate rows. → test in Task 6.
5. **Same file name `view_front.svg` for every part going into `make_rough.py`:** today it seeds and indexes by file stem, so all parts would collide. Expect the full relative path to be used. → test in Task 7.

---

### Task 1: Views

**Files:**
- Create: `cad-trials/cad_trials/drawings/__init__.py`, `cad-trials/cad_trials/drawings/views.py`
- Test: `cad-trials/tests/test_drawings_views.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) View(name: str, dir: tuple[float,float,float], up: tuple[float,float,float], azimuth_deg: float, elevation_deg: float)` where `dir` points from the camera toward the part.
- Produces: `views_for(part_id: str) -> list[View]` returning exactly `[front, top, right, obl0, obl1]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_five_views_in_order():
    assert [v.name for v in views_for("00000050")] == ["front", "top", "right", "obl0", "obl1"]

def test_fixed_views():
    v = {x.name: x for x in views_for("1")}
    assert v["front"].dir == (0, 1, 0) and v["top"].dir == (0, 0, -1) and v["right"].dir == (-1, 0, 0)

def test_oblique_ranges_and_quadrants():
    for pid in map(str, range(200)):
        o0, o1 = views_for(pid)[3:]
        assert 20 <= o0.elevation_deg <= 40 and 20 <= o1.elevation_deg <= 40
        assert int(o0.azimuth_deg // 90) != int(o1.azimuth_deg // 90)

def test_deterministic_per_part():
    assert views_for("abc") == views_for("abc") and views_for("abc") != views_for("abd")

def test_unit_dirs_and_up_orthogonal():
    for v in views_for("7"):
        assert abs(np.linalg.norm(v.dir) - 1) < 1e-9 and abs(np.dot(v.dir, v.up)) < 1e-9
```

- [ ] **Step 2: Run** `python -m pytest cad-trials/tests/test_drawings_views.py -v` — expect FAIL (module missing).
- [ ] **Step 3: Implement `views_for`** seeding `random.Random(zlib.crc32(part_id.encode()))`; pick two distinct quadrants, then azimuth uniform within each; `up` = world Z projected orthogonal to `dir` (top view: up = +Y).
- [ ] **Step 4: Run** the tests — expect PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(drawings): view definitions"`.

### Task 2: Hidden-line projection

**Files:**
- Create: `cad-trials/cad_trials/drawings/project.py`
- Test: `cad-trials/tests/test_drawings_project.py`

**Interfaces:**
- Consumes: `View` (Task 1).
- Produces: `@dataclass Edge2D(type: str, kind: str, params: dict, points: np.ndarray)`; `kind` ∈ {`"sharp"`, `"outline"`}; `params` holds the JSON fields of the spec's edge schema for that type (`p0/p1`, `center/radius/start_deg/end_deg`, `center/radii/rotation_deg/start_deg/end_deg`, `degree/poles/knots`); `points` is a dense (N,2) polyline sample used for checks and lengths.
- Produces: `normalize(shape) -> TopoDS_Shape`, `project(shape, view: View) -> list[Edge2D]`.

- [ ] **Step 1: Write the failing tests** (shapes built with cadquery in the test file, normalized first):

```python
def test_box_edge_counts():          # cq.Workplane().box(1, 0.6, 0.4)
    assert len(project(box, by_name["obl0"])) == 9
    assert all(len(project(box, by_name[n])) == 4 for n in ("front", "top", "right"))

def test_cylinder_has_outlines_no_seam():   # cylinder axis Z
    e = project(cyl, by_name["front"])
    assert sum(x.kind == "outline" for x in e) == 2 and len(e) == 4   # 2 outlines + 2 cap lines

def test_filleted_box_no_tangent_lines():   # box with .edges("|Z").fillet(0.1)
    e = project(fbox, by_name["top"])
    assert len(e) == 8 and {x.type for x in e} == {"line", "arc"}

def test_plate_hole_circle_top_ellipse_oblique():
    assert any(x.type == "circle" for x in project(plate, by_name["top"]))
    assert any(x.type in ("ellipse", "ellipse_arc") for x in project(plate, by_name["obl0"]))

def test_normalized_extent():
    b = bbox(normalize(box)); assert abs(max(b.dims) - 1) < 1e-9 and np.allclose(b.center, 0, atol=1e-9)
```

- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement.** `HLRBRep_Algo` + `HLRAlgo_Projector(gp_Ax2(origin, -dir, x_axis))`, `Update()`, `Hide()`; read `HLRBRep_HLRToShape.VCompound()` → kind `sharp`, `OutLineVCompound()` → kind `outline`; ignore `Rg1LineVCompound` (smooth), `RgNLineVCompound` (seam) and all hidden compounds. Classify each output edge with `BRepAdaptor_Curve(...).GetType()` (GeomAbs_Line/Circle/Ellipse/BSplineCurve/BezierCurve/other); full circle/ellipse when the parameter range spans 2π, else `arc`/`ellipse_arc`; Bézier and other types → convert/sample to B-spline with `"approx": True`. Flip y (`y_svg = -y`) here so everything downstream is y-down.
- [ ] **Step 4: Run** — expect PASS. If an edge count is off, save a debug SVG of that case and check against the shape before changing the test.
- [ ] **Step 5: Commit** `git commit -m "feat(drawings): hidden-line projection with typed edges"`.

### Task 3: Edge cleanup and junctions

**Files:**
- Create: `cad-trials/cad_trials/drawings/edges.py`
- Test: `cad-trials/tests/test_drawings_edges.py`

**Interfaces:**
- Consumes: `Edge2D` (Task 2).
- Produces: `cleanup(edges: list[Edge2D], min_len_frac: float = 0.002) -> list[Edge2D]`; `junctions(edges: list[Edge2D], tol: float = 1e-6) -> list[dict]` with dicts `{"point": [x, y], "edges": [i, ...], "type": "corner" | "T"}`.

- [ ] **Step 1: Write the failing tests** (Edge2D built by hand):

```python
def test_drops_short_and_degenerate():
    assert len(cleanup([line((0,0),(1,0)), line((0,0),(0.001,0)), line((0,0),(0,0))])) == 1

def test_merges_contiguous_collinear():
    out = cleanup([line((0,0),(0.5,0)), line((0.5,0),(1,0))])
    assert len(out) == 1 and np.allclose(out[0].params["p1"], (1, 0))

def test_merges_contiguous_cocircular_arcs():
    out = cleanup([arc((0,0),1,0,90), arc((0,0),1,90,180)])
    assert len(out) == 1 and out[0].params["end_deg"] == 180

def test_keeps_non_contiguous_collinear():
    assert len(cleanup([line((0,0),(0.4,0)), line((0.6,0),(1,0))])) == 2

def test_square_corners_and_t():
    sq = [line((0,0),(1,0)), line((1,0),(1,1)), line((1,1),(0,1)), line((0,1),(0,0)), line((0.5,0),(0.5,0.5))]
    j = junctions(sq)
    assert sum(x["type"] == "corner" for x in j) == 4 and sum(x["type"] == "T" for x in j) == 1

def test_edge_on_plate_view_is_empty_not_degenerate():   # Review Focus 1
    assert cleanup([line((0,0),(0,0))] * 3) == []
```

- [ ] **Step 2: Run** — expect FAIL. **Step 3: Implement** (length from `points`; merge only lines with parallel direction sharing an endpoint, and arcs/ellipse arcs with equal center/radii sharing an end angle). **Step 4: Run** — PASS. **Step 5: Commit** `git commit -m "feat(drawings): edge cleanup and junctions"`.

### Task 4: Loading and filters

**Files:**
- Create: `cad-trials/cad_trials/drawings/filters.py`
- Test: `cad-trials/tests/test_drawings_filters.py`

**Interfaces:**
- Produces: `load_part(step_path: Path) -> tuple[TopoDS_Shape | None, str]` with reason `"ok" | "load_failed" | "no_solid" | "multi_body"`.
- Produces: `is_trivial(shape) -> bool` (≤ 6 faces all planar, or ≤ 3 faces).
- Produces: `geometry_hash(shape) -> str` (sha1 over rounded volume, area, sorted face-type counts and normalized bbox dims, 6 decimals).

- [ ] **Step 1: Write the failing tests** (STEP files written to `tmp_path` with `cq.exporters.export`):

```python
def test_load_ok(tmp_path): assert load_part(step_of(box))[1] == "ok"
def test_load_garbage(tmp_path): assert load_part(write(tmp_path, "x.step", "junk"))[1] == "load_failed"
def test_multi_body(tmp_path): assert load_part(step_of(two_separate_boxes))[1] == "multi_body"   # Review Focus 2
def test_shell_only(tmp_path): assert load_part(step_of(box_shell_without_solid))[1] == "no_solid"  # Review Focus 2
def test_trivial(): assert is_trivial(box) and is_trivial(plain_cylinder) and not is_trivial(plate_with_hole)
def test_hash_same_part_moved_scaled(): assert geometry_hash(normalize(box)) == geometry_hash(normalize(box.translate((3,1,0)).scale(2)))
def test_hash_differs(): assert geometry_hash(normalize(box)) != geometry_hash(normalize(plate_with_hole))
```

- [ ] **Step 2–4:** run (FAIL) → implement with `STEPControl_Reader`, `TopExp_Explorer(TopAbs_SOLID)` → run (PASS).
- [ ] **Step 5: Commit** `git commit -m "feat(drawings): STEP loading and part filters"`.

### Task 5: Writers and consistency check

**Files:**
- Create: `cad-trials/cad_trials/drawings/writers.py`
- Test: `cad-trials/tests/test_drawings_writers.py`

**Interfaces:**
- Consumes: `Edge2D`, `View`, `junctions(...)`.
- Produces: `write_view(out_dir: Path, source: str, part_id: str, view: View, edges: list[Edge2D], juncs: list[dict]) -> None` writing `view_<name>.svg` and `view_<name>.json` per the spec schema (each edge gets `"i"`, `"type"`, `"kind"`, type params; `"camera"` from `View`).
- Produces: `check_consistency(svg_path: Path, json_path: Path, tol: float = 1e-4) -> bool` — samples each JSON edge and checks every sample lies on the SVG path of the same index (read back with svgpathtools).

- [ ] **Step 1: Write the failing tests:**

```python
def test_roundtrip_each_type(tmp_path):   # one edge of each of the 6 types
    write_view(tmp_path, "abc", "1", front, all_types, [])
    assert check_consistency(tmp_path / "view_front.svg", tmp_path / "view_front.json")

def test_svg_contract(tmp_path):
    write_view(...); txt = (tmp_path / "view_front.svg").read_text()
    assert "transform" not in txt and txt.count("<path") == len(all_types)
    paths, _ = svg2paths(str(tmp_path / "view_front.svg")); assert len(paths) == len(all_types)

def test_json_schema(tmp_path):
    d = json.loads((tmp_path / "view_front.json").read_text())
    assert d["source"] == "abc" and d["view"] == "front" and set(d["camera"]) == {"dir", "up", "azimuth_deg", "elevation_deg"}
    assert [e["i"] for e in d["edges"]] == list(range(len(all_types)))

def test_consistency_detects_mismatch(tmp_path):
    write_view(...); corrupt one coordinate in the JSON; assert not check_consistency(...)
```

- [ ] **Step 2–4:** FAIL → implement (full circles as two `A` half-arcs; B-splines converted to cubic Béziers with `Geom_BSplineCurve`→`GeomConvert_BSplineCurveToBezierCurve` after raising degree ≤ 3, else sampled cubic fit flagged `approx`) → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(drawings): SVG/JSON writers and consistency check"`.

### Task 6: CLI driver, sharding, timeout, resume

**Files:**
- Create: `cad-trials/cad_trials/drawings/export.py` (`python -m cad_trials.drawings.export`)
- Create: `cad-trials/slurm/export_drawings.sbatch`
- Test: `cad-trials/tests/test_drawings_export.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces CLI: `python -m cad_trials.drawings.export <step_dir> <out> --source {abc,deepcad} --shard K --nshards N [--timeout 60] [--edge-cap 400] [--limit N]`.
- Produces: `export_part(step_path: Path, out_root: Path, source: str, seen_hashes: set[str]) -> tuple[str, list[int]]` returning status (`"ok"` or `"skipped:<reason>"`, reasons incl. `trivial`, `duplicate`, `too_dense`, `empty_view`, `timeout`, `error`) and per-view edge counts.
- Index row: `id,source_path,status,hash,n_front,n_top,n_right,n_obl0,n_obl1` (`hash` = `geometry_hash`, empty if loading failed).

- [ ] **Step 1: Write the failing tests** (a tmp dir with STEP files of box-with-hole, plate, a duplicate of it, a trivial box, two-body):

```python
def test_end_to_end(tmp_path):
    run_cli(steps, out, "--source", "abc")
    ok = rows(out / "abc" / "index_00.csv")
    assert status_of(ok, "plate") == "ok" and len(list((out/"abc"/"plate").glob("view_*.svg"))) == 5
    assert status_of(ok, "plate_dup") == "skipped:duplicate" and status_of(ok, "box") == "skipped:trivial"
    assert all(check_consistency(s, s.with_suffix(".json")) for s in (out/"abc").rglob("view_*.svg"))

def test_sharding_partitions(tmp_path):   # shard 0/2 + 1/2 cover every id exactly once
def test_timeout_skips_and_continues(tmp_path, monkeypatch):   # Review Focus 3
    monkeypatch project to sleep in a child for one id; --timeout 1 → that id "skipped:timeout", others "ok"
def test_resume_no_duplicate_rows(tmp_path):   # Review Focus 4
    run twice; each id appears once in the index; second run exports nothing new
```

- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement.** Files sorted, then shard `i % nshards == shard`. Each part runs in a `multiprocessing` child (`spawn`) killed after `--timeout`. Skip a part whose id already appears in the shard's index. Duplicate hashes: kept within a shard (`seen_hashes`); cross-shard/cross-source dedup happens in Task 8. A view with 0 edges after cleanup → `skipped:empty_view` for the whole part; any view over `--edge-cap` → `skipped:too_dense`. Write a part's files to `<id>.tmp/` and rename when all 5 views are done.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Write `export_drawings.sbatch`** following `slurm/prepare.sbatch` (repo root, `PYTHONPATH`, `module load miniconda`, `conda activate probe-common`), `#SBATCH --array=0-31 --cpus-per-task 2 --mem 8G --time 6:00:00`, args `STEP_DIR OUT SOURCE`, passing `--shard $SLURM_ARRAY_TASK_ID --nshards $SLURM_ARRAY_TASK_COUNT`.
- [ ] **Step 6: Commit** `git commit -m "feat(drawings): export CLI with sharding, timeout and resume; slurm script"`.

### Task 7: make_rough.py reads the new layout

**Files:**
- Modify: `cad-trials/synthetic/make_rough.py:220-240` (`main`)
- Test: `cad-trials/tests/test_make_rough_paths.py`

**Interfaces:**
- Changes: the per-file RNG seed and the index's second column use the path **relative to `svg_dir`** (e.g. `abc/00000050/view_obl0.svg`) instead of `f.stem`. Behaviour for CAD-VGDrawing inputs is unchanged apart from the index column now holding the relative path.
- Adds `--exclude-views` (default empty), e.g. `--exclude-views front,top,right` to train on oblique views only.

- [ ] **Step 1: Write the failing test** (Review Focus 5):

```python
def test_same_stem_different_parts(tmp_path):
    for pid in ("a", "b"): write a different simple SVG to tmp_path/"src"/"abc"/pid/"view_front.svg"
    run make_rough main on tmp_path/"src" → tmp_path/"out"
    idx = read index; assert sorted(r[1] for r in idx) == ["abc/a/view_front.svg", "abc/b/view_front.svg"]
    assert the two png/04 outputs differ
```

- [ ] **Step 2–4:** FAIL → change seed to `zlib.crc32(f"{a.seed}:{rel}".encode())` and index to `rel` → PASS.
- [ ] **Step 5:** Update `cad-trials/synthetic/README.md` (Usage: input can be the export tree; index column is a relative path). **Commit** `git commit -m "fix(make_rough): key drawings by relative path so per-part view files don't collide"`.

### Task 8: Splits, cross-source dedup, QA sheet, pilot report

**Files:**
- Create: `cad-trials/cad_trials/drawings/finalize.py` (`python -m cad_trials.drawings.finalize <out>`)
- Create: `cad-trials/cad_trials/drawings/contact_sheet.py`
- Test: `cad-trials/tests/test_drawings_finalize.py`
- Create: `cad-trials/synthetic/EXPORT.md` (how to run, outputs, pilot results)

**Interfaces:**
- Consumes: index CSVs from Task 6, including their `hash` column.
- Produces: `<out>/parts.csv` with `source,id,abc_id,hash,status,split`; `split` ∈ {train, val, test} = 90/5/5 by `crc32(abc_id) % 100`; for DeepCAD, `abc_id` = DeepCAD id (assumption verified in Step 1 below); duplicates by hash across sources keep the ABC copy and mark the other `skipped:duplicate_cross`.
- Produces: `contact_sheet(out: Path, source: str, n: int = 50, seed: int = 0) -> Path` — PNG grid, one row per part, 5 views.

- [ ] **Step 1: Verify the DeepCAD ↔ ABC id assumption** on 20 DeepCAD ids: same ABC id → same `geometry_hash` after both are exported. Record the result in `EXPORT.md`. If ids don't match, key splits by `hash` instead and say so.
- [ ] **Step 2: Write failing tests:** split is identical for all views/sources of one abc_id; split ratios within ±2% on 10k fake ids; cross-source duplicate keeps `abc`.
- [ ] **Step 3–4:** implement → PASS.
- [ ] **Step 5: Pilot run** (after the user's data steps below): export ABC chunk 0000 and 10k DeepCAD; run `finalize`; make contact sheets for both; put next to CAD-VGDrawing for 20 shared DeepCAD ids. Report in `EXPORT.md`: kept/skipped by reason, edge-count distribution per source, seconds per part.
- [ ] **Step 6: Commit** `git commit -m "feat(drawings): splits, cross-source dedup, QA sheets; pilot report"`.

---

## What the user does (data and cluster)

Code tasks 1–7 need none of this. Task 8's pilot needs all of it.

1. **ABC chunk 0000 (STEP)** on the cluster: get the link for `abc_0000_step_v00.7z` from the STEP list on https://deep-geometry.github.io/abc-dataset, download it to a data folder, and extract with `7z x`. Tell me the folder path.
2. **DeepCAD STEP files:** download DeepCAD's data (`cad_json`) from the DeepCAD project page and check whether the Drawing2CAD Google Drive already includes STEP files. If not, I add a small step that converts the JSON with DeepCAD's own export script (it needs a pythonOCC env; I'll give the exact commands).
3. **Check `probe-common` on the cluster** has `svgpathtools`: `conda activate probe-common && python -c "import svgpathtools, cadquery"`; if missing, `pip install svgpathtools`.
4. **Run the cluster jobs** (Task 8 pilot) and send me the output. Tests for Tasks 1–7 can run locally.
