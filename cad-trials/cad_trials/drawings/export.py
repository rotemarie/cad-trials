"""Export clean 2D drawings of every STEP part in a folder, one shard at a time.

    python -m cad_trials.drawings.export <step_dir> <out> --source abc --shard K --nshards N

Writes <out>/<source>/<id>/view_<name>.{svg,json,constraints.json} for the 5 views and appends one row per part to
<out>/<source>/index_<shard>.csv. Parts already in the index are skipped, so a crashed shard can
simply be rerun. Parts run in one long-lived worker process that is restarted when a part exceeds
--timeout, because loading Open Cascade per part would cost seconds each time.
"""
import argparse
import csv
import importlib
import json
import multiprocessing as mp
import os
import re
import shutil
import time
from pathlib import Path

from .views import views_for

FIELDS = ["id", "source_path", "status", "hash", "n_front", "n_top", "n_right", "n_obl0", "n_obl1",
          "seconds"]
VIEW_NAMES = ["front", "top", "right", "obl0", "obl1"]


def part_id(step_path: Path, source: str) -> str:
    """ABC files are named <8-digit id>_<hash>_step_<k>.step; DeepCAD files are named by their id."""
    m = re.match(r"(\d+)_", step_path.stem) if source == "abc" else None
    return m.group(1) if m else step_path.stem


def export_part(step_path: Path, out_root: Path, source: str, seen_hashes: set, edge_cap: int = 400):
    """Draw one part. Returns (status, per-view edge counts, geometry hash); adds the hash on success."""
    from .constraints import label
    from .edges import cleanup, junctions
    from .filters import geometry_hash, is_trivial, load_part
    from .link3d import link
    from .project import normalize, project
    from .writers import check_consistency, write_view

    shape, reason = load_part(step_path)
    if shape is None:
        return f"skipped:{reason}", [], ""
    shape = normalize(shape)
    if is_trivial(shape):
        return "skipped:trivial", [], ""
    h = geometry_hash(shape)
    if h in seen_hashes:
        return "skipped:duplicate", [], h
    pid = part_id(step_path, source)
    drawn = []
    for v in views_for(pid):
        edges = cleanup(project(shape, v))
        if not edges:
            return "skipped:empty_view", [], h
        if len(edges) > edge_cap:
            return "skipped:too_dense", [], h
        drawn.append((v, edges))
    tmp, final = out_root / source / f"{pid}.tmp", out_root / source / pid
    shutil.rmtree(tmp, ignore_errors=True)
    for v, edges in drawn:
        juncs = junctions(edges)
        write_view(tmp, source, pid, v, edges, juncs)
        (tmp / f"view_{v.name}.constraints.json").write_text(
            json.dumps(label(edges, juncs, link(edges, shape, v))))
        if not check_consistency(tmp / f"view_{v.name}.svg", tmp / f"view_{v.name}.json"):
            shutil.rmtree(tmp, ignore_errors=True)
            return "skipped:inconsistent", [], h
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    seen_hashes.add(h)
    return "ok", [len(e) for _, e in drawn], h


def _load_worker(spec):
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)


def _worker_loop(conn, worker_spec, seen):
    fn = _load_worker(worker_spec)
    seen = set(seen)
    while True:
        job = conn.recv()
        if job is None:
            return
        try:
            conn.send(fn(*job, seen))
        except Exception as exc:  # one bad part must not stop the shard
            conn.send((f"skipped:error:{type(exc).__name__}", [], ""))


class _Worker:
    def __init__(self, spec, seen):
        self.spec = spec
        self._start(seen)

    def _start(self, seen):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_loop, args=(child, self.spec, sorted(seen)), daemon=True)
        self.proc.start()

    def run(self, job, timeout, seen):
        self.conn.send(job)
        if self.conn.poll(timeout):
            try:
                return self.conn.recv()
            except EOFError:  # worker crashed (e.g. a segfault inside Open Cascade)
                status = "skipped:crash"
        else:
            status = "skipped:timeout"
        self.proc.kill()
        self.proc.join()
        self._start(seen)
        return status, [], ""

    def close(self):
        try:
            self.conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


def _check_nshards(marker: Path, nshards: int):
    """Record nshards on first use and refuse a different count later.

    All array tasks start together, so the marker is written atomically (temp file + rename) and an
    empty marker, left by a writer from an older version, counts as not yet written.
    """
    recorded = marker.read_text().strip() if marker.exists() else ""
    if recorded and int(recorded) != nshards:
        raise ValueError(f"{marker.parent} was exported with nshards={recorded}, not {nshards}; "
                         f"rerun with the same --nshards")
    tmp = marker.with_name(f"{marker.name}.{os.getpid()}.tmp")
    tmp.write_text(str(nshards))
    os.replace(tmp, marker)


def export_shard(step_dir, out, source, shard=0, nshards=1, timeout=60.0, edge_cap=400, limit=0,
                 worker="cad_trials.drawings.export:export_part"):
    step_dir, out = Path(step_dir), Path(out)
    files = sorted(p for p in step_dir.rglob("*") if p.suffix.lower() in (".step", ".stp"))
    if limit:
        files = files[:limit]
    files = files[shard::nshards]
    (out / source).mkdir(parents=True, exist_ok=True)
    # Shards are files[shard::nshards], so every run into one output must use the same nshards,
    # or parts end up in the wrong shard and get exported twice.
    _check_nshards(out / source / "nshards.txt", nshards)
    index = out / source / f"index_{shard:02d}.csv"
    done, seen = set(), set()
    if index.exists():
        with open(index) as f:
            for r in csv.DictReader(f):
                done.add(r["id"])
                if r["status"] == "ok":
                    seen.add(r["hash"])
    new_file = not index.exists()
    w = _Worker(worker, seen)
    try:
        with open(index, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for p in files:
                pid = part_id(p, source)
                if pid in done:
                    continue
                t0 = time.time()
                status, counts, h = w.run((p, out, source), timeout, seen)
                if status == "ok":
                    seen.add(h)
                else:
                    shutil.rmtree(out / source / f"{pid}.tmp", ignore_errors=True)
                row = {"id": pid, "source_path": str(p), "status": status, "hash": h,
                       "seconds": f"{time.time() - t0:.2f}"}
                row.update({f"n_{v}": (counts[i] if counts else "") for i, v in enumerate(VIEW_NAMES)})
                writer.writerow(row)
                f.flush()
                done.add(pid)
    finally:
        w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step_dir")
    ap.add_argument("out")
    ap.add_argument("--source", required=True, choices=["abc", "deepcad"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=90.0, help="seconds per part (labels add ~20%% to projection)")
    ap.add_argument("--edge-cap", type=int, default=400, help="skip parts with more edges in any view")
    ap.add_argument("--limit", type=int, default=0, help="only the first N files (0 = all)")
    a = ap.parse_args()
    export_shard(a.step_dir, a.out, a.source, a.shard, a.nshards, a.timeout, a.edge_cap, a.limit)


if __name__ == "__main__":
    main()
