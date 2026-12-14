"""Merge the per-shard indexes of all sources into parts.csv with train/val/test splits.

    python -m cad_trials.drawings.finalize <out>

A part is kept once across shards and sources: same ABC id or same geometry hash as an earlier kept
part → skipped:duplicate_cross (ABC rows come first, so the ABC copy is the one kept). Splits are
90/5/5 by a hash of the ABC id, so every view and every source of a part lands in the same split.
DeepCAD ids are taken to be ABC ids; EXPORT.md records whether that held on the pilot.
"""
import argparse
import csv
import zlib
from pathlib import Path

FIELDS = ["source", "id", "abc_id", "hash", "status", "split"]
SOURCES = ["abc", "deepcad"]  # order = priority when the same part appears twice


def split_of(abc_id: str) -> str:
    k = zlib.crc32(abc_id.encode()) % 100
    return "train" if k < 90 else "val" if k < 95 else "test"


def finalize(out) -> Path:
    out = Path(out)
    rows = []
    for src in SOURCES:
        for index in sorted((out / src).glob("index_*.csv")):
            with open(index) as f:
                rows += [dict(r, source=src) for r in csv.DictReader(f)]
    rows.sort(key=lambda r: (SOURCES.index(r["source"]), r["id"]))
    kept_ids, kept_hashes, result = set(), set(), []
    for r in rows:
        status, split = r["status"], ""
        if status == "ok":
            if r["id"] in kept_ids or r["hash"] in kept_hashes:
                status = "skipped:duplicate_cross"
            else:
                kept_ids.add(r["id"])
                kept_hashes.add(r["hash"])
                split = split_of(r["id"])
        result.append({"source": r["source"], "id": r["id"], "abc_id": r["id"], "hash": r["hash"],
                       "status": status, "split": split})
    path = out / "parts.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(result)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    print(finalize(ap.parse_args().out))


if __name__ == "__main__":
    main()
