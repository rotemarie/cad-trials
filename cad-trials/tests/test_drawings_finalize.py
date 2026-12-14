import csv
from collections import Counter

import pytest

from cad_trials.drawings.finalize import finalize, split_of

FIELDS = ["id", "source_path", "status", "hash", "n_front", "n_top", "n_right", "n_obl0", "n_obl1", "seconds"]


def write_index(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for pid, status, h in rows:
            w.writerow({"id": pid, "source_path": f"/x/{pid}.step", "status": status, "hash": h})


def parts(out):
    with open(out / "parts.csv") as f:
        return {(r["source"], r["id"]): r for r in csv.DictReader(f)}


def test_split_ratios():
    c = Counter(split_of(f"{i:08d}") for i in range(10000))
    assert abs(c["train"] / 10000 - 0.90) < 0.02
    assert abs(c["val"] / 10000 - 0.05) < 0.02
    assert abs(c["test"] / 10000 - 0.05) < 0.02


def test_same_abc_id_same_split_across_sources(tmp_path):
    write_index(tmp_path / "abc" / "index_00.csv", [("00000001", "ok", "h1")])
    write_index(tmp_path / "deepcad" / "index_00.csv", [("00000002", "ok", "h2")])
    finalize(tmp_path)
    p = parts(tmp_path)
    for (src, pid), r in p.items():
        assert r["split"] == split_of(pid) and r["abc_id"] == pid


def test_cross_source_duplicate_keeps_abc(tmp_path):
    write_index(tmp_path / "abc" / "index_00.csv", [("00000007", "ok", "same")])
    write_index(tmp_path / "deepcad" / "index_00.csv", [("00000007", "ok", "same"), ("00000009", "ok", "other")])
    finalize(tmp_path)
    p = parts(tmp_path)
    assert p[("abc", "00000007")]["status"] == "ok"
    assert p[("deepcad", "00000007")]["status"] == "skipped:duplicate_cross"
    assert p[("deepcad", "00000007")]["split"] == ""
    assert p[("deepcad", "00000009")]["status"] == "ok"


def test_same_abc_id_different_hash_is_still_one_part(tmp_path):
    # DeepCAD rebuilt from its command sequence may differ slightly from the ABC STEP of the same part.
    write_index(tmp_path / "abc" / "index_00.csv", [("00000007", "ok", "a")])
    write_index(tmp_path / "deepcad" / "index_00.csv", [("00000007", "ok", "b")])
    finalize(tmp_path)
    assert parts(tmp_path)[("deepcad", "00000007")]["status"] == "skipped:duplicate_cross"


def test_cross_shard_duplicate_within_source(tmp_path):
    write_index(tmp_path / "abc" / "index_00.csv", [("00000001", "ok", "h")])
    write_index(tmp_path / "abc" / "index_01.csv", [("00000002", "ok", "h")])
    finalize(tmp_path)
    p = parts(tmp_path)
    assert p[("abc", "00000001")]["status"] == "ok"
    assert p[("abc", "00000002")]["status"] == "skipped:duplicate_cross"


def test_skipped_rows_kept_without_split(tmp_path):
    write_index(tmp_path / "abc" / "index_00.csv", [("00000003", "skipped:trivial", "")])
    finalize(tmp_path)
    r = parts(tmp_path)[("abc", "00000003")]
    assert r["status"] == "skipped:trivial" and r["split"] == ""


def test_contact_sheet(tmp_path):
    cq = pytest.importorskip("cadquery")
    from cad_trials.drawings.contact_sheet import contact_sheet
    from cad_trials.drawings.export import export_shard
    steps = tmp_path / "steps"
    steps.mkdir()
    cq.Workplane().box(1, 1, 0.1).faces(">Z").workplane().hole(0.3).val().exportStep(str(steps / "plate.step"))
    export_shard(steps, tmp_path / "out", "deepcad")
    png = contact_sheet(tmp_path / "out", "deepcad", n=5)
    assert png.exists() and png.stat().st_size > 1000


def test_contact_sheet_no_parts_clear_error(tmp_path):
    from cad_trials.drawings.contact_sheet import contact_sheet
    (tmp_path / "abc").mkdir()
    with pytest.raises(ValueError, match="no exported parts"):
        contact_sheet(tmp_path, "abc")
