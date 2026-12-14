"""DeepCAD JSON construction sequences → STEP files, so the drawing exporter can read them.

    python -m cad_trials.drawings.deepcad_step <cad_json dir> <out> [--sample 10000] [--shard K --nshards N]

The solid builder is DeepCAD's own (cadlib/visualize.py: create_CAD and helpers), ported line for line
from pythonOCC to OCP so it runs in the same environment as the exporter. Like DeepCAD's
utils/export2step.py, each sequence is normalized with CADSequence.normalize() first. Writes
<out>/<id>.step and appends one row per file to <out>/convert_<shard>.csv; existing STEP files are
kept, so a rerun resumes.
"""
import argparse
import csv
import json
import random
from copy import copy
from pathlib import Path

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.IFSelect import IFSelect_RetDone
from OCP.Message import Message, Message_Gravity
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Vec

from .deepcad_cadlib.curves import Arc, Circle, Line
from .deepcad_cadlib.extrude import EXTENT_TYPE, EXTRUDE_OPERATIONS, CADSequence

FIELDS = ["id", "source_path", "status"]


# --- port of DeepCAD cadlib/visualize.py (create_CAD and helpers) --------------------------------

def create_CAD(cad_seq):
    body = create_by_extrude(cad_seq.seq[0])
    for extrude_op in cad_seq.seq[1:]:
        new_body = create_by_extrude(extrude_op)
        if extrude_op.operation in (EXTRUDE_OPERATIONS.index("NewBodyFeatureOperation"),
                                    EXTRUDE_OPERATIONS.index("JoinFeatureOperation")):
            body = BRepAlgoAPI_Fuse(body, new_body).Shape()
        elif extrude_op.operation == EXTRUDE_OPERATIONS.index("CutFeatureOperation"):
            body = BRepAlgoAPI_Cut(body, new_body).Shape()
        elif extrude_op.operation == EXTRUDE_OPERATIONS.index("IntersectFeatureOperation"):
            body = BRepAlgoAPI_Common(body, new_body).Shape()
    return body


def create_by_extrude(extrude_op):
    profile = copy(extrude_op.profile)  # copy so extrude_op is not changed
    profile.denormalize(extrude_op.sketch_size)
    sketch_plane = copy(extrude_op.sketch_plane)
    sketch_plane.origin = extrude_op.sketch_pos
    face = create_profile_face(profile, sketch_plane)
    normal = gp_Dir(*extrude_op.sketch_plane.normal)
    ext_vec = gp_Vec(normal).Multiplied(extrude_op.extent_one)
    body = BRepPrimAPI_MakePrism(face, ext_vec).Shape()
    if extrude_op.extent_type == EXTENT_TYPE.index("SymmetricFeatureExtentType"):
        body_sym = BRepPrimAPI_MakePrism(face, ext_vec.Reversed()).Shape()
        body = BRepAlgoAPI_Fuse(body, body_sym).Shape()
    if extrude_op.extent_type == EXTENT_TYPE.index("TwoSidesFeatureExtentType"):
        ext_vec = gp_Vec(normal.Reversed()).Multiplied(extrude_op.extent_two)
        body_two = BRepPrimAPI_MakePrism(face, ext_vec).Shape()
        body = BRepAlgoAPI_Fuse(body, body_two).Shape()
    return body


def create_profile_face(profile, sketch_plane):
    origin = gp_Pnt(*map(float, sketch_plane.origin))
    normal = gp_Dir(*map(float, sketch_plane.normal))
    x_axis = gp_Dir(*map(float, sketch_plane.x_axis))
    gp_face = gp_Pln(gp_Ax3(origin, normal, x_axis))
    all_loops = [create_loop_3d(loop, sketch_plane) for loop in profile.children]
    topo_face = BRepBuilderAPI_MakeFace(gp_face, all_loops[0])
    for loop in all_loops[1:]:
        topo_face.Add(TopoDS.Wire_s(loop.Reversed()))  # OCP returns a TopoDS_Shape
    return topo_face.Face()


def create_loop_3d(loop, sketch_plane):
    topo_wire = BRepBuilderAPI_MakeWire()
    for curve in loop.children:
        topo_edge = create_edge_3d(curve, sketch_plane)
        if topo_edge is None:  # omitted
            continue
        topo_wire.Add(topo_edge)
    return topo_wire.Wire()


def create_edge_3d(curve, sketch_plane):
    if isinstance(curve, Line):
        if np.allclose(curve.start_point, curve.end_point):
            return None
        topo_edge = BRepBuilderAPI_MakeEdge(point_local2global(curve.start_point, sketch_plane),
                                            point_local2global(curve.end_point, sketch_plane))
    elif isinstance(curve, Circle):
        center = point_local2global(curve.center, sketch_plane)
        axis = gp_Dir(*map(float, sketch_plane.normal))
        topo_edge = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(center, axis), abs(float(curve.radius))))
    elif isinstance(curve, Arc):
        arc = GC_MakeArcOfCircle(point_local2global(curve.start_point, sketch_plane),
                                 point_local2global(curve.mid_point, sketch_plane),
                                 point_local2global(curve.end_point, sketch_plane)).Value()
        topo_edge = BRepBuilderAPI_MakeEdge(arc)
    else:
        raise NotImplementedError(type(curve))
    return topo_edge.Edge()


def point_local2global(point, sketch_plane):
    g = point[0] * sketch_plane.x_axis + point[1] * sketch_plane.y_axis + sketch_plane.origin
    return gp_Pnt(*map(float, g))


# --- conversion driver ----------------------------------------------------------------------------

def json_to_solid(json_path: Path):
    """Build the shape the way DeepCAD's export2step.py does (normalize, then create_CAD).

    Returns None when DeepCAD's parser finds no extrusions in the file.
    """
    with open(json_path) as f:
        cad_seq = CADSequence.from_dict(json.load(f))
    if not cad_seq.seq:
        return None
    cad_seq.normalize()
    return create_CAD(cad_seq)


class EmptySequence(Exception):
    pass


def _quiet_occ():
    """Stop Open Cascade printing a statistics block for every STEP file written."""
    for printer in Message.DefaultMessenger_s().Printers():
        printer.SetTraceLevel(Message_Gravity.Message_Fail)


def _write_step(shape, path: Path):
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_RetDone:
        raise IOError(f"STEP write failed: {path}")


def convert_dir(src, out, sample: int = 0, seed: int = 0, shard: int = 0, nshards: int = 1):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _quiet_occ()
    files = sorted(src.rglob("*.json"))
    if sample:
        files = sorted(random.Random(seed).sample(files, min(sample, len(files))))
    index = out / f"convert_{shard:02d}.csv"
    done = set()
    if index.exists():
        with open(index) as f:
            done = {r["id"] for r in csv.DictReader(f)}
    new_file = not index.exists()
    with open(index, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for p in files[shard::nshards]:
            if p.stem in done:
                continue
            try:
                shape = json_to_solid(p)
                if shape is None:
                    raise EmptySequence
                if not BRepCheck_Analyzer(shape).IsValid():
                    status = "failed:invalid"
                else:
                    _write_step(shape, out / f"{p.stem}.step")
                    status = "ok"
            except EmptySequence:
                status = "failed:empty_sequence"
            except Exception as exc:  # one bad sequence must not stop the shard
                status = f"failed:{type(exc).__name__}"
            writer.writerow({"id": p.stem, "source_path": str(p), "status": status})
            f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="DeepCAD cad_json folder (searched recursively)")
    ap.add_argument("out")
    ap.add_argument("--sample", type=int, default=0, help="convert a random N of the files (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    convert_dir(a.src, a.out, a.sample, a.seed, a.shard, a.nshards)


if __name__ == "__main__":
    main()
