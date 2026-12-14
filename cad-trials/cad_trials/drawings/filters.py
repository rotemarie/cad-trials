"""Loading a STEP part and deciding whether it is worth drawing."""
import hashlib
from collections import Counter
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def _subshapes(shape, kind):
    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def load_part(step_path: Path):
    """(solid, "ok") or (None, reason) with reason in load_failed | no_solid | multi_body."""
    if not Path(step_path).is_file():
        return None, "load_failed"
    try:
        reader = STEPControl_Reader()
        if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
            return None, "load_failed"
        reader.TransferRoots()
        shape = reader.OneShape()
    except Exception:
        return None, "load_failed"
    if shape is None or shape.IsNull():
        return None, "load_failed"
    solids = _subshapes(shape, TopAbs_SOLID)
    if not solids:
        return None, "no_solid"
    if len(solids) > 1:
        return None, "multi_body"
    return TopoDS.Solid_s(solids[0]), "ok"


def _face_types(shape):
    return [BRepAdaptor_Surface(TopoDS.Face_s(f)).GetType() for f in _subshapes(shape, TopAbs_FACE)]


def is_trivial(shape) -> bool:
    """A plain box (≤ 6 faces, all planar) or a shape with ≤ 3 faces (e.g. a plain cylinder)."""
    types = _face_types(shape)
    return len(types) <= 3 or (len(types) <= 6 and all(t == GeomAbs_Plane for t in types))


def geometry_hash(shape) -> str:
    """Hash of size-independent geometry summaries; call on a normalized shape."""
    vol, area = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, vol)
    BRepGProp.SurfaceProperties_s(shape, area)
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    x0, y0, z0, x1, y1, z1 = b.Get()
    dims = sorted([x1 - x0, y1 - y0, z1 - z0])
    faces = sorted(Counter(str(t) for t in _face_types(shape)).items())
    key = f"{vol.Mass():.6f}|{area.Mass():.6f}|{[round(d, 6) for d in dims]}|{faces}"
    return hashlib.sha1(key.encode()).hexdigest()
