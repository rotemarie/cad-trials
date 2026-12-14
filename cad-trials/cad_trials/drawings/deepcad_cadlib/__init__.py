"""DeepCAD's cadlib (parsing and normalizing DeepCAD JSON construction sequences).

Copied unchanged from https://github.com/ChrisWu1997/DeepCAD at commit
f7b350790a3bce0267a5345339fd09be0250c8cb (cadlib/{curves,extrude,sketch,macro,math_utils}.py),
MIT License, Copyright (c) 2022 Rundi Wu (see LICENSE). Its OpenCASCADE builder (cadlib/visualize.py,
pythonOCC) is not copied; ../deepcad_step.py ports it to OCP.
"""
# Note: the quantization helpers (numericalize, ...) use np.int, removed in numpy 2; the JSON → solid
# path used here (from_dict, normalize, denormalize) does not call them.
