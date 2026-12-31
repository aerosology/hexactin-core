"""Writes the case `shell_3d` with its arrays for `hexactine run`, and its mesh as `shell_3d.vtk` for the page `/bench/solver.html`. The mesh is `meshes/shell_3d.h5` of the public repository
Grumium/fenitop; supports and loads are those of `fixtures/examples/shell_3d.json`.

    python shell_3d.py <fenitop>/meshes/shell_3d.h5 <fixtures/reference/shell_3d.json> <folder to write to>

Needs numpy and h5py."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

mesh, reference, target = map(Path, sys.argv[1:4])
with h5py.File(mesh) as file:
    nodes = file["data0"][:].astype("<f8")
    # From the order of VTK to that of fixtures/README.md
    cells = file["data1"][:][:, [0, 1, 3, 2, 4, 5, 7, 6]].astype("<u4")

x, y, z = nodes.T
held = (z < -49) | (z > 49)
ring = np.isclose(x**2 + y**2 + z**2, 50**2) & (z > -2) & (z < 2)
tractions = [
    (ring & (x > 49.8), (0, 0.1, 0)),
    (ring & (y > 49.8), (-0.1, 0, 0)),
    (ring & (x < -49.8), (0, -0.1, 0)),
    (ring & (y < -49.8), (0.1, 0, 0)),
]

# The six sides of a cell; an outer side belongs to one cell only.
sides = np.array([[c for c in range(8) if (c >> d & 1) == end] for d in range(3) for end in range(2)])
near = np.flatnonzero((ring | held)[cells].any(axis=1))
found = defaultdict(list)
for side in cells[near][:, sides].reshape(-1, 4):
    found[tuple(sorted(side))].append(side)
outer = [s[0] for s in found.values() if len(s) == 1]

# As in FEniTop, only sides that lie wholly in the region count.
fixed = np.zeros(nodes.shape, bool)
for side in (s for s in outer if held[s].all()):
    fixed[side] = True

load = np.zeros_like(nodes)
gauss = [(1 - 3**-0.5) / 2, (1 + 3**-0.5) / 2]
for place, traction in tractions:
    for side in (s for s in outer if place[s].all()):
        for a in gauss:
            for b in gauss:
                shape = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
                along_a = np.array([b - 1, 1 - b, -b, b]) @ nodes[side]
                along_b = np.array([a - 1, -a, 1 - a, a]) @ nodes[side]
                area = np.linalg.norm(np.cross(along_a, along_b)) / 4
                load[side] += area * shape[:, None] * np.array(traction)

arrays = {"nodes": nodes, "cells": cells, "fixed": fixed.astype("u1"), "load": load}
arrays["zones"] = np.zeros(len(cells), "u1")
case, offset = json.loads(reference.read_text()), 0
names = {"f8": "float64", "u4": "uint32", "u1": "uint8"}
with open(target / "shell_3d.bin", "wb") as out:
    for name, array in arrays.items():
        kind = names[array.dtype.str[1:]]
        case["arrays"][name] = {"type": kind, "shape": array.shape, "offset": offset}
        offset += out.write(array.tobytes())
(target / "shell_3d.json").write_text(json.dumps(case, indent=1))

with h5py.File(mesh) as file, open(target / "shell_3d.vtk", "wb") as out:
    corners = file["data1"][:]
    out.write(f"# vtk DataFile Version 3.0\nshell_3d\nBINARY\nDATASET UNSTRUCTURED_GRID\nPOINTS {len(nodes)} double\n".encode())
    out.write(nodes.astype(">f8").tobytes())
    out.write(f"\nCELLS {len(corners)} {9 * len(corners)}\n".encode())
    out.write(np.insert(corners, 0, 8, axis=1).astype(">i4").tobytes())
    out.write(f"\nCELL_TYPES {len(corners)}\n".encode())
    out.write(np.full(len(corners), 12, ">i4").tobytes())
print(len(cells), "cells,", len(nodes), "nodes,", int(fixed[:, 0].sum()), "fixed, load", np.abs(load).sum(axis=0))
