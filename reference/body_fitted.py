# /// script
# requires-python = "==3.12.*"
# dependencies = ["gmsh==5.0.0", "scikit-fem==12.0.2", "pypardiso==0.4.7", "mkl==2026.3.0", "numpy==2.5.5", "scipy==1.18.1"]
# ///
"""Solutions of solid parts on meshes that follow their shape, to check the grid of cubes against.

Writes fixtures/reference/solid_<part>.json and fixtures/geometry/<part>.stl; the format is described in fixtures/README.md.
Independent of the Python version of TopoloGUI: Gmsh makes the meshes, scikit-fem the equations, MKL Pardiso solves them.

    uv run reference/body_fitted.py [part ...]

On a bare Ubuntu machine Gmsh also needs: apt install libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 libgl1
"""

import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

import gmsh
import numpy as np
import pypardiso
import scipy.sparse as sp
from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, LinearForm, MeshTet1, MeshTet2

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
SEGMENTS = 360  # per full circle in the STL: the volume is 5e-5 off
FINEST = 0.05  # size at a clamped edge relative to the rest of the mesh: the stress is singular there
ORDER = 1.5  # of the error that these edges leave; the exponent of the displacement at a clamped right angle is about 0.76
LIMIT = 2e-3  # for the estimated error
AXES = {"tube": 1, "plate_with_holes": 2, "round_cantilever": 1}  # along which each profile is moved
occ = gmsh.model.occ


def tube():
    """Along y, held at y = 0, sheared at y = 30."""
    outer, inner = occ.addCylinder(5, 0, 5, 0, 30, 0, 4.5), occ.addCylinder(5, 0, 5, 0, 30, 0, 2.5)
    occ.cut([(3, outer)], [(3, inner)])
    return lambda c, kind: "held" if c[1] < 1e-6 else "loaded" if c[1] > 30 - 1e-6 else None


def plate_with_holes():
    """60 x 30 x 6, held in the left hole, pulled in the right one; a third hole off the axis bends it."""
    plate = occ.addRectangle(0, 0, 0, 60, 30)
    holes = [(2, occ.addDisk(x, y, 0, r, r)) for x, y, r in [(12, 15, 5), (48, 15, 4), (30, 10, 4)]]
    face, _ = occ.cut([(2, plate)], holes)
    occ.extrude(face, 0, 0, 6)
    return lambda c, kind: {12: "held", 48: "loaded"}.get(round(c[0])) if kind != "Plane" else None


def round_cantilever():
    """46 x 10 x 12 along x, held at x = 0, the end a half cylinder that carries the load."""
    p = [occ.addPoint(x, 0, z) for x, z in [(0, 0), (40, 0), (46, 6), (40, 12), (0, 12)]]
    loop = [occ.addLine(p[0], p[1]), occ.addCircleArc(p[1], p[2], p[3], center=False), occ.addLine(p[3], p[4]), occ.addLine(p[4], p[0])]
    occ.extrude([(2, occ.addPlaneSurface([occ.addCurveLoop(loop)]))], 0, 10, 0)
    return lambda c, kind: "loaded" if kind != "Plane" else "held" if c[0] < 1e-6 else None


STEEL = {"young": 210000.0, "poisson": 0.3}
# Shape, material, force and what it is meant for, exact volume, mesh sizes from coarse to fine.
PARTS = {
    "tube": (tube, {"young": 100.0, "poisson": 0.25}, [0.0, 0.0, -0.1], "area", math.pi * (4.5**2 - 2.5**2) * 30, [1.2, 0.8, 0.55]),
    "plate_with_holes": (plate_with_holes, STEEL, [1000.0, 0.0, 0.0], "total", (1800 - math.pi * (25 + 16 + 16)) * 6, [1.8, 1.2, 0.8]),
    "round_cantilever": (round_cantilever, STEEL, [0.0, 0.0, -100.0], "total", (480 + math.pi * 18) * 10, [1.8, 1.2, 0.8]),
}


def build(shape):
    """Starts Gmsh with the part; the surfaces by what happens on them."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    role = shape()
    occ.synchronize()
    faces = {"held": [], "loaded": []}
    for _, s in gmsh.model.getEntities(2):
        if name := role(occ.getCenterOfMass(2, s), gmsh.model.getType(2, s)):
            faces[name].append(s)
    assert all(faces.values()), faces
    return faces


def surface(shape):
    """Triangles with corners on the part, face by face, and the numbers of those held and loaded. All parts are a flat face, moved
    straight: that face is meshed, and each piece of its outline becomes two triangles."""
    faces = build(shape)
    boxes = {s: np.array(gmsh.model.getBoundingBox(2, s)) for _, s in gmsh.model.getEntities(2) if gmsh.model.getType(2, s) == "Plane"}
    whole = np.array(gmsh.model.getBoundingBox(3, 1))
    axis = AXES[shape.__name__]
    base, top = [next(s for s, box in boxes.items() if abs(box[[axis, axis + 3]] - whole[end]).max() < 1e-3) for end in (axis, axis + 3)]
    along = np.eye(3)[axis] * round(whole[axis + 3] - whole[axis])

    gmsh.model.setVisibility(gmsh.model.getEntities(), False)
    gmsh.model.setVisibility([(2, base)], True, recursive=True)
    gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)  # few triangles inside
    outline = [c for _, c in gmsh.model.getBoundary([(2, base)], oriented=False)]
    for c in outline:
        n = 1
        if gmsh.model.getType(1, c) != "Line":
            low, high = gmsh.model.getParametrizationBounds(1, c)
            n = round(SEGMENTS * (high[0] - low[0]) / (2 * math.pi))
        gmsh.model.mesh.setTransfiniteCurve(c, n + 1)
    gmsh.model.mesh.generate(2)
    tags, points, _ = gmsh.model.mesh.getNodes()
    position = np.zeros((int(tags.max()) + 1, 3))
    position[tags] = points.reshape(-1, 3)
    flat = gmsh.model.mesh.getElementsByType(2, base)[1].reshape(-1, 3).astype(int)
    if np.cross(*(position[flat[0, 1:]] - position[flat[0, 0]])) @ along > 0:
        flat = flat[:, ::-1]  # outward
    pieces = {base: position[flat], top: position[flat[:, ::-1]] + along}
    directed = {tuple(e) for e in flat[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).tolist()}
    for c in outline:
        side = next(s for s in gmsh.model.getAdjacencies(1, c)[0] if s != base)
        ends = [e if tuple(e) in directed else e[::-1] for e in gmsh.model.mesh.getElementsByType(1, c)[1].reshape(-1, 2).tolist()]
        a, b = position[[e[0] for e in ends]], position[[e[1] for e in ends]]
        strip = np.stack([b, a, a + along, b, a + along, b + along], axis=1).reshape(-1, 3, 3)
        pieces[side] = np.vstack([pieces[side], strip]) if side in pieces else strip
    gmsh.finalize()

    numbers, count = {"held": [], "loaded": []}, 0
    for s, piece in pieces.items():
        for name in numbers:
            if s in faces[name]:
                numbers[name] += range(count, count + len(piece))
        count += len(piece)
    return np.vstack(list(pieces.values())), numbers


def write_stl(path, corners):
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    data = np.zeros(len(corners), [("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
    data["normal"], data["corners"] = normals, corners
    path.write_bytes(b"made by reference/body_fitted.py".ljust(80) + np.uint32(len(data)).tobytes() + data.tobytes())
    return float(np.linalg.det(data["corners"].astype(float)).sum() / 6)


def mesh(shape, size, finest):
    """Second-order tetrahedra whose nodes lie on the curves, smaller at the edges of the held faces."""
    faces = build(shape)
    edges = {c for s in faces["held"] for _, c in gmsh.model.getBoundary([(2, s)], oriented=False)}
    field = gmsh.model.mesh.field
    distance, sizes = field.add("Distance"), field.add("Threshold")
    field.setNumbers(distance, "CurvesList", sorted(edges))
    field.setNumber(distance, "Sampling", 400)
    for key, value in {"InField": distance, "SizeMin": size * finest, "SizeMax": size, "DistMin": 0, "DistMax": 2.5 * size}.items():
        field.setNumber(sizes, key, value)
    if finest < 1:
        field.setAsBackgroundMesh(sizes)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeMin", size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(2)

    tags, points, _ = gmsh.model.mesh.getNodes()
    position = np.zeros((int(tags.max()) + 1, 3))
    position[tags] = points.reshape(-1, 3)
    cells = gmsh.model.mesh.getElementsByType(11)[1].reshape(-1, 10).astype(int)
    sides = {n: np.vstack([gmsh.model.mesh.getElementsByType(9, s)[1].reshape(-1, 6) for s in faces[n]])[:, :3].astype(int) for n in faces}
    gmsh.finalize()

    corners, straight = np.unique(cells[:, :4], return_inverse=True)
    linear = MeshTet1(np.ascontiguousarray(position[corners].T), np.ascontiguousarray(straight.reshape(-1, 4).T))
    curved = MeshTet2.from_mesh(linear)
    n = len(corners)
    number = {}  # the node in the middle of an edge, by the numbers of its ends
    for (a, b), middle in zip([(0, 1), (1, 2), (2, 0), (3, 0), (2, 3), (1, 3)], cells[:, 4:].T):
        ends = np.sort(np.searchsorted(corners, cells[:, [a, b]]), axis=1)
        number.update(zip((ends[:, 0] * n + ends[:, 1]).tolist(), middle.tolist()))
    ends = np.sort(curved.edges, axis=0)
    places = curved.doflocs.copy()
    places[:, curved.dofs.edge_dofs[0]] = position[[number[k] for k in (ends[0] * n + ends[1]).tolist()]].T
    curved = MeshTet2(places, curved.t)

    facet = {tuple(f): i for i, f in enumerate(np.sort(curved.facets, axis=0).T.tolist())}
    sides = {name: np.array([facet[tuple(sorted(f))] for f in np.searchsorted(corners, s).tolist()]) for name, s in sides.items()}
    return curved, sides


def solve(m, sides, material, force, per):
    """Volume and compliance (force times displacement) of the part."""
    young, poisson = material["young"], material["poisson"]
    lam, mu = young * poisson / (1 + poisson) / (1 - 2 * poisson), young / 2 / (1 + poisson)
    basis, face = Basis(m, ElementTetP2(), intorder=4), FacetBasis(m, ElementTetP2(), facets=sides["loaded"], intorder=6)
    # d[i][j]: the derivative of the solution along i times that of the test function along j. One block per pair of components is
    # much faster than a form of vectors.
    d = [[BilinearForm(lambda u, v, w, i=i, j=j: u.grad[i] * v.grad[j]).assemble(basis) for j in range(3)] for i in range(3)]
    shear = mu * (d[0][0] + d[1][1] + d[2][2])
    blocks = [[lam * d[j][i] + mu * d[i][j] + (i == j) * shear for j in range(3)] for i in range(3)]
    stiffness = sp.block_array(blocks, format="csr")
    if per == "total":
        force = np.array(force) / face.dx.sum()
    area = LinearForm(lambda v, w: v).assemble(face)
    load = np.concatenate([f * area for f in force])
    free = basis.complement_dofs(basis.get_dofs(sides["held"]))
    free = np.concatenate([free + i * basis.N for i in range(3)])
    k, f = sp.csr_matrix(stiffness[free][:, free]), load[free]
    solver = pypardiso.PyPardisoSolver(mtype=2)
    u = solver.solve(sp.triu(k, format="csr"), f)
    solver.free_memory(everything=True)
    residual = np.linalg.norm(k @ u - f) / np.linalg.norm(f)
    assert residual < 1e-9, residual
    return {"nodes": int(basis.N), "tetrahedra": m.t.shape[1], "volume": rounded(basis.dx.sum()), "compliance": rounded(f @ u)}


def rounded(x):
    """The last digits depend on the processor and its threads."""
    return float(f"{x:.8g}")


def converged(results):
    """The value the three sizes run to, and all that is still missing on the finest one as the estimate of its error."""
    (h1, c1), (h2, c2) = [(r["size"], r["compliance"]) for r in results[-2:]]
    limit = c2 + (c2 - c1) / ((h1 / h2) ** ORDER - 1)
    return {"compliance": rounded(limit), "relative_error": float(f"{abs(limit - c2) / limit:.1e}")}


def main(names):
    for name in names or PARTS:
        shape, material, force, per, volume, sizes = PARTS[name]
        corners, numbers = surface(shape)
        stl_volume = write_stl(FIXTURES / "geometry" / f"{name}.stl", corners)
        assert abs(stl_volume / volume - 1) < 1e-4, (stl_volume, volume)
        if name == "tube":  # the first values, on meshes of one size
            for size, known in [(1.2, 6.4769), (0.8, 6.4827)]:
                got = solve(*mesh(shape, size, 1), material, force, per)["compliance"]
                print(f"tube, size {size} everywhere: {got} instead of {known}, {got / known - 1:+.3%}", flush=True)
                assert abs(got / known - 1) < 1e-3
        results = []
        for size in sizes:
            results.append({"size": size, **solve(*mesh(shape, size, FINEST), material, force, per)})
            print(name, results[-1], flush=True)
        best = converged(results)
        print(name, best, len(corners), "triangles", flush=True)
        assert best["relative_error"] < LIMIT
        case = {
            "surface": f"geometry/{name}.stl",
            "material": material,
            "conditions": [
                {"type": "fixed", "triangles": numbers["held"], "components": [True, True, True]},
                {"type": "force", "triangles": numbers["loaded"], "force": force, "per": per},
            ],
            "volume": rounded(volume),
            "surface_volume": rounded(stl_volume),
            **best,
            "meshes": results,
            "finest": FINEST,
            "versions": {p: version(p) for p in ["gmsh", "scikit-fem", "pypardiso", "mkl", "numpy", "scipy"]},
        }
        lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in case.items())
        (FIXTURES / "reference" / f"solid_{name}.json").write_text(f"{{\n{lines}\n}}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
