"""Writes the reference cases in fixtures/reference/ from the Python version of TopoloGUI.

Needs FEniCSx (from conda-forge: fenics-dolfinx=0.11 mpich petsc4py h5py scipy meshio) and a checkout of
Grumium/topologui (branch master) with its submodule; it is not needed to build or test this repository. The format is described in fixtures/README.md.

    python reference/export.py <topologui> <case> [...]            small cases: problem, history and final design
    mpirun -n 10 python reference/export.py <topologui> <case>     large cases: history only
"""

import contextlib
import json
import os
import subprocess
import sys

import numpy as np
from mpi4py import MPI

TOPOLOGUI, *CASES = sys.argv[1:]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "reference")
sys.path[:0] = [TOPOLOGUI, os.path.join(TOPOLOGUI, "scripts"), os.path.join(TOPOLOGUI, "external", "fenitop")]

import dolfinx  # noqa: E402
import baseline_record  # noqa: E402
import fenitop.fem  # noqa: E402
import fenitop.topopt  # noqa: E402
from dolfinx.fem.petsc import assemble_vector  # noqa: E402
from dolfinx.mesh import CellType, create_box, create_rectangle  # noqa: E402

comm = MPI.COMM_WORLD
tests = baseline_record._load_test_module()
engine = tests.topopt
problem = {}  # what the engine handed to its linear solver

_LinearProblem = fenitop.fem.LinearProblem


def _capture(u, lam, lhs, rhs, l_vec, spring_vec, bcs, *args, **kwargs):
    copy = lambda v: None if v is None else getattr(v, "x", v).array.copy()  # noqa: E731
    problem.update(rhs=rhs, bcs=bcs, l_vec=copy(l_vec), springs=copy(spring_vec))
    return _LinearProblem(u, lam, lhs, rhs, l_vec, spring_vec, bcs, *args, **kwargs)


fenitop.fem.LinearProblem = _capture

BLOCK = [[0, 0, 0], [4, 8, 4]]
BLOCK_CELLS = [8, 16, 8]


def nowhere(x):
    return np.full(x.shape[1], False)


def block(cell_type, solid=nowhere, void=nowhere, loads=None, conservatism=1.0):
    """A block, clamped at y = 0, pulled down over the whole face y = 8. `solid` and `void` are zones, by the centers of the cells.
    `loads` replaces that load: traction, place and direction of each."""
    loads = loads or [((0, 0, -0.2), lambda x: np.isclose(x[1], 8), {"mode": "fixed"})]
    fem = {
        "mesh": create_box(comm, BLOCK, BLOCK_CELLS, cell_type),
        "mesh_serial": create_box(MPI.COMM_SELF, BLOCK, BLOCK_CELLS, cell_type),
        "young's modulus": 100,
        "poisson's ratio": 0.25,
        "disp_bc": lambda x: np.isclose(x[1], 0),
        "traction_bcs": [[traction, place] for traction, place, _ in loads],
        "direction_modes": [direction for *_, direction in loads],
        "body_force": (0, 0, 0),
        "quadrature_degree": 2,
        "petsc_options": {},
    }
    opt = {
        "max_iter": 1, "opt_tol": 1e-5, "vol_frac": 0.3, "solid_zone": solid, "void_zone": void, "penalty": 3.0,
        "epsilon": 1e-6, "filter_radius": 0.8, "beta_interval": 50, "beta_max": 128, "use_oc": True, "move": 0.02,
        "opt_compliance": True, "direction_kappa": conservatism,
    }
    return lambda **_: tests.topopt(fem, opt)


TURNING = [
    ((0, 0, -0.1), lambda x: np.isclose(x[1], 8) & (x[2] > 1.9), {"mode": "fixed"}),
    ((0, 0, -0.2), lambda x: np.isclose(x[1], 8) & (x[2] < 2.1), {"mode": "any"}),
    ((0, 0.1, -0.2), lambda x: np.isclose(x[2], 4) & (x[1] > 3.9) & (x[1] < 6.1), {"mode": "yz", "direction_angle": 40}),
]


def standard(name, resolution=None):
    """A case of topologui/scripts/test_fenitop.py."""
    if resolution is None:
        return tests.AVAILABLE_TESTS[name]

    def run(**kwargs):
        tests.MESH_RESOLUTIONS[name]["coarse"] = resolution  # here, not earlier: two cases may share the name
        tests.AVAILABLE_TESTS[name](mesh_quality="coarse", **kwargs)

    return run


# No prisms: the Python version cannot compute them (dolfinx: "Multiple facet types in mesh").
# name: (problem, iterations, β interval, store the arrays, about)
TABLE = {
    "beam_2d": (standard("beam_2d", [60, 20]), 80, 10, True, "2D cantilever, optimality criteria, up to β = 128"),
    "mechanism_2d": (standard("mechanism_2d", [40, 40]), 60, 20, True, "compliant mechanism, MMA, springs per node, zones"),
    "block_hex": (block(CellType.hexahedron), 60, 8, True, "3D block of hexahedra, up to β = 128"),
    "block_tet": (block(CellType.tetrahedron), 60, 8, True, "the same block of tetrahedra"),
    "block_zones": (
        block(CellType.hexahedron, solid=lambda x: x[1] > 7, void=lambda x: (abs(x[0] - 2) < 1) & (abs(x[1] - 4) < 1)),
        60, 8, True, "block_hex with its loaded end kept solid and a square hole kept void",
    ),
    "block_directions": (
        block(CellType.hexahedron, loads=TURNING, conservatism=0.8), 60, 8, True,
        "block_hex with three loads: one fixed, one in any direction, one that turns in the yz plane by up to 40 degrees",
    ),
    "beam_3d_24": (standard("beam_3d", [24, 72, 24]), 80, 10, False, "the example beam_3d, 24 x 72 x 24 cells"),
    "beam_3d_48": (standard("beam_3d", [48, 144, 48]), 80, 10, False, "the example beam_3d, 48 x 144 x 48 cells"),
    "shell_3d": (standard("shell_3d"), 10, 50, False, "meshes/shell_3d.xdmf of Grumium/fenitop; only the first iterations are reproducible"),
}


def commit(path):
    return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def export(name):
    run, iterations, beta_interval, with_arrays, about = TABLE[name]
    assert not with_arrays or comm.size == 1, "cases with arrays are exported by one process"
    case = {"about": about}
    arrays = {}

    def hook(fem, opt, **_):
        opt.update(max_iter=iterations, beta_interval=beta_interval, opt_tol=1e-12)  # never converged
        # Direct where possible: the reference should carry no solver error.
        dim = fem["mesh"].topology.dim
        direct = {"ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
        fem["petsc_options"] = direct if with_arrays else {"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1e-10}
        history, fields = [], {}

        def on_setup(u, rho, rho_phys, *_):
            fields.update(u=u, rho=rho, physical=rho_phys)

        def on_iteration(_i, compliance, volume, change):
            history.append([compliance, volume, change])

        engine(fem, opt, on_setup=on_setup, on_iteration=on_iteration)
        cells = fem["mesh"].topology.index_map(dim).size_global
        case.update(
            cell=fem["mesh"].topology.cell_name(), cells=cells,
            E=fem["young's modulus"], nu=fem["poisson's ratio"],
            **{k: opt[k] for k in ("vol_frac", "penalty", "epsilon", "filter_radius", "beta_interval", "beta_max", "use_oc", "move", "opt_compliance")},
            **({} if opt["opt_compliance"] else {"compliance_bound": opt["compliance_bound"]}),
            history_columns=["compliance", "volume", "change"], history=history,
        )
        if not with_arrays:
            return
        V, S = fields["u"].function_space, fields["physical"].function_space
        # One numbering for everything: the nodes of the displacement. The density's own numbering is mapped onto it.
        cell_nodes = V.dofmap.list
        to_density = np.empty(V.dofmap.index_map.size_local, int)
        to_density[cell_nodes.ravel()] = S.dofmap.list.ravel()
        fixed = np.zeros(len(to_density) * dim, np.uint8)
        for bc in problem["bcs"]:
            fixed[bc.dof_indices()[0]] = 1
        centers = fields["rho"].function_space.tabulate_dof_coordinates().T
        zones = np.where(opt["solid_zone"](centers), 1, np.where(opt["void_zone"](centers), 2, 0))
        arrays.update(
            nodes=V.tabulate_dof_coordinates()[:, :dim].astype("<f8"),
            cells=cell_nodes.astype("<u4"),
            fixed=fixed.reshape(-1, dim),
            load=assemble_vector(dolfinx.fem.form(problem["rhs"])).array.reshape(-1, dim).astype("<f8"),
            zones=zones.astype(np.uint8),
            design=fields["rho"].x.array[fields["rho"].function_space.dofmap.list.ravel()].astype("<f8"),
            physical=fields["physical"].x.array[to_density].astype("<f8"),
        )
        turning = [i for i, mode in enumerate(opt["direction_modes"]) if mode != "fixed"]
        if turning:
            case["conservatism"] = opt["direction_kappa"]
            case["turning"] = []
            for i in turning:
                force, mode = np.array(fem["traction_bcs"][i][0], float), fem["direction_modes"][i]
                # The basis loads of one force lie along the axes and differ in nothing else.
                first = 1 + sum(2 if m in fenitop.fem.PLANE_AXES else dim for m in opt["direction_modes"][:i] if m != "fixed")
                basis = assemble_vector(dolfinx.fem.form(opt["direction_rhs"][first])).array.reshape(-1, dim)
                arrays[f"spread_{len(case['turning'])}"] = (basis.sum(1) / np.linalg.norm(force)).astype("<f8")
                case["turning"].append({"force": force.tolist(), **mode})
        for key in ("springs", "l_vec"):
            if problem.get(key) is not None:
                arrays["output_load" if key == "l_vec" else key] = problem[key].reshape(-1, dim).astype("<f8")

    tests.topopt = hook
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        run(max_iter=iterations)
    if comm.rank != 0:
        return
    case["from"] = {
        "topologui": commit(TOPOLOGUI), "fenitop": commit(os.path.join(TOPOLOGUI, "external", "fenitop")),
        "dolfinx": dolfinx.__version__, "processes": comm.size,
    }
    case["arrays"], offset = {}, 0
    for key, value in arrays.items():
        case["arrays"][key] = {"type": value.dtype.name, "shape": list(value.shape), "offset": offset}
        offset += value.nbytes
    os.makedirs(OUT, exist_ok=True)
    if arrays:
        with open(os.path.join(OUT, f"{name}.bin"), "wb") as f:
            for value in arrays.values():
                f.write(np.ascontiguousarray(value).tobytes())
    history = case.pop("history")
    text = json.dumps(case, indent=1)[:-2] + ',\n "history": [\n' + ",\n".join("  " + json.dumps(h) for h in history) + "\n ]\n}\n"
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        f.write(text)
    print(f"{name}: {case['cells']} cells, {len(history)} iterations, compliance {history[0][0]:.8g} -> {history[-1][0]:.8g}, {offset} bytes")


for case_name in CASES:
    export(case_name)
