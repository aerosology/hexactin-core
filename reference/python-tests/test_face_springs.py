"""A mechanism's springs must not depend on how finely the face is meshed."""

import json

import numpy as np
import pytest
from mpi4py import MPI
from dolfinx.fem import functionspace
from dolfinx.mesh import (CellType, create_box, create_rectangle,
                          locate_entities_boundary)

from fenitop.utility import (add_face_springs, create_mechanism_vectors,
                             is_face_spring)


def _left(x):
    return np.isclose(x[0], 0.0) & (np.abs(x[1]) <= 1.5 + 1e-9)


def _right(x):
    return np.isclose(x[0], 10.0) & (np.abs(x[1]) <= 1.5 + 1e-9)


def _vectors(mesh, k_in, k_out, sym_factor=1, out_sign=1):
    V = functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,)))
    ins, outs = [_left, "x", k_in, "face"], [_right, "x", k_out, "face"]
    spring, l_vec = create_mechanism_vectors(V, ins, outs, out_sign=out_sign)
    add_face_springs(V, ins, outs, spring, l_vec,
                     lambda f: locate_entities_boundary(mesh, mesh.topology.dim - 1, f),
                     sym_factor, out_sign)
    dim = mesh.geometry.dim
    return (V.tabulate_dof_coordinates(), spring.array.reshape(-1, dim),
            l_vec.array.reshape(-1, dim))


def _rect(n, y0=-5.0, ny=None):
    return create_rectangle(MPI.COMM_SELF, [[0, y0], [10, 5]], [n, ny or n],
                            CellType.quadrilateral)


@pytest.mark.parametrize("mesh", [
    _rect(20), _rect(60), _rect(200),
    create_rectangle(MPI.COMM_SELF, [[0, -5], [10, 5]], [40, 40], CellType.triangle),
    create_box(MPI.COMM_SELF, [[0, -5, 0], [10, 5, 2]], [10, 20, 3], CellType.tetrahedron),
])
def test_total_is_the_entered_value_on_any_mesh(mesh):
    x, spring, l_vec = _vectors(mesh, 7.0, 3.0)
    left = np.isclose(x[:, 0], 0.0)
    assert spring[left, 0].sum() == pytest.approx(7.0)
    assert spring[~left, 0].sum() == pytest.approx(3.0)
    assert np.all(spring[:, 1:] == 0.0)
    # the objective is the face's mean displacement
    assert l_vec[:, 0].sum() == pytest.approx(1.0)
    assert np.all(l_vec[left] == 0.0)


def test_half_domain_carries_half_the_spring():
    _, full, l_full = _vectors(_rect(40), 7.0, 3.0)
    x, half, l_half = _vectors(_rect(40, y0=0.0, ny=20), 7.0, 3.0, sym_factor=2)
    assert half.sum() == pytest.approx(full.sum() / 2)
    assert l_half.sum() == pytest.approx(l_full.sum() / 2)
    on_plane = np.isclose(x[:, 1], 0.0) & np.isclose(x[:, 0], 0.0)
    inside = np.isclose(x[:, 1], 0.5) & np.isclose(x[:, 0], 0.0)
    assert half[on_plane, 0] == pytest.approx(half[inside, 0] / 2)


def test_output_direction_sign():
    _, _, l_vec = _vectors(_rect(20), 1.0, 1.0, out_sign=-1)
    assert l_vec.sum() == pytest.approx(-1.0)


def test_region_without_a_face_is_refused():
    mesh = _rect(20)
    V = functionspace(mesh, ("Lagrange", 1, (2,)))
    nowhere = [lambda x: np.zeros(x.shape[1], bool), "x", 1.0, "face"]
    spring, l_vec = create_mechanism_vectors(V, nowhere, nowhere)
    with pytest.raises(ValueError, match="no boundary face"):
        add_face_springs(V, nowhere, nowhere, spring, l_vec,
                         lambda f: locate_entities_boundary(mesh, 1, f))


def test_per_node_entries_keep_their_meaning():
    mesh = _rect(200)
    V = functionspace(mesh, ("Lagrange", 1, (2,)))
    inner = lambda s: (lambda x: np.isclose(x[0], s) & (x[1] < 1.5) & (x[1] > -1.5))
    for tail in ([0.2], [0.2, "node"]):
        spring, _ = create_mechanism_vectors(V, [inner(0), "x", *tail],
                                             [inner(10), "x", *tail])
        assert spring.array.sum() == pytest.approx(2 * 59 * 0.2)
    with pytest.raises(ValueError, match="per 'area'"):
        is_face_spring([None, "x", 1.0, "area"])


def test_table_round_trip_keeps_both_spellings():
    pytest.importorskip("PySide6")
    from topologui.widgets.bc_table import (bc_items_from_json,
                                            bc_items_to_full_bc_section,
                                            bc_items_to_json_updates)
    from topologui.examples.json_wrapper import _spring_stiffness
    bc = {"regions": {"a": "is_close(x[0], 0)", "b": "is_close(x[0], 10)"},
          "actuators": [{"region": "a", "force": [1.0, 0.0], "stiffness": 0.2}],
          "effectors": [{"region": "b", "face_stiffness": 11.8,
                         "objective_direction": "x"}]}
    items = bc_items_from_json(json.loads(json.dumps(bc)))
    assert [i.stiffness_per_node for i in items] == [True, False]
    for out in (bc_items_to_json_updates(items), bc_items_to_full_bc_section(items)):
        assert _spring_stiffness(out["actuators"][0]) == (0.2, "node")
        assert _spring_stiffness(out["effectors"][0]) == (11.8, "face")
        assert "face_stiffness" not in out["actuators"][0]
        assert "stiffness" not in out["effectors"][0]
