//! The cells of a grid that belong to a part, as a mesh of its own.

use super::shape::{Layers, Shape};
use super::{in_part, shares};
use crate::Surface;
use crate::memory::{CHUNK, push};
use crate::scan::bad;
use topo_core::discretization::{CellKind, Grid, Mesh, number, place as place_of};
use topo_core::job::{Context, JobError, try_vec};
use topo_core::pool::Parts;

/// The whole cells that lie in the part, also where they do so only partly, as [`Plan::cells`](super::Plan::cells) counts
/// them; and for each node of the mesh the one of the grid.
pub fn cubes(surface: &Surface, grid: &Grid, cx: &Context<'_>) -> Result<(Mesh, Vec<u32>), JobError> {
    cx.check_cancelled()?;
    grid.check()?;
    let shape = Shape::new(surface, cx)?;
    let layers = Layers::new(&shape, grid, cx)?;
    let mut taken = try_vec(false, grid.cell_count())?;
    let parts = Parts::new(&mut taken);
    shares::each_run(&shape, &layers, grid, cx, &|first, shares| {
        // SAFETY: every run has its own cells and comes once.
        let own = unsafe { parts.part(first, shares.len()) };
        own.iter_mut().zip(shares).for_each(|(own, s)| *own = in_part(s));
    })?;
    if !taken.contains(&true) {
        return bad("the part has no volume in this grid");
    }

    let across = grid.cells.map(|c| c + 1);
    let corners = |cell: usize| {
        let [i, j, k] = place_of(grid.cells, cell);
        [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[a, b]| number(across, [i + a, j + b, k]))
    };
    let layer = across[0] * across[1];
    let mut own = try_vec(u32::MAX, grid.node_count())?;
    for (cell, _) in taken.iter().enumerate().filter(|(_, t)| **t) {
        for n in corners(cell) {
            own[n] = 0;
            own[n + layer] = 0;
        }
    }
    let mut mesh = Mesh::default();
    let mut nodes = Vec::new();
    for (n, own) in own.iter_mut().enumerate().filter(|(_, own)| **own == 0) {
        *own = nodes.len() as u32;
        push(&mut nodes, n as u32)?;
        let at = place_of(across, n);
        push(
            &mut mesh.points,
            [0, 1, 2].map(|d| grid.origin[d] + at[d] as f64 * grid.size[d]),
        )?;
    }
    for (cell, _) in taken.iter().enumerate().filter(|(_, t)| **t) {
        if cell % CHUNK == 0 {
            cx.check_cancelled()?;
        }
        push(&mut mesh.kinds, CellKind::Hexahedron)?;
        for above in [0, layer] {
            for n in corners(cell) {
                push(&mut mesh.nodes, own[n + above])?;
            }
        }
    }
    Ok((mesh, nodes))
}
