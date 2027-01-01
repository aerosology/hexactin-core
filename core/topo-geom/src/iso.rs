//! The surface of a result: where the density between the nodes of a grid passes a value, by marching cubes.
//!
//! The density counts as zero one cell outside of the grid, so the surface is always closed. Where the material reaches
//! the sides of the grid, the surface lies outside of them until it is cut with the part.

use crate::Surface;
use crate::memory::push;
use crate::scan::bad;
use crate::vector::Vec3;
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};

/// A crossing keeps this share of an edge away from its ends. A density exactly at the value would otherwise put
/// several points in one place, and triangles without an area between them.
const FROM_END: f64 = 1e-3;

const NONE: u32 = u32::MAX;

/// Its corner with the smaller coordinates, and its direction. Corners count x first, then y, then z.
type Edge = (usize, usize);

/// The corners of a side across `axis`, counterclockwise as seen from outside of the cell.
fn side(axis: usize, far: bool) -> [usize; 4] {
    let (u, v) = (1 << ((axis + 1) % 3), 1 << ((axis + 2) % 3));
    if far {
        let w = 1 << axis;
        [w, w | u, w | u | v, w | v]
    } else {
        [0, v, u | v, u]
    }
}

/// Whether two edges lie on one side of the cell. The cell behind that side may draw the line between them as well, and
/// then four triangles would meet there.
fn on_one_side((a, d): Edge, (b, e): Edge) -> bool {
    (0..3).any(|axis| axis != d && axis != e && (a ^ b) >> axis & 1 == 0)
}

/// Fills a loop with triangles that have no side inside a side of the cell.
fn fill(corners: &[Edge]) -> Option<Vec<[Edge; 3]>> {
    let [first, _, .., last] = corners else {
        return Some(vec![]);
    };
    let end = corners.len() - 1;
    (1..end).find_map(|tip| {
        if tip > 1 && on_one_side(*first, corners[tip]) || tip + 1 < end && on_one_side(corners[tip], *last) {
            return None;
        }
        let mut triangles = fill(&corners[..=tip])?;
        triangles.extend(fill(&corners[tip..])?);
        triangles.push([*first, corners[tip], *last]);
        Some(triangles)
    })
}

/// For each set of dense corners, bit by bit.
fn cases() -> Vec<Vec<[Edge; 3]>> {
    (0..256usize)
        .map(|dense| {
            // Dense corners that only meet across a side stay apart; the cell behind it decides the same.
            let mut next = [None; 24];
            for (axis, far) in [(0, false), (0, true), (1, false), (1, true), (2, false), (2, true)] {
                let around = side(axis, far);
                let is_dense = |i: usize| dense >> around[i % 4] & 1 == 1;
                let edge = |i: usize| {
                    let (a, b) = (around[i % 4], around[(i + 1) % 4]);
                    (a & b, (a ^ b).trailing_zeros() as usize)
                };
                for start in (0..4).filter(|i| !is_dense(*i) && is_dense(i + 1)) {
                    let end = (start + 1..).find(|i| !is_dense(i + 1)).unwrap_or(start);
                    let (corner, direction) = edge(start);
                    next[corner + 8 * direction] = Some(edge(end));
                }
            }
            let mut triangles = vec![];
            for at in 0..next.len() {
                let mut around = vec![];
                let mut from = at;
                while let Some(to) = next[from].take() {
                    around.push(to);
                    from = to.0 + 8 * to.1;
                }
                triangles.extend(fill(&around).expect("every loop can be filled"));
            }
            triangles
        })
        .collect()
}

/// The surface around everything denser than `level`, counterclockwise from outside; empty if nothing is. `density` has
/// a value per node.
pub fn iso_surface(grid: &Grid, density: &[f32], level: f64, cx: &Context<'_>) -> Result<Surface, JobError> {
    grid.check()?;
    if density.len() != grid.node_count() {
        return bad("the density needs one value per node of the grid");
    }
    if !density.iter().all(|x| x.is_finite()) {
        return bad("a density is not a number");
    }
    let layer = (grid.cells[0] + 1) * (grid.cells[1] + 1);
    iso_surface_of(grid, level, cx, &mut |k, values| {
        for (to, from) in values.iter_mut().zip(&density[k * layer..]) {
            *to = f64::from(*from);
        }
    })
}

/// The same for a density that `fill` gives for one layer of nodes after the other, so that not all of it has to fit in the memory.
pub(crate) fn iso_surface_of(
    grid: &Grid,
    level: f64,
    cx: &Context<'_>,
    fill: &mut dyn FnMut(usize, &mut [f64]),
) -> Result<Surface, JobError> {
    grid.check()?;
    let nodes = grid.cells.map(|c| c + 1);
    if !(level.is_finite() && level > 0.0) {
        return bad("the density of the surface must be above zero");
    }
    let mut own = try_vec(0.0, nodes[0] * nodes[1])?;
    let cases = cases();
    let [nx, ny, nz] = nodes.map(|n| n + 2);
    let layer = nx * ny;
    // Of the nodes below and above a layer of cells, and the points on the edges that start at them.
    let mut values = [try_vec(0.0, layer)?, try_vec(0.0, layer)?];
    let mut points = [try_vec([NONE; 3], layer)?, try_vec([NONE; 3], layer)?];
    let mut surface = Surface::default();
    for k in 0..nz - 1 {
        cx.check_cancelled()?;
        values.swap(0, 1);
        points.swap(0, 1);
        points[1].fill([NONE; 3]);
        values[1].fill(0.0);
        if k < nodes[2] {
            fill(k, &mut own);
            for (j, row) in own.chunks_exact(nodes[0]).enumerate() {
                values[1][nx * (j + 1) + 1..][..nodes[0]].copy_from_slice(row);
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let node = |corner: usize| (corner >> 2, i + (corner & 1) + nx * (j + (corner >> 1 & 1)));
                let value = |corner: usize| {
                    let (up, n) = node(corner);
                    values[up][n]
                };
                let dense = (0..8).fold(0, |set, c| set | usize::from(value(c) > level) << c);
                for triangle in &cases[dense] {
                    let mut corners = [0; 3];
                    for (to, (corner, d)) in corners.iter_mut().zip(triangle) {
                        let (up, n) = node(*corner);
                        let known = &mut points[up][n][*d];
                        if *known == NONE {
                            let (a, b) = (value(*corner), value(corner | 1 << d));
                            let along = ((level - a) / (b - a)).clamp(FROM_END, 1.0 - FROM_END);
                            let cell = [i, j, k];
                            let place: Vec3 = [0, 1, 2].map(|axis| {
                                let whole = (cell[axis] + (corner >> axis & 1)) as f64 - 1.0;
                                let part = if axis == *d { along } else { 0.0 };
                                grid.origin[axis] + (whole + part) * grid.size[axis]
                            });
                            if surface.points.len() >= NONE as usize {
                                return bad("the surface of the result has too many points");
                            }
                            *known = surface.points.len() as u32;
                            push(&mut surface.points, place)?;
                        }
                        *to = *known;
                    }
                    push(&mut surface.triangles, corners)?;
                }
            }
        }
    }
    Ok(surface)
}
