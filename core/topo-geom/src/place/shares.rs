//! How much of each cell lies in the part.
//!
//! Exact instead of sampled: seen along x, every triangle adds the volume between itself and the left end of the grid,
//! or takes it away if it faces left. For a closed surface that sums up to 1 inside and 0 outside.

use super::clip::Polygon;
use super::shape::{Layers, Shape};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};

/// A share this close to 0 or 1 is 0 or 1: the sums are exact to rounding only, and a part whose side lies on a border
/// of cells must not reach beyond it.
const ROUNDING: f64 = 1e-6;

/// Rows of cells that are computed together. A flat part has few layers, so threads share its rows.
const ROWS: usize = 32;

/// Calls `visit` with the shares of all cells, a run of neighbors at a time with the number of its first cell, in any
/// order.
pub fn each_run(
    shape: &Shape,
    layers: &Layers,
    grid: &Grid,
    cx: &Context<'_>,
    visit: &(dyn Fn(usize, &[[f32; 8]]) + Sync),
) -> Result<(), JobError> {
    let [nx, ny, nz] = grid.cells;
    let strips = ny.div_ceil(ROWS);
    let failed = Mutex::new(None);
    cx.pool.run(nz * strips, 1, &|n| {
        let (k, j) = (n / strips, n % strips * ROWS);
        let rows = j..(j + ROWS).min(ny);
        match run(shape, layers.get(k), grid, k, rows, cx) {
            Ok(shares) => visit(nx * (j + ny * k), &shares),
            Err(error) => *failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(error),
        }
    });
    match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

fn run(
    shape: &Shape,
    triangles: &[u32],
    grid: &Grid,
    k: usize,
    rows: Range<usize>,
    cx: &Context<'_>,
) -> Result<Vec<[f32; 8]>, JobError> {
    cx.check_cancelled()?;
    let [nx, ny, nz] = grid.cells;
    let mut shares = try_vec([0.0; 8], nx * rows.len())?;
    // In halves of a cell from here on.
    let (nx, ny, nz) = (2 * nx, 2 * ny, 2 * nz);
    let rows = 2 * rows.start..2 * rows.end;
    // What a triangle adds to the half cell it lies in, and to every one left of that.
    let mut sums = try_vec([0.0; 2], nx * rows.len())?;
    for up in 0..2 {
        sums.fill([0.0; 2]);
        for t in triangles {
            let corners = shape.in_grid(grid, *t).map(|p| p.map(|x| 2.0 * x));
            Polygon::new(&corners)
                .between(2, 2 * k + up, 2 * k + up + 1, nz)
                .between(1, rows.start, rows.end, ny)
                .slabs(1, ny, |j, row| {
                    // One that only touches these rows from outside adds nothing.
                    if !rows.contains(&j) {
                        return Ok(());
                    }
                    row.slabs(0, nx, |i, part| {
                        let [own, left] = &mut sums[i + nx * (j - rows.start)];
                        for [a, b, c] in part.triangles() {
                            let across = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
                            *own += 0.5 * across * ((a[0] + b[0] + c[0]) / 3.0 - i as f64);
                            *left += 0.5 * across;
                        }
                        Ok(())
                    })
                })?;
        }
        for (j, row) in sums.chunks_exact(nx).enumerate() {
            let mut right = 0.0;
            for (i, [own, left]) in row.iter().enumerate().rev() {
                let share = right + own;
                right += left;
                let share = if share < ROUNDING {
                    0.0
                } else if share > 1.0 - ROUNDING {
                    1.0
                } else {
                    share
                };
                shares[i / 2 + nx / 2 * (j / 2)][(i & 1) + 2 * (j & 1) + 4 * up] = share as f32;
            }
        }
    }
    Ok(shares)
}
