//! The matrices of the coarser grids: for each node its 27 neighbors, in single precision.

use super::elasticity::BLOCK;
use super::layout::{Field, Lanes, Layout};
use super::multigrid::{Full, invert};
use crate::pool::{Parts, Pool};
use crate::vector::slices_mut;
use std::simd::f32x8;

pub const STENCIL: usize = 243;

/// Adds the matrix of the cell `at` to the stencils of its nodes.
///
/// # Safety
/// Nobody else may use the rows of nodes around the cell at the same time.
pub unsafe fn assemble(layout: &Layout, stencil: &Parts<'_, f32>, at: [usize; 3], k: &Full) {
    let row = layout.row;
    for p in 0..8 {
        let side = |corner: usize, d: usize| corner >> d & 1;
        let w = at[1] + side(p, 1) + (layout.cells[1] + 1) * (at[2] + side(p, 2));
        // SAFETY: the caller has these rows for itself, and only one part is alive at a time.
        let to = unsafe { stencil.part(STENCIL * row * w, STENCIL * row) };
        for q in 0..8 {
            let step = |d: usize| side(q, d) + 1 - side(p, d);
            let neighbor = step(0) + 3 * step(1) + 9 * step(2);
            for r in 0..3 {
                for c in 0..3 {
                    to[(neighbor * 9 + r * 3 + c) * row + at[0] + side(p, 0)] += k[3 * p + r][3 * q + c] as f32;
                }
            }
        }
    }
}

pub fn multiply(pool: &Pool, layout: &Layout, matrix: &[f32], x: &Field<f32>, y: &mut Field<f32>) {
    let row = layout.row;
    assert_eq!(matrix.len(), STENCIL * row * layout.rows());
    assert!(x.iter().chain(&*y).all(|values| values.len() == layout.len));
    let y = slices_mut(y).map(Parts::new);
    layout.node_rows(pool, &|w, j, k| {
        let first = layout.node(0, j, k);
        // SAFETY: every item has its own row.
        let mut y = y.each_ref().map(|y| unsafe { y.part(first, row) });
        // Their nine rows of the matrix, and where the row of x shifted to them starts.
        let mut near = [(&[][..], 0); 27];
        let mut count = 0;
        for n in 0..27 {
            let (dy, dz) = (n / 3 % 3, n / 9);
            let inside = |at: usize, step: usize, cells: usize| (1..=cells + 1).contains(&(at + step));
            if inside(j, dy, layout.cells[1]) && inside(k, dz, layout.cells[2]) {
                let blocks = &matrix[(STENCIL * w + 9 * n) * row..][..9 * row];
                let start = layout.node(n % 3, j + dy, k + dz) + layout.node(0, 0, 0) - layout.node(1, 1, 1);
                near[count] = (blocks, start);
                count += 1;
            }
        }
        let own = &matrix[(STENCIL * w + 9 * 13) * row..][..9 * row];
        for i in (0..=layout.cells[0]).step_by(8) {
            // Beside the part the rows are empty, and with them their diagonal.
            let diagonal = [0, 4, 8].map(|entry| f32x8::load(&own[entry * row + i..]));
            if diagonal == [f32x8::splat(0.0); 3] {
                y.iter_mut().for_each(|y| y[i..i + 8].fill(0.0));
                continue;
            }
            let mut sum = [f32x8::splat(0.0); 3];
            for (blocks, start) in &near[..count] {
                for (c, x) in x.iter().enumerate() {
                    // SAFETY: i + 8 ≤ row. The row at `start` lies inside x: it is the row of a node, at most one place
                    // to the left or right, and an array has eight unused places at both ends.
                    let x = unsafe { f32x8::read(x.as_ptr().add(start + i)) };
                    for (r, sum) in sum.iter_mut().enumerate() {
                        // SAFETY: `blocks` holds nine rows.
                        *sum += unsafe { f32x8::read(blocks.as_ptr().add((3 * r + c) * row + i)) } * x;
                    }
                }
            }
            for (y, sum) in y.iter_mut().zip(sum) {
                y[i..i + 8].copy_from_slice(&sum.to_array());
            }
        }
    });
}

/// Inverts the blocks on the diagonal of a stencil. A component that no cell or only fixed nodes reach has an empty
/// row; it counts as 1 here. Not in the matrix: the next level interpolates to such nodes, and would be held by them.
pub fn invert_diagonal(pool: &Pool, layout: &Layout, matrix: &[f32], inverse: &mut [f32]) {
    for k in 0..=layout.cells[2] {
        for j in 0..=layout.cells[1] {
            let w = j + (layout.cells[1] + 1) * k;
            for (entry, (r, c)) in BLOCK.into_iter().enumerate() {
                let from = (STENCIL * w + 9 * 13 + 3 * r + c) * layout.row;
                let to = entry * layout.len + layout.node(0, j, k);
                let to = &mut inverse[to..=to + layout.cells[0]];
                to.copy_from_slice(&matrix[from..=from + layout.cells[0]]);
                if r == c {
                    to.iter_mut().filter(|x| **x == 0.0).for_each(|x| *x = 1.0);
                }
            }
        }
    }
    invert(pool, inverse);
}
