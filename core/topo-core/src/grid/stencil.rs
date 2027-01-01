//! The matrices of the coarser grids: for each node its 27 neighbors, in single precision.

use super::elasticity::BLOCK;
use super::layout::{Field, Lanes, Layout};
use super::multigrid::{Full, invert};
use crate::job::{JobError, try_vec};
use crate::pool::{Parts, Pool};
use crate::vector::slices_mut;
use std::simd::f32x8;

const STENCIL: usize = 243;
/// Among the 27 neighbors of a node, the node itself
const ITSELF: usize = 13;

/// Where nothing holds the part, the blocks of a node add up to 0, but not exactly once they are rounded. In a slender
/// part this error is larger than the resistance to bending. So their sum before rounding is kept as well, and only
/// motions relative to the node itself are multiplied with the blocks.
#[derive(Default)]
pub struct Stencil {
    /// For each row of nodes [`STENCIL`] rows: neighbor · 9 + row of the block · 3 + column.
    pub blocks: Vec<f32>,
    /// For each row of nodes nine rows: row of the block · 3 + column.
    pub sums: Vec<f32>,
}

impl Stencil {
    pub fn new(layout: &Layout) -> Result<Self, JobError> {
        let nodes = layout.row * layout.rows();
        Ok(Self {
            blocks: try_vec(0.0, STENCIL * nodes)?,
            sums: try_vec(0.0, 9 * nodes)?,
        })
    }

    /// Empty, for [`assemble`].
    pub fn cleared(&mut self) -> [Parts<'_, f32>; 2] {
        [&mut self.blocks, &mut self.sums].map(|values| {
            values.fill(0.0);
            Parts::new(values)
        })
    }
}

/// Adds the matrix of the cell `at` to the blocks and sums of its nodes.
///
/// # Safety
/// Nobody else may use the rows of nodes around the cell at the same time.
pub unsafe fn assemble(layout: &Layout, [blocks, sums]: &[Parts<'_, f32>; 2], at: [usize; 3], k: &Full) {
    let row = layout.row;
    for p in 0..8 {
        let side = |corner: usize, d: usize| corner >> d & 1;
        let w = at[1] + side(p, 1) + (layout.cells[1] + 1) * (at[2] + side(p, 2));
        // SAFETY: the caller has these rows for itself, and only one part of each is alive at a time.
        let to = unsafe { blocks.part(STENCIL * row * w, STENCIL * row) };
        // SAFETY: as above
        let sums = unsafe { sums.part(9 * row * w, 9 * row) };
        for r in 0..3 {
            for c in 0..3 {
                let sum: f64 = (0..8).map(|q| k[3 * p + r][3 * q + c]).sum();
                sums[(r * 3 + c) * row + at[0] + side(p, 0)] += sum as f32;
            }
        }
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

pub fn multiply(pool: &Pool, layout: &Layout, Stencil { blocks, sums }: &Stencil, x: &Field<f32>, y: &mut Field<f32>) {
    let row = layout.row;
    assert_eq!(blocks.len(), STENCIL * row * layout.rows());
    assert!(x.iter().chain(&*y).all(|values| values.len() == layout.len));
    let y = slices_mut(y).map(Parts::new);
    layout.node_rows(pool, &|w, j, k| {
        let first = layout.node(0, j, k);
        // SAFETY: every item has its own row.
        let mut y = y.each_ref().map(|y| unsafe { y.part(first, row) });
        // Their nine rows of the matrix, and where the row of x shifted to them starts.
        let mut near = [(&[][..], 0); 26];
        let mut count = 0;
        for n in (0..27).filter(|n| *n != ITSELF) {
            let (dy, dz) = (n / 3 % 3, n / 9);
            let inside = |at: usize, step: usize, cells: usize| (1..=cells + 1).contains(&(at + step));
            if inside(j, dy, layout.cells[1]) && inside(k, dz, layout.cells[2]) {
                let blocks = &blocks[(STENCIL * w + 9 * n) * row..][..9 * row];
                let start = layout.node(n % 3, j + dy, k + dz) + layout.node(0, 0, 0) - layout.node(1, 1, 1);
                near[count] = (blocks, start);
                count += 1;
            }
        }
        let own = &blocks[(STENCIL * w + 9 * ITSELF) * row..][..9 * row];
        let sums = &sums[9 * w * row..][..9 * row];
        for i in (0..=layout.cells[0]).step_by(8) {
            // Beside the part the rows are empty, and with them their diagonal.
            let diagonal = [0, 4, 8].map(|entry| f32x8::load(&own[entry * row + i..]));
            if diagonal == [f32x8::splat(0.0); 3] {
                y.iter_mut().for_each(|y| y[i..i + 8].fill(0.0));
                continue;
            }
            let here = x.each_ref().map(|x| f32x8::load(&x[first + i..]));
            let mut sum: [f32x8; 3] = std::array::from_fn(|r| {
                let [x, y, z] = [0, 1, 2].map(|c| f32x8::load(&sums[(3 * r + c) * row + i..]) * here[c]);
                x + y + z
            });
            for (blocks, start) in &near[..count] {
                for (c, x) in x.iter().enumerate() {
                    // SAFETY: i + 8 ≤ row. The row at `start` lies inside x: it is the row of a node, at most one place
                    // to the left or right, and an array has eight unused places at both ends.
                    let x = unsafe { f32x8::read(x.as_ptr().add(start + i)) } - here[c];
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
pub fn invert_diagonal(pool: &Pool, layout: &Layout, Stencil { blocks, .. }: &Stencil, inverse: &mut [f32]) {
    for k in 0..=layout.cells[2] {
        for j in 0..=layout.cells[1] {
            let w = j + (layout.cells[1] + 1) * k;
            for (entry, (r, c)) in BLOCK.into_iter().enumerate() {
                let from = (STENCIL * w + 9 * ITSELF + 3 * r + c) * layout.row;
                let to = entry * layout.len + layout.node(0, j, k);
                let to = &mut inverse[to..=to + layout.cells[0]];
                to.copy_from_slice(&blocks[from..=from + layout.cells[0]]);
                if r == c {
                    to.iter_mut().filter(|x| **x == 0.0).for_each(|x| *x = 1.0);
                }
            }
        }
    }
    invert(pool, inverse);
}
