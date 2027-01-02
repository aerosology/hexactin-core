//! The matrices of the coarser grids: for each node its 27 neighbors, in single precision.

use super::elasticity::BLOCK;
use super::layout::{EIGHT, Field, Lanes, Layout, NOWHERE};
use super::multigrid::{Full, invert};
use crate::job::{JobError, try_vec};
use crate::pool::{Parts, Pool};
use crate::vector::slices_mut;
use std::simd::f32x8;

pub const STENCIL: usize = 243;
/// Among the 27 neighbors of a node, the node itself
const ITSELF: usize = 13;

/// Where nothing holds the part, the blocks of a node add up to 0, but not exactly once they are rounded. In a slender
/// part this error is larger than the resistance to bending. So their sum before rounding is kept as well, and only
/// motions relative to the node itself are multiplied with the blocks.
#[derive(Default)]
pub struct Stencil {
    /// For each row of nodes [`STENCIL`] rows, as long as its blocks with a place together: neighbor · 9 + row of the block · 3 + column.
    pub blocks: Vec<f32>,
    /// For each row of nodes nine rows: row of the block · 3 + column.
    pub sums: Vec<f32>,
}

impl Stencil {
    pub fn new(layout: &Layout) -> Result<Self, JobError> {
        let nodes = EIGHT * layout.node_row(layout.rows() - 1).end;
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
    for p in 0..8 {
        let side = |corner: usize, d: usize| corner >> d & 1;
        let w = at[1] + side(p, 1) + (layout.cells[1] + 1) * (at[2] + side(p, 2));
        let own = layout.node_row(w);
        let (first, row) = (EIGHT * own.start, EIGHT * own.len());
        let i = layout.node(at[0] + side(p, 0), at[1] + side(p, 1), at[2] + side(p, 2)) - layout.first_place(w);
        // SAFETY: the caller has these rows for itself, and only one part of each is alive at a time.
        let to = unsafe { blocks.part(STENCIL * first, STENCIL * row) };
        // SAFETY: as above
        let sums = unsafe { sums.part(9 * first, 9 * row) };
        for r in 0..3 {
            for c in 0..3 {
                let sum: f64 = (0..8).map(|q| k[3 * p + r][3 * q + c]).sum();
                sums[(r * 3 + c) * row + i] += sum as f32;
            }
        }
        for q in 0..8 {
            let step = |d: usize| side(q, d) + 1 - side(p, d);
            let neighbor = step(0) + 3 * step(1) + 9 * step(2);
            for r in 0..3 {
                for c in 0..3 {
                    to[(neighbor * 9 + r * 3 + c) * row + i] += k[3 * p + r][3 * q + c] as f32;
                }
            }
        }
    }
}

pub fn multiply(pool: &Pool, layout: &Layout, Stencil { blocks, sums }: &Stencil, x: &Field<f32>, y: &mut Field<f32>) {
    assert_eq!(blocks.len(), STENCIL * EIGHT * layout.node_row(layout.rows() - 1).end);
    assert!(x.iter().chain(&*y).all(|values| values.len() == layout.len));
    let y = slices_mut(y).map(Parts::new);
    layout.node_rows(pool, &|w, j, k| {
        let own = layout.node_row(w);
        let (before, row) = (EIGHT * own.start, EIGHT * own.len());
        // The rows of nodes beside this one, each with its 27 rows of the matrix.
        let mut near = [(&[][..], 0, 0); 9];
        let mut count = 0;
        for n in 0..9 {
            let (dy, dz) = (n % 3, n / 3);
            let inside = |at: usize, step: usize, cells: usize| (1..=cells + 1).contains(&(at + step));
            if inside(j, dy, layout.cells[1]) && inside(k, dz, layout.cells[2]) {
                let blocks = &blocks[STENCIL * before + 27 * n * row..][..27 * row];
                near[count] = (blocks, j + dy - 1, k + dz - 1);
                count += 1;
            }
        }
        let itself = &blocks[STENCIL * before + 9 * ITSELF * row..][..9 * row];
        let sums = &sums[9 * before..][..9 * row];
        for (i, first) in layout.node_blocks(w) {
            let at = first - layout.first_place(w);
            // SAFETY: every item has its own row.
            let y = y.each_ref().map(|y| unsafe { y.part(first, EIGHT) });
            // Beside the part the rows are empty, and with them their diagonal.
            let diagonal = [0, 4, 8].map(|entry| f32x8::load(&itself[entry * row + at..]));
            if diagonal == [f32x8::splat(0.0); 3] {
                y.into_iter().for_each(|y| y.fill(0.0));
                continue;
            }
            let here = x.each_ref().map(|x| f32x8::load(&x[first..]));
            let mut sum: [f32x8; 3] = std::array::from_fn(|r| {
                let [x, y, z] = [0, 1, 2].map(|c| f32x8::load(&sums[(3 * r + c) * row + at..]) * here[c]);
                x + y + z
            });
            for (blocks, near_j, near_k) in &near[..count] {
                let place = layout.node(i, *near_j, *near_k);
                // Nodes without a place share no cell with these.
                if place == NOWHERE {
                    continue;
                }
                let own_row = (*near_j, *near_k) == (j, k);
                for dx in (0..3).filter(|dx| !(own_row && *dx == 1)) {
                    for (c, x) in x.iter().enumerate() {
                        // SAFETY: the block at `place` lies inside x, which has eight unused places at both ends.
                        let x = unsafe { f32x8::read(x.as_ptr().add(place + dx - 1)) } - here[c];
                        for (r, sum) in sum.iter_mut().enumerate() {
                            let entry = (9 * dx + 3 * r + c) * row + at;
                            // SAFETY: `blocks` holds 27 rows, and `at` + 8 ≤ `row`.
                            *sum += unsafe { f32x8::read(blocks.as_ptr().add(entry)) } * x;
                        }
                    }
                }
            }
            for (y, sum) in y.into_iter().zip(sum) {
                y.copy_from_slice(&sum.to_array());
            }
        }
    });
}

/// Inverts the blocks on the diagonal of a stencil. A component that no cell or only fixed nodes reach has an empty
/// row; it counts as 1 here. Not in the matrix: the next level interpolates to such nodes, and would be held by them.
pub fn invert_diagonal(pool: &Pool, layout: &Layout, Stencil { blocks, .. }: &Stencil, inverse: &mut [f32]) {
    for w in 0..layout.rows() {
        let own = layout.node_row(w);
        let (before, row) = (EIGHT * own.start, EIGHT * own.len());
        for (i, first) in layout.node_blocks(w) {
            let at = first - layout.first_place(w);
            // Room behind the last node stays 0.
            let count = EIGHT.min(layout.cells[0] + 1 - i);
            for (entry, (r, c)) in BLOCK.into_iter().enumerate() {
                let from = STENCIL * before + (9 * ITSELF + 3 * r + c) * row + at;
                let to = &mut inverse[entry * layout.len + first..][..count];
                to.copy_from_slice(&blocks[from..][..count]);
                if r == c {
                    to.iter_mut().filter(|x| **x == 0.0).for_each(|x| *x = 1.0);
                }
            }
        }
    }
    invert(pool, inverse);
}
