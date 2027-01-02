//! Two neighboring levels of the multigrid methods: which directions are halved, and how values pass between them.
//!
//! A coarse cell has twice the size in every halved direction. With an odd number of cells the last coarse one reaches
//! beyond the box, and only its first half has cells in it.

use super::layout::{EIGHT, Layout, NOWHERE};
use crate::job::JobError;
use crate::pool::{Parts, Pool};

#[derive(Clone, Debug, PartialEq)]
pub struct Coarsening {
    pub fine: Layout,
    pub coarse: Layout,
    pub halved: [bool; 3],
}

fn parents(i: usize, halved: bool) -> (std::ops::RangeInclusive<usize>, f32) {
    match (halved, i % 2) {
        (false, _) => (i..=i, 1.0),
        (true, 0) => (i / 2..=i / 2, 1.0),
        (true, _) => (i / 2..=i / 2 + 1, 0.5),
    }
}

fn children(i: usize, halved: bool, last: usize) -> impl Iterator<Item = (usize, f32)> {
    let range = if halved {
        (2 * i).saturating_sub(1)..=(2 * i + 1).min(last)
    } else {
        i..=i
    };
    range.map(move |f| (f, if halved && f != 2 * i { 0.5 } else { 1.0 }))
}

impl Coarsening {
    /// Halves the directions with the smallest cells, so that the cells become cubes on the way down: along a long cell
    /// the smoother does nothing. `None` for a single cell.
    pub fn new(fine: &Layout, size: [f64; 3]) -> Result<Option<(Self, [f64; 3])>, JobError> {
        let directions = (0..3).filter(|&d| fine.cells[d] > 1).map(|d| size[d]);
        let Some(smallest) = directions.min_by(f64::total_cmp) else {
            return Ok(None);
        };
        let halved = std::array::from_fn(|d| fine.cells[d] > 1 && size[d] < 1.9 * smallest);
        let cells = std::array::from_fn(|d| {
            if halved[d] {
                fine.cells[d].div_ceil(2)
            } else {
                fine.cells[d]
            }
        });
        let step = Self {
            fine: fine.clone(),
            coarse: fine.coarser(cells, halved)?,
            halved,
        };
        Ok(Some((
            step,
            std::array::from_fn(|d| if halved[d] { 2.0 * size[d] } else { size[d] }),
        )))
    }

    /// The same grid twice, for a box too small to be coarsened.
    pub fn none(fine: Layout) -> Self {
        Self {
            coarse: fine.clone(),
            fine,
            halved: [false; 3],
        }
    }

    /// The fine cells in a coarse one, each with its place: bit `d` is its half in direction `d`.
    pub fn cells_in(&self, cell: [usize; 3]) -> impl Iterator<Item = (usize, [usize; 3])> {
        let (halved, count) = (self.halved, self.fine.cells);
        (0..8).filter_map(move |place| {
            let part = |d: usize| place >> d & 1;
            let at: [usize; 3] = std::array::from_fn(|d| if halved[d] { 2 * cell[d] + part(d) } else { cell[d] });
            let there = (0..3).all(|d| (halved[d] || part(d) == 0) && at[d] < count[d]);
            there.then_some((place, at))
        })
    }

    /// The number of the coarse cell around a fine one, and the place of the fine one in it.
    pub fn parent(&self, cell: [usize; 3]) -> (usize, usize) {
        let at = |d: usize| if self.halved[d] { cell[d] / 2 } else { cell[d] };
        let place = |d: usize| if self.halved[d] { (cell[d] % 2) << d } else { 0 };
        let [nx, ny, _] = self.coarse.cells;
        (at(0) + nx * (at(1) + ny * at(2)), place(0) | place(1) | place(2))
    }

    /// `weights[f][c]`: the share of corner `c` of a coarse cell in the value at corner `f` of the fine cell at
    /// `place`.
    pub fn weights(&self, place: usize) -> [[f64; 8]; 8] {
        std::array::from_fn(|f| {
            std::array::from_fn(|c| {
                (0..3)
                    .map(|d| {
                        let corner = f >> d & 1;
                        let x = if self.halved[d] {
                            ((place >> d & 1) + corner) as f64 / 2.0
                        } else {
                            corner as f64
                        };
                        if c >> d & 1 == 1 { x } else { 1.0 - x }
                    })
                    .product()
            })
        })
    }

    /// `coarse` = Pᵀ `fine` with the interpolation P, for several arrays at once.
    pub fn restrict<const N: usize>(&self, pool: &Pool, fine: [&[f32]; N], coarse: [&mut [f32]; N]) {
        let Self {
            fine: from,
            coarse: to,
            halved,
        } = self;
        assert!(fine.iter().all(|x| x.len() == from.len));
        let coarse = coarse.map(Parts::new);
        to.node_rows(pool, &|w, j, k| {
            for (i, place) in to.node_blocks(w) {
                // The fine nodes from eight before the first one of the block on
                let mut sums = [[0.0; 4 * EIGHT]; N];
                let (first, blocks) = if halved[0] { (2 * i, 4) } else { (i, 2) };
                for (z, wz) in children(k, halved[2], from.cells[2]) {
                    for (y, wy) in children(j, halved[1], from.cells[1]) {
                        let w = wy * wz;
                        for b in 0..blocks {
                            // Of the two outer blocks only the value next to the others counts.
                            let values = match b {
                                0 if i == 0 || !halved[0] => continue,
                                0 => EIGHT - 1..EIGHT,
                                3 => 0..1,
                                _ => 0..EIGHT,
                            };
                            let start = first + b * EIGHT - EIGHT;
                            if start > from.cells[0] {
                                continue;
                            }
                            let start = from.node(start, y, z);
                            if start == NOWHERE {
                                continue;
                            }
                            for (sum, fine) in sums.iter_mut().zip(&fine) {
                                let sum = &mut sum[b * EIGHT..][values.clone()];
                                let row = &fine[start..][values.clone()];
                                sum.iter_mut().zip(row).for_each(|(sum, x)| *sum += w * x);
                            }
                        }
                    }
                }
                let count = EIGHT.min(to.cells[0] + 1 - i);
                for (sum, coarse) in sums.iter().zip(&coarse) {
                    // SAFETY: every item has its own row.
                    let row = unsafe { coarse.part(place, count) };
                    if halved[0] {
                        for (x, s) in row.iter_mut().zip(sum[EIGHT - 1..].windows(3).step_by(2)) {
                            *x = s[1] + 0.5 * (s[0] + s[2]);
                        }
                    } else {
                        row.copy_from_slice(&sum[EIGHT..][..count]);
                    }
                }
            }
        });
    }

    /// `fine` += P `coarse`
    pub fn prolong<const N: usize>(&self, pool: &Pool, coarse: [&[f32]; N], fine: [&mut [f32]; N]) {
        let Self {
            fine: to,
            coarse: from,
            halved,
        } = self;
        assert!(coarse.iter().all(|x| x.len() == from.len));
        let fine = fine.map(Parts::new);
        to.node_rows(pool, &|w, j, k| {
            let ((ys, wy), (zs, wz)) = (parents(j, halved[1]), parents(k, halved[2]));
            for (i, place) in to.node_blocks(w) {
                // The coarse nodes from the first of a block on
                let mut sums = [[0.0; 2 * EIGHT]; N];
                let (first, blocks) = if halved[0] { (i / 2, 1 + i / EIGHT % 2) } else { (i, 1) };
                let offset = first % EIGHT;
                for z in zs.clone() {
                    for y in ys.clone() {
                        for b in 0..blocks {
                            let start = first - offset + b * EIGHT;
                            if start > from.cells[0] {
                                continue;
                            }
                            let start = from.node(start, y, z);
                            if start == NOWHERE {
                                continue;
                            }
                            for (sum, coarse) in sums.iter_mut().zip(&coarse) {
                                let row = &coarse[start..][..EIGHT];
                                sum[b * EIGHT..]
                                    .iter_mut()
                                    .zip(row)
                                    .for_each(|(sum, x)| *sum += wy * wz * x);
                            }
                        }
                    }
                }
                let count = EIGHT.min(to.cells[0] + 1 - i);
                for (sum, fine) in sums.iter().zip(&fine) {
                    // SAFETY: every item has its own row.
                    let row = unsafe { fine.part(place, count) };
                    let sum = &sum[offset..];
                    if halved[0] {
                        for (pair, s) in row.chunks_mut(2).zip(sum.windows(2)) {
                            pair[0] += s[0];
                            if let Some(x) = pair.get_mut(1) {
                                *x += 0.5 * (s[0] + s[1]);
                            }
                        }
                    } else {
                        row.iter_mut().zip(sum).for_each(|(x, s)| *x += s);
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coarsening(cells: [usize; 3], size: [f64; 3]) -> Coarsening {
        Coarsening::new(&Layout::new(cells).unwrap(), size).unwrap().unwrap().0
    }

    #[test]
    fn the_smallest_edges_are_halved_first() {
        let halved = |cells, size| coarsening(cells, size).halved;
        assert_eq!(halved([9, 4, 6], [1.0; 3]), [true; 3]);
        assert_eq!(halved([9, 4, 6], [1.0, 2.0, 1.5]), [true, false, true]);
        assert_eq!(halved([9, 4, 1], [1.0, 1.0, 0.1]), [true, true, false]);
        assert!(
            Coarsening::new(&Layout::new([1; 3]).unwrap(), [1.0; 3])
                .unwrap()
                .is_none()
        );
        assert_eq!(coarsening([9, 4, 1], [1.0; 3]).coarse.cells, [5, 2, 1]);
    }

    /// Linear values must arrive unchanged, and the way down must be the transpose of the way up.
    #[test]
    fn transfer_is_exact_for_linear_values_and_symmetric() {
        let pool = Pool::new();
        for (cells, size) in [
            ([9, 4, 5], [1.0; 3]),
            ([6, 7, 1], [1.0; 3]),
            ([5, 8, 6], [2.0, 1.0, 1.0]),
        ] {
            let c = coarsening(cells, size);
            let field = |layout: &Layout, step: [usize; 3], f: &dyn Fn([usize; 3]) -> f32| {
                let mut values = vec![0.0; layout.len];
                for k in 0..=layout.cells[2] {
                    for j in 0..=layout.cells[1] {
                        for i in 0..=layout.cells[0] {
                            values[layout.node(i, j, k)] = f([i * step[0], j * step[1], k * step[2]]);
                        }
                    }
                }
                values
            };
            let linear = |x: [usize; 3]| 1.0 + x[0] as f32 - 2.0 * x[1] as f32 + 0.5 * x[2] as f32;
            let step = c.halved.map(|h| if h { 2 } else { 1 });
            let mut up = vec![0.0; c.fine.len];
            c.prolong(&pool, [&field(&c.coarse, step, &linear)], [&mut up]);
            assert_eq!(up, field(&c.fine, [1; 3], &linear));

            let some = |x: [usize; 3]| ((x[0] * 7 + x[1] * 5 + x[2] * 3) % 11) as f32;
            let (a, b) = (field(&c.coarse, [1; 3], &some), field(&c.fine, [2, 1, 3], &some));
            let (mut pa, mut rb) = (vec![0.0; c.fine.len], vec![0.0; c.coarse.len]);
            c.prolong(&pool, [&a], [&mut pa]);
            c.restrict(&pool, [&b], [&mut rb]);
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            assert_eq!(dot(&pa, &b), dot(&a, &rb));
        }
    }

    /// The weights of a cell must agree with the transfer between the grids.
    #[test]
    fn weights_agree_with_the_transfer() {
        let pool = Pool::new();
        let c = coarsening([5, 6, 3], [1.0, 2.0, 1.0]);
        for (corner, at) in [(0, [1, 2, 0]), (7, [1, 2, 0]), (5, [2, 4, 1])] {
            let mut coarse = vec![0.0; c.coarse.len];
            let side = |d: usize| corner >> d & 1;
            coarse[c.coarse.node(at[0] + side(0), at[1] + side(1), at[2] + side(2))] = 1.0;
            let mut fine = vec![0.0; c.fine.len];
            c.prolong(&pool, [&coarse], [&mut fine]);
            let mut found = 0;
            for (place, [i, j, k]) in c.cells_in(at) {
                let weights = c.weights(place);
                for (f, weights) in weights.iter().enumerate() {
                    let node = c.fine.node(i + (f & 1), j + (f >> 1 & 1), k + (f >> 2));
                    assert_eq!(fine[node], weights[corner] as f32);
                }
                found += 1;
            }
            assert_eq!(found, if at[0] == 2 { 1 } else { 4 });
        }
    }
}
