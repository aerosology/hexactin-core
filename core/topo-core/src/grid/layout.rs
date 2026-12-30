//! How the values of a box of cells lie in memory: rows along x with room behind them, so that eight cells at a time
//! need no special case at the end of a row.

use crate::pool::{Parts, Pool};
use std::ops::{Add, AddAssign, Mul, Neg, Sub};
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, cmp::SimdPartialOrd};

/// Unused values before the first and behind the last row: a neighbor in x may be read from every row.
const PAD: usize = 8;

/// Several numbers computed at once, only with operations that round the same way everywhere.
pub trait Lanes:
    Copy + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self> + AddAssign
{
    type Real: Copy + Send + Sync + Default;
    const N: usize;
    fn splat(x: f64) -> Self;
    fn load(from: &[Self::Real]) -> Self;
    fn load_single(from: &[f32]) -> Self;
    fn store(self, to: &mut [Self::Real]);
    /// # Safety
    /// `N` values can be read at `from`, and nobody writes them meanwhile.
    unsafe fn read(from: *const Self::Real) -> Self;
    /// Adds to the values at `to`.
    ///
    /// # Safety
    /// `N` values can be read and written at `to`, and nobody else uses them meanwhile.
    unsafe fn add_to(self, to: *mut Self::Real);
    fn first(count: usize) -> Self;
    fn positive(self) -> Self;
    fn total(self) -> f64;
}

macro_rules! lanes {
    ($real:ty, $n:literal) => {
        impl Lanes for Simd<$real, $n> {
            type Real = $real;
            const N: usize = $n;
            #[inline(always)]
            fn splat(x: f64) -> Self {
                Simd::splat(x as $real)
            }
            #[inline(always)]
            fn load(from: &[$real]) -> Self {
                Simd::from_slice(from)
            }
            #[inline(always)]
            fn load_single(from: &[f32]) -> Self {
                Simd::<f32, $n>::from_slice(from).cast()
            }
            #[inline(always)]
            fn store(self, to: &mut [$real]) {
                self.copy_to_slice(to);
            }
            #[inline(always)]
            unsafe fn read(from: *const $real) -> Self {
                // SAFETY: the caller's promise; a vector has the same bytes as an array.
                unsafe { from.cast::<Self>().read_unaligned() }
            }
            #[inline(always)]
            unsafe fn add_to(self, to: *mut $real) {
                // SAFETY: as above.
                unsafe { to.cast::<Self>().write_unaligned(Self::read(to) + self) }
            }
            #[inline(always)]
            fn first(count: usize) -> Self {
                Simd::from_array(std::array::from_fn(|i| if i < count { 1.0 } else { 0.0 }))
            }
            #[inline(always)]
            fn positive(self) -> Self {
                self.simd_gt(Simd::splat(0.0)).select(self, Simd::splat(0.0))
            }
            #[inline(always)]
            fn total(self) -> f64 {
                f64::from(self.reduce_sum())
            }
        }
    };
}
lanes!(f32, 8);
lanes!(f64, 4);

/// For x, y and z.
pub type Field<T> = [Vec<T>; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub cells: [usize; 3],
    /// Between two rows of nodes: more than the number of cells rounded up to eight.
    pub row: usize,
    pub len: usize,
    /// Rows of cells in a tile, along y and along z.
    tile: usize,
}

impl Layout {
    pub fn new(cells: [usize; 3]) -> Self {
        let row = cells[0].next_multiple_of(8) + 8;
        Self {
            cells,
            row,
            len: row * (cells[1] + 1) * (cells[2] + 1) + 2 * PAD,
            tile: if cells[2] <= 32 { 4 } else { 8 },
        }
    }

    pub fn cell_count(&self) -> usize {
        self.cells.iter().product()
    }

    pub fn rows(&self) -> usize {
        (self.cells[1] + 1) * (self.cells[2] + 1)
    }

    #[inline(always)]
    pub fn node(&self, i: usize, j: usize, k: usize) -> usize {
        PAD + i + self.row * (j + (self.cells[1] + 1) * k)
    }

    pub fn position(&self, place: usize) -> [usize; 3] {
        let (w, rows) = ((place - PAD) / self.row, self.cells[1] + 1);
        [(place - PAD) % self.row, w % rows, w / rows]
    }

    /// Where the four rows of nodes around a row of cells start. Corner `c` of cell `i` lies in row `c >> 1` at `i + (c
    /// & 1)`: the bits of a corner say on which side it lies in x, y and z.
    #[inline(always)]
    pub fn around(&self, j: usize, k: usize) -> [usize; 4] {
        let first = self.node(0, j, k);
        let plane = self.row * (self.cells[1] + 1);
        [first, first + self.row, first + plane, first + plane + self.row]
    }

    /// The values at the eight corners of the `L::N` cells from `i` on in the row of cells with `around`.
    ///
    /// # Safety
    /// `values` has [`Layout::len`] elements, which nobody writes meanwhile; `around` comes from [`Layout::around`] of this
    /// layout, and `i` is a multiple of `L::N` below the number of cells along x.
    #[inline(always)]
    pub unsafe fn corners<L: Lanes>(&self, values: *const L::Real, around: &[usize; 4], i: usize) -> [L; 8] {
        // SAFETY: L::N divides 8, and a row has eight places more than the number of cells rounded up to eight. So
        // i + 1 + L::N ends in the row.
        std::array::from_fn(|c| unsafe { L::read(values.add(around[c >> 1] + i + (c & 1))) })
    }

    /// Adds `sums` to the eight corners, with the same places as in [`Layout::corners`].
    ///
    /// # Safety
    /// As there, and nobody else uses the four rows meanwhile.
    #[inline(always)]
    pub unsafe fn add_to_corners<L: Lanes>(&self, sums: [L; 8], values: *mut L::Real, around: &[usize; 4], i: usize) {
        for (c, sum) in sums.into_iter().enumerate() {
            // SAFETY: as in `corners`.
            unsafe { sum.add_to(values.add(around[c >> 1] + i + (c & 1))) };
        }
    }

    /// Calls `task(j, k)` for every row of cells. Rows that run at the same time have no node in common, and the rows
    /// around a node always come in the same order. `cost` is roughly the nanoseconds per cell.
    pub fn cell_rows(&self, pool: &Pool, cost: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        let t = self.tile;
        let [_, ny, nz] = self.cells;
        // Less work than this is not worth waking another thread for.
        let grain = if self.cell_count() * cost < 40_000 {
            usize::MAX
        } else {
            1
        };
        for color in 0..4 {
            let (cj, ck) = (color & 1, color >> 1);
            let (across, up) = ((ny.div_ceil(t) + 1 - cj) / 2, (nz.div_ceil(t) + 1 - ck) / 2);
            pool.run(across * up, grain, &|tile| {
                let (a, b) = ((2 * (tile % across) + cj) * t, (2 * (tile / across) + ck) * t);
                for k in b..(b + t).min(nz) {
                    for j in a..(a + t).min(ny) {
                        task(j, k);
                    }
                }
            });
        }
    }

    pub fn node_rows(&self, pool: &Pool, task: &(dyn Fn(usize, usize, usize) + Sync)) {
        self.node_rows_with(pool, 0, &|[w, j, k], _| task(w, j, k));
    }

    /// With `room` values that the task may use for a row. Neighboring rows share them, because threads wait for each other
    /// to get memory.
    pub fn node_rows_with(&self, pool: &Pool, room: usize, task: &(dyn Fn([usize; 3], &mut [f32]) + Sync)) {
        let (rows, across) = (self.rows(), self.cells[1] + 1);
        // A handful of rows is done before another thread wakes up.
        let grain = if self.len < 2500 { rows } else { (rows / 64).max(2) };
        pool.run(rows.div_ceil(grain), 1, &|item| {
            let mut own = vec![0.0; room];
            for w in item * grain..((item + 1) * grain).min(rows) {
                task([w, w % across, w / across], &mut own);
            }
        });
    }

    /// From the numbering of the problem, `width` values per node, of which it takes `component`.
    pub fn gather(&self, pool: &Pool, width: usize, component: usize, scale: f64, from: &[f64], to: &mut [f64]) {
        let nodes = self.cells[0] + 1;
        assert_eq!(from.len(), width * nodes * self.rows());
        let to = Parts::new(to);
        self.node_rows(pool, &|w, j, k| {
            // SAFETY: every item has its own row.
            let to = unsafe { to.part(self.node(0, j, k), nodes) };
            let from = &from[width * nodes * w..][..width * nodes];
            for (to, from) in to.iter_mut().zip(from.chunks_exact(width)) {
                *to = scale * from[component];
            }
        });
    }

    /// The way back; adds to what is there if `add`.
    #[allow(clippy::too_many_arguments)]
    pub fn scatter(
        &self,
        pool: &Pool,
        width: usize,
        component: usize,
        scale: f64,
        from: &[f64],
        to: &mut [f64],
        add: bool,
    ) {
        let nodes = self.cells[0] + 1;
        assert_eq!(to.len(), width * nodes * self.rows());
        let to = Parts::new(to);
        self.node_rows(pool, &|w, j, k| {
            // SAFETY: every item has its own row.
            let to = unsafe { to.part(width * nodes * w, width * nodes) };
            for (to, from) in to.chunks_exact_mut(width).zip(&from[self.node(0, j, k)..]) {
                to[component] = scale * from + if add { to[component] } else { 0.0 };
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::NativePool;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    #[test]
    fn rows_at_the_same_time_share_no_node() {
        let pool = NativePool::new(4).unwrap();
        for cells in [[1, 1, 1], [7, 9, 1], [8, 13, 21], [3, 17, 40]] {
            let layout = Layout::new(cells);
            let users: Vec<AtomicU32> = (0..layout.len).map(|_| AtomicU32::new(0)).collect();
            let seen = Mutex::new(vec![]);
            layout.cell_rows(&pool, 1000, &|j, k| {
                for row in layout.around(j, k) {
                    assert_eq!(
                        users[row].fetch_add(1, SeqCst),
                        0,
                        "a row of nodes is used twice at once"
                    );
                }
                std::hint::spin_loop();
                for row in layout.around(j, k) {
                    users[row].fetch_sub(1, SeqCst);
                }
                seen.lock().unwrap().push((k, j));
            });
            let mut seen = seen.into_inner().unwrap();
            seen.sort();
            let all: Vec<_> = (0..cells[2]).flat_map(|k| (0..cells[1]).map(move |j| (k, j))).collect();
            assert_eq!(seen, all);
        }
    }

    #[test]
    fn values_come_back_from_the_padded_numbering() {
        let layout = Layout::new([6, 2, 3]);
        let pool = Pool::new();
        let nodes = 7 * 3 * 4;
        let from: Vec<f64> = (0..3 * nodes).map(|i| i as f64).collect();
        let mut back = vec![1.0; 3 * nodes];
        for c in 0..3 {
            let mut padded = vec![0.0; layout.len];
            layout.gather(&pool, 3, c, 2.0, &from, &mut padded);
            assert_eq!(padded[layout.node(5, 1, 2)], 2.0 * from[3 * (5 + 7 * (1 + 3 * 2)) + c]);
            layout.scatter(&pool, 3, c, 0.5, &padded, &mut back, true);
        }
        assert!(back.iter().zip(&from).all(|(b, f)| *b == f + 1.0));
    }
}
