//! The density filter: (R² K + M) x = b with trilinear shape functions on equal box cells, solved by conjugate
//! gradients. Where the radius spans several cells, a V-cycle on coarser grids preconditions; otherwise the diagonal is
//! enough.
//!
//! On the corners of a box cell both matrices become diagonal by sums and differences along the three axes. So a
//! product needs eight factors for all cells, and one weight per cell on the coarse grids: the share of the cell inside
//! the box.

use super::coarsen::Coarsening;
use super::elasticity::stored_row;
use super::layout::{Lanes, Layout};
use super::plane::Plane;
use crate::job::{Context, JobError, try_vec};
use crate::pool::{Parts, Pool};
use crate::vector::{change, chebyshev, convert, dot, lanes, sum, to_single};
use std::ops::{AddAssign, Div, Range};
use std::simd::{f32x8, f64x4};

/// Relative residual, in the norm of the inverted diagonal. Well below the tolerance of the displacements.
const TOLERANCE: f64 = 1e-9;
const LIMIT: usize = 1000;
/// Least share of a cell in the preconditioner: its inverse has to fit into single precision.
const SMALLEST: f64 = 1e-12;
/// Degree of the smoothing polynomial and the part of the spectrum it covers.
const DEGREE: usize = 2;
const RANGE: f64 = 6.0;
/// On the coarsest grid, where the polynomial covers the whole spectrum.
const LAST_DEGREE: usize = 6;

/// Of R² K + M of a full cell, divided by 8 for the way there and back.
fn eigenvalues(size: [f64; 3], radius: f64) -> [f64; 8] {
    std::array::from_fn(|s| {
        let odd = |d: usize| s >> d & 1 == 1;
        let mass = |d: usize| size[d] * if odd(d) { 1.0 / 6.0 } else { 0.5 };
        let slope = |d: usize| if odd(d) { 2.0 / size[d] } else { 0.0 };
        let gradient = slope(0) * mass(1) * mass(2) + mass(0) * slope(1) * mass(2) + mass(0) * mass(1) * slope(2);
        (mass(0) * mass(1) * mass(2) + radius * radius * gradient) / 8.0
    })
}

/// The shares of the cells, with one row per row of cells.
struct Weights<T> {
    values: Vec<T>,
    /// From the first to the last cell of each row that has a part, in whole eights.
    filled: Vec<Range<usize>>,
}

impl<T: Copy + Default + PartialEq> Weights<T> {
    fn new(layout: &Layout, values: Vec<T>) -> Result<Self, JobError> {
        let mut filled = try_vec(0..0, layout.cells[1] * layout.cells[2])?;
        for (filled, row) in filled.iter_mut().zip(values.chunks_exact(stored_row(layout))) {
            let has_part = |w: &T| *w != T::default();
            if let (Some(first), Some(last)) = (row.iter().position(has_part), row.iter().rposition(has_part)) {
                *filled = first / 8 * 8..(last / 8 + 1) * 8;
            }
        }
        Ok(Self { values, filled })
    }
}

/// The smallest range with both in it.
fn hull(a: Range<usize>, b: Range<usize>) -> Range<usize> {
    if a.is_empty() {
        b
    } else if b.is_empty() {
        a
    } else {
        a.start.min(b.start)..a.end.max(b.end)
    }
}

/// Planes of nodes per work item at least: each item also computes the cells before its first plane.
const LEAST_PLANES: usize = 8;

/// y = (R² K + M) x. The sums and differences along the axes are taken one axis after the other, for whole planes of
/// nodes, so that neighboring cells share them.
fn apply<L: Lanes>(
    pool: &Pool,
    layout: &Layout,
    eigen: &[f64; 8],
    weights: &Weights<L::Real>,
    x: &[L::Real],
    y: &mut [L::Real],
) {
    assert!(x.len() == layout.len && y.len() == layout.len);
    let y = Parts::new(y);
    let [_, ny, nz] = layout.cells;
    // Across the longer direction, for more and smaller planes.
    let planes = 1 + if ny > nz { ny } else { nz };
    let thick = if layout.cell_count() < 13_000 || pool.threads() == 1 {
        planes
    } else {
        planes.div_ceil(3 * pool.threads()).max(LEAST_PLANES)
    };
    pool.run(planes.div_ceil(thick), 1, &|item| {
        let own = item * thick..((item + 1) * thick).min(planes);
        apply_to_planes::<L>(layout, eigen, weights, x, &y, own);
    });
}

fn apply_to_planes<L: Lanes>(
    layout: &Layout,
    eigen: &[f64; 8],
    weights: &Weights<L::Real>,
    x: &[L::Real],
    y: &Parts<'_, L::Real>,
    own: Range<usize>,
) {
    let [_, ny, nz] = layout.cells;
    let row = stored_row(layout);
    let n = row / L::N;
    let along_y = ny > nz;
    let (across, planes) = if along_y { (nz, ny) } else { (ny, nz) };
    let start = |a: usize, plane: usize| {
        if along_y {
            layout.node(0, plane, a)
        } else {
            layout.node(0, a, plane)
        }
    };
    let cells = |a: usize, plane: usize| if along_y { plane + ny * a } else { a + ny * plane };
    // First the factors of the sums in x and across, then with the difference in x, across, and both.
    let factor = |x: usize, a: usize, p: usize| {
        let (y, z) = if along_y { (p, a) } else { (a, p) };
        L::splat(eigen[x | y << 1 | z << 2])
    };
    let factors: [[L; 2]; 4] = std::array::from_fn(|q| [factor(q & 1, q >> 1, 0), factor(q & 1, q >> 1, 1)]);
    let zero = L::splat(0.0);

    let filled = |a: usize, plane: usize| {
        let cells = &weights.filled[cells(a, plane)];
        cells.start / L::N..cells.end / L::N
    };
    // Of the cells before and behind a plane of nodes.
    let around = |a: usize, plane: usize| {
        let before = if plane > 0 { filled(a, plane - 1) } else { 0..0 };
        let behind = if plane < planes { filled(a, plane) } else { 0..0 };
        hull(before, behind)
    };
    // In few pieces, because threads wait for each other to get memory.
    let mut room = vec![[zero; 4]; 4 * n * across + n];
    let (room, rows) = room.split_at_mut(4 * n * across);
    let (before, after) = room.split_at_mut(2 * n * across);
    // Per cell of a plane of nodes the sums and differences in x and across.
    let (mut below, mut above) = before.split_at_mut(n * across);
    let take = |plane: usize, to: &mut [[L; 4]]| {
        for (a, to) in to.chunks_exact_mut(n).enumerate() {
            let rows = [start(a, plane), start(a + 1, plane)];
            let part = around(a, plane);
            for (i, to) in part.clone().zip(&mut to[part]) {
                let [[s0, d0], [s1, d1]] = rows.map(|row| {
                    let at = row + i * L::N;
                    let (first, second) = (L::load(&x[at..]), L::load(&x[at + 1..]));
                    [first + second, first - second]
                });
                *to = [s0 + s1, d0 + d1, s0 - s1, d0 - d1];
            }
        }
    };
    // The same for the result: what the cells before a plane give it, and those behind.
    let (mut ending, mut starting) = after.split_at_mut(n * across);
    // Per cell of a row of nodes the sums and differences in x. Both rows are 0 again after each use.
    let (mut give, mut next) = rows.as_flattened_mut().as_chunks_mut::<2>().0.split_at_mut(n);
    let mut left = vec![L::Real::default(); row + 1];

    let first = own.start.saturating_sub(1);
    take(first, below);
    for plane in first..own.end {
        if plane < planes {
            take(plane + 1, above);
            for a in 0..across {
                let next = around(a, plane + 1);
                starting[a * n + next.start..a * n + next.end].fill([zero; 4]);
                let part = filled(a, plane);
                let weights = &weights.values[cells(a, plane) * row..][..row];
                let weights = weights[part.start * L::N..part.end * L::N].chunks_exact(L::N);
                let part = a * n + part.start..a * n + part.end;
                let from = below[part.clone()].iter().zip(&above[part.clone()]);
                let to = ending[part.clone()].iter_mut().zip(&mut starting[part]);
                for ((weight, (below, above)), (ending, starting)) in weights.zip(from).zip(to) {
                    let weight = L::load(weight);
                    if weight.total() == 0.0 {
                        continue;
                    }
                    for q in 0..4 {
                        let sum = (below[q] + above[q]) * factors[q][0];
                        let difference = (below[q] - above[q]) * factors[q][1];
                        ending[q] += (sum + difference) * weight;
                        starting[q] = (sum - difference) * weight;
                    }
                }
            }
        }
        if own.contains(&plane) {
            let mut before = 0..0;
            for a in 0..=across {
                // SAFETY: every item has its own planes, and the rows of nodes are more than `row` apart.
                let to = unsafe { y.part(start(a, plane), row + 1) };
                to.fill(L::Real::default());
                let behind = if a < across { around(a, plane) } else { 0..0 };
                let part = hull(before, behind.clone());
                if a < across {
                    let from = &ending[a * n..][behind.clone()];
                    let to = give[behind.clone()].iter_mut().zip(&mut next[behind.clone()]);
                    for ((give, next), [s, d, across_s, across_d]) in to.zip(from) {
                        give[0] += *s + *across_s;
                        give[1] += *d + *across_d;
                        *next = [*s - *across_s, *d - *across_d];
                    }
                }
                let sums = &mut give[part.clone()];
                let left = &mut left[part.start * L::N..=part.end * L::N];
                left[0] = L::Real::default();
                for ([s, d], left) in sums.iter().zip(left[1..].chunks_exact_mut(L::N)) {
                    (*s - *d).store(left);
                }
                let to = &mut to[part.start * L::N..=part.end * L::N];
                for (i, [s, d]) in sums.iter().enumerate() {
                    (*s + *d + L::load(&left[i * L::N..])).store(&mut to[i * L::N..][..L::N]);
                }
                to[sums.len() * L::N] = left[sums.len() * L::N];
                sums.fill([zero; 2]);
                std::mem::swap(&mut give, &mut next);
                before = behind;
            }
        }
        std::mem::swap(&mut below, &mut above);
        std::mem::swap(&mut ending, &mut starting);
    }
}

/// Sums and differences along the three axes; twice in a row gives 8 times the start.
#[inline(always)]
fn transform<L: Lanes>(mut v: [L; 8]) -> [L; 8] {
    for bit in [1, 2, 4] {
        for a in (0..8).filter(|a| a & bit == 0) {
            (v[a], v[a | bit]) = (v[a] + v[a | bit], v[a] - v[a | bit]);
        }
    }
    v
}

/// 1 / the sum of the `share` of all cells around each node, 0 for a node without any. Cells are places in the weights.
fn inverse_diagonal<T>(layout: &Layout, share: impl Fn(usize) -> T) -> Result<Vec<T>, JobError>
where
    T: Copy + Default + PartialOrd + AddAssign + Div<Output = T> + From<f32>,
{
    let mut inverse = try_vec(T::default(), layout.len)?;
    for k in 0..layout.cells[2] {
        for j in 0..layout.cells[1] {
            let row = (j + layout.cells[1] * k) * stored_row(layout);
            for start in layout.around(j, k) {
                for i in 0..layout.cells[0] {
                    inverse[start + i] += share(row + i);
                    inverse[start + i + 1] += share(row + i);
                }
            }
        }
    }
    let summed = inverse.iter_mut().filter(|x| **x > T::default());
    summed.for_each(|x| *x = T::from(1.0) / *x);
    Ok(inverse)
}

struct Level {
    layout: Layout,
    eigen: [f64; 8],
    weights: Weights<f32>,
    inverse: Vec<f32>,
    x: Vec<f32>,
    b: Vec<f32>,
    r: Vec<f32>,
    d: Vec<f32>,
}

impl Level {
    fn new(layout: Layout, eigen: [f64; 8], weights: Vec<f32>) -> Result<Self, JobError> {
        let diagonal = eigen.iter().sum::<f64>();
        let inverse = inverse_diagonal(&layout, |cell| (diagonal * f64::from(weights[cell])) as f32)?;
        let vector = || try_vec(0.0, layout.len);
        Ok(Self {
            layout,
            eigen,
            weights: Weights::new(&layout, weights)?,
            inverse,
            x: vector()?,
            b: vector()?,
            r: vector()?,
            d: vector()?,
        })
    }

    /// Chebyshev iteration as in the elasticity solver. The bounds hold for one cell and therefore for the sum of all.
    fn smooth(&mut self, pool: &Pool, b: &[f32], from_zero: bool, last: bool) {
        let mean = self.eigen.iter().sum::<f64>() / 8.0;
        let bound = |better: fn(f64, f64) -> bool| {
            let pick = |a: f64, b: &f64| if better(*b, a) { *b } else { a };
            self.eigen.iter().fold(self.eigen[0], pick) / mean
        };
        let high = bound(|a, b| a > b);
        let (low, degree) = if last {
            (bound(|a, b| a < b), LAST_DEGREE)
        } else {
            (high / RANGE, DEGREE)
        };
        for (step, (keep, add)) in chebyshev(low, high).take(degree).enumerate() {
            let zero = step == 0 && from_zero;
            if !zero {
                apply::<f32x8>(pool, &self.layout, &self.eigen, &self.weights, &self.x, &mut self.r);
            }
            let (keep, add) = (keep as f32, add as f32);
            let (r, inverse) = (&self.r, &self.inverse);
            change(pool, [&mut self.x, &mut self.d], |piece, [x, d]| {
                let (b, r, inverse) = (&b[piece.clone()], &r[piece.clone()], &inverse[piece.clone()]);
                for i in 0..piece.len() {
                    let residual = if zero { b[i] } else { b[i] - r[i] };
                    d[i] = keep * d[i] + add * (inverse[i] * residual);
                    x[i] = if zero { d[i] } else { x[i] + d[i] };
                }
            });
        }
    }
}

fn cycle(pool: &Pool, levels: &mut [Level], steps: &[Coarsening], b: &[f32]) {
    let Some((level, coarser)) = levels.split_first_mut() else {
        return;
    };
    let (Some(step), Some(next)) = (steps.first(), coarser.first_mut()) else {
        return level.smooth(pool, b, true, true);
    };
    level.smooth(pool, b, true, false);
    apply::<f32x8>(
        pool,
        &level.layout,
        &level.eigen,
        &level.weights,
        &level.x,
        &mut level.r,
    );
    change(pool, [&mut level.r], |piece, [r]| {
        r.iter_mut().zip(&b[piece]).for_each(|(r, b)| *r = b - *r);
    });
    let mut coarse = std::mem::take(&mut next.b);
    step.restrict(pool, [&level.r], [&mut coarse]);
    cycle(pool, coarser, &steps[1..], &coarse);
    coarser[0].b = coarse;
    step.prolong(pool, [&coarser[0].x], [&mut level.x]);
    level.smooth(pool, b, false, false);
}

/// The factors for a single layer of cells. They stay the same during a whole optimization.
struct Direct {
    plane: Plane,
    factorized: bool,
    b: Vec<f32>,
    x: Vec<f32>,
}

impl Direct {
    fn new(layout: Layout, weights: &[f64]) -> Option<Self> {
        let nx = layout.cells[0];
        let row = stored_row(&layout);
        Some(Self {
            plane: Plane::new(layout, 1, |cell| weights[cell / nx * row + cell % nx] > 0.0)?,
            factorized: false,
            b: try_vec(0.0, layout.len).ok()?,
            x: try_vec(0.0, layout.len).ok()?,
        })
    }

    fn factorize(
        &mut self,
        cx: &Context<'_>,
        layout: &Layout,
        eigen: &[f64; 8],
        weights: &[f64],
    ) -> Result<bool, JobError> {
        let mut full = [0.0; 16];
        for corner in 0..8 {
            let mut v = std::array::from_fn(|c| f64x4::splat(if c == corner { 1.0 } else { 0.0 }));
            v = transform(v);
            v.iter_mut()
                .zip(eigen)
                .for_each(|(v, eigen)| *v *= f64x4::splat(*eigen));
            for (other, v) in transform(v).iter().enumerate() {
                full[4 * (corner & 3) + (other & 3)] += v[0];
            }
        }
        let (nx, row) = (layout.cells[0], stored_row(layout));
        self.plane.factorize(cx, &|cell, matrix| {
            let weight = weights[cell / nx * row + cell % nx];
            matrix.iter_mut().zip(full).for_each(|(to, x)| *to = weight * x);
            true
        })
    }
}

pub struct Filter {
    layout: Layout,
    eigen: [f64; 8],
    corner: f64,
    /// The share of each cell in the part.
    weights: Weights<f64>,
    /// There may be nodes without a cell.
    cut: bool,
    inverse: Vec<f64>,
    /// Empty when the diagonal preconditions alone.
    levels: Vec<Level>,
    steps: Vec<Coarsening>,
    /// For a single layer of cells
    direct: Option<Direct>,
    b: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
}

impl Filter {
    /// `part`: the share of each cell in the part; `None` for a full box.
    pub fn new(layout: Layout, size: [f64; 3], radius: f64, part: Option<&[f64]>) -> Result<Self, JobError> {
        let (mut levels, mut steps) = (vec![], vec![]);
        let row = stored_row(&layout);
        let mut weights = try_vec(0.0f64, row * layout.cells[1] * layout.cells[2])?;
        for (w, to) in weights.chunks_exact_mut(row).enumerate() {
            let to = &mut to[..layout.cells[0]];
            match part {
                Some(part) => to.copy_from_slice(&part[w * to.len()..][..to.len()]),
                None => to.fill(1.0),
            }
        }

        let (mut at, mut edge) = (layout, size);
        let single = |w: f64| if w > 0.0 && w < SMALLEST { SMALLEST } else { w } as f32;
        let mut shares: Vec<f32> = weights.iter().map(|w| single(*w)).collect();
        // Coarser grids help as long as the filter reaches beyond a cell.
        let wide = |cells: [usize; 3], edge: [f64; 3]| (0..3).any(|d| cells[d] > 1 && radius > edge[d]);
        while wide(at.cells, edge) {
            let Some((step, next)) = Coarsening::new(at, edge) else {
                break;
            };
            let mut coarse = try_vec(
                0.0,
                stored_row(&step.coarse) * step.coarse.cells[1] * step.coarse.cells[2],
            )?;
            let part = step.halved.map(|h| if h { 0.5 } else { 1.0 }).iter().product::<f32>();
            for k in 0..step.coarse.cells[2] {
                for j in 0..step.coarse.cells[1] {
                    for i in 0..step.coarse.cells[0] {
                        let place = |l: &Layout, [i, j, k]: [usize; 3]| (j + l.cells[1] * k) * stored_row(l) + i;
                        coarse[place(&step.coarse, [i, j, k])] = step
                            .cells_in([i, j, k])
                            .map(|(_, cell)| part * shares[place(&at, cell)])
                            .sum();
                    }
                }
            }
            levels.push(Level::new(
                at,
                eigenvalues(edge, radius),
                std::mem::replace(&mut shares, coarse),
            )?);
            steps.push(step);
            (at, edge) = (step.coarse, next);
        }
        if !levels.is_empty() {
            levels.push(Level::new(at, eigenvalues(edge, radius), shares)?);
        }

        let eigen = eigenvalues(size, radius);
        let vector = || try_vec(0.0, layout.len);
        let diagonal = eigen.iter().sum::<f64>();
        let inverse = inverse_diagonal(&layout, |cell| diagonal * weights[cell])?;
        let direct = Direct::new(layout, &weights);
        Ok(Self {
            layout,
            eigen,
            corner: size[0] * size[1] * size[2] / 8.0,
            weights: Weights::new(&layout, weights)?,
            cut: part.is_some(),
            inverse,
            levels,
            steps,
            direct,
            b: vector()?,
            r: vector()?,
            z: vector()?,
            p: vector()?,
            q: vector()?,
        })
    }

    pub fn weight(&self, cell: usize) -> f64 {
        let nx = self.layout.cells[0];
        self.weights.values[cell / nx * stored_row(&self.layout) + cell % nx]
    }

    /// The right-hand side T `cell`: every cell gives each corner an eighth of its volume in the part times its value.
    pub fn collect(&mut self, pool: &Pool, cell: &[f64]) {
        let layout = &self.layout;
        let nx = layout.cells[0];
        assert_eq!(cell.len(), layout.cell_count());
        self.b.fill(0.0);
        let b = Parts::new(&mut self.b);
        layout.cell_rows(pool, 5, &|j, k| {
            let w = j + layout.cells[1] * k;
            let (cell, weights) = (
                &cell[w * nx..][..nx],
                &self.weights.values[w * stored_row(layout)..][..nx],
            );
            for start in layout.around(j, k) {
                // SAFETY: `cell_rows` gives this row to nobody else at the same time.
                let b = unsafe { b.part(start, nx + 1) };
                for (i, (cell, weight)) in cell.iter().zip(weights).enumerate() {
                    let share = self.corner * weight * cell;
                    b[i] += share;
                    b[i + 1] += share;
                }
            }
        });
    }

    pub fn spread(&self, pool: &Pool, x: &[f64], cell: &mut [f64]) {
        let layout = &self.layout;
        let nx = layout.cells[0];
        assert_eq!(cell.len(), layout.cell_count());
        let cell = Parts::new(cell);
        pool.run(layout.cells[1] * layout.cells[2], 4, &|w| {
            // SAFETY: every item has its own row of cells.
            let cell = unsafe { cell.part(w * nx, nx) };
            let rows = layout
                .around(w % layout.cells[1], w / layout.cells[1])
                .map(|s| &x[s..=s + nx]);
            let weights = &self.weights.values[w * stored_row(layout)..];
            for (i, (cell, weight)) in cell.iter_mut().zip(weights).enumerate() {
                *cell = self.corner * weight * rows.iter().map(|row| row[i] + row[i + 1]).sum::<f64>();
            }
        });
    }

    #[cfg(test)]
    pub fn forget_factors(&mut self, really: bool) {
        self.direct.take_if(|_| really);
    }

    pub fn right_hand_side(&mut self) -> &mut [f64] {
        &mut self.b
    }

    fn precondition(&mut self, pool: &Pool) {
        if let Some(Direct { plane, b, x, .. }) = &mut self.direct {
            let size = to_single(pool, [&self.r], [b]);
            plane.solve(pool, [b], [x]);
            convert(pool, [x], [&mut self.z], |x| f64::from(x) * size);
            return;
        }
        if self.levels.is_empty() {
            let (r, inverse) = (&self.r, &self.inverse);
            change(pool, [&mut self.z], |piece, [z]| {
                for ((z, r), inverse) in z.iter_mut().zip(&r[piece.clone()]).zip(&inverse[piece]) {
                    *z = r * inverse;
                }
            });
            return;
        }
        let mut b = std::mem::take(&mut self.levels[0].b);
        let size = to_single(pool, [&self.r], [&mut b]);
        cycle(pool, &mut self.levels, &self.steps, &b);
        self.levels[0].b = b;
        convert(pool, [&self.levels[0].x], [&mut self.z], |x| f64::from(x) * size);
    }

    /// Solves for the right-hand side set before, from the start vector `x` in the padded numbering. Returns the number
    /// of iterations.
    pub fn solve(&mut self, cx: &Context<'_>, x: &mut [f64]) -> Result<usize, JobError> {
        let pool = cx.pool;
        if let Some(direct) = &mut self.direct {
            // Every cell takes the mean of both planes, so that alone counts.
            direct.plane.level(&mut self.b);
            direct.factorized =
                direct.factorized || direct.factorize(cx, &self.layout, &self.eigen, &self.weights.values)?;
            if !direct.factorized {
                self.direct = None;
            }
        }
        if self.direct.is_some() {
            // Nearly exact, so a start would not save a step.
            x.fill(0.0);
        }
        let size = |r: &[f64], inverse: &[f64]| {
            sum(pool, r.len(), |piece| {
                let (r, inverse) = (&r[piece.clone()], &inverse[piece]);
                lanes(r.len(), |i| r[i] * r[i] * inverse[i])
            })
        };
        let goal = TOLERANCE * TOLERANCE * size(&self.b, &self.inverse);
        if goal == 0.0 {
            x.fill(0.0);
            return Ok(0);
        }
        apply::<f64x4>(pool, &self.layout, &self.eigen, &self.weights, x, &mut self.q);
        let (b, q) = (&self.b, &self.q);
        change(pool, [&mut self.r], |piece, [r]| {
            for ((r, b), q) in r.iter_mut().zip(&b[piece.clone()]).zip(&q[piece]) {
                *r = b - q;
            }
        });
        let mut rest = size(&self.r, &self.inverse);
        let (mut energy, mut before) = (0.0, 0.0);
        for iteration in 0..LIMIT {
            cx.check_cancelled()?;
            if rest <= goal {
                if self.cut {
                    // The coarser grids reach nodes that have no equation and no part in any sum above.
                    for (x, inverse) in x.iter_mut().zip(&self.inverse) {
                        *x = if *inverse > 0.0 { *x } else { 0.0 };
                    }
                }
                return Ok(iteration);
            }
            self.precondition(pool);
            if self.direct.is_some() && rest * (rest / before) <= 0.01 * goal {
                // The next step will be as good as the last one was: `rest` is a square.
                change(pool, [&mut *x], |piece, [x]| {
                    x.iter_mut().zip(&self.z[piece]).for_each(|(x, z)| *x += z);
                });
                return Ok(iteration);
            }
            before = rest;
            let new = dot(pool, &self.r, &self.z);
            let beta = if iteration == 0 { 0.0 } else { new / energy };
            energy = new;
            let z = &self.z;
            change(pool, [&mut self.p], |piece, [p]| {
                for (p, z) in p.iter_mut().zip(&z[piece]) {
                    *p = z + beta * *p;
                }
            });
            apply::<f64x4>(pool, &self.layout, &self.eigen, &self.weights, &self.p, &mut self.q);
            let alpha = energy / dot(pool, &self.p, &self.q);
            if !alpha.is_finite() {
                return Err(JobError::NotConverged { iterations: iteration });
            }
            let (p, q, inverse) = (&self.p, &self.q, &self.inverse);
            let sums = change(pool, [&mut self.r, x], |piece, [r, x]| {
                let (p, q, inverse) = (&p[piece.clone()], &q[piece.clone()], &inverse[piece.clone()]);
                for i in 0..piece.len() {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * q[i];
                }
                lanes(r.len(), |i| r[i] * r[i] * inverse[i])
            });
            rest = sums.iter().sum();
        }
        Err(JobError::NotConverged { iterations: LIMIT })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::NativePool;

    /// Against the matrix of each cell, on grids of awkward shapes with cut and empty cells and empty rows.
    #[test]
    fn a_product_is_the_sum_over_the_cells() {
        for cells in [[1, 1, 1], [7, 9, 2], [8, 3, 21], [17, 41, 30], [16, 30, 41], [40, 7, 9]] {
            let layout = Layout::new(cells);
            let row = stored_row(&layout);
            let mut values = vec![0.0; row * cells[1] * cells[2]];
            for (w, values) in values.chunks_exact_mut(row).enumerate() {
                for (i, value) in values[..cells[0]].iter_mut().enumerate() {
                    *value = if w % 5 == 3 || (w * w / 7 % 3 != 0 && i / 8 != w * w % 5) {
                        0.0
                    } else {
                        ((3 * i + 7 * w) % 4) as f64 / 3.0
                    };
                }
            }
            let weights = Weights::new(&layout, values).unwrap();
            let eigen = eigenvalues([1.0, 0.7, 1.6], 1.3);
            let mut x = vec![0.0; layout.len];
            let mut expected = x.clone();
            for k in 0..=cells[2] {
                for j in 0..=cells[1] {
                    for i in 0..=cells[0] {
                        x[layout.node(i, j, k)] = ((i * 7 + j * 5 + k * 3) % 11) as f64 - 4.0;
                    }
                }
            }
            for w in 0..cells[1] * cells[2] {
                let around = layout.around(w % cells[1], w / cells[1]);
                for i in 0..cells[0] {
                    let places: [usize; 8] = std::array::from_fn(|c| around[c >> 1] + i + (c & 1));
                    let mut v = transform(places.map(|p| f64x4::splat(x[p])));
                    v.iter_mut().zip(eigen).for_each(|(v, eigen)| *v *= f64x4::splat(eigen));
                    for (place, v) in places.iter().zip(transform(v)) {
                        expected[*place] += v[0] * weights.values[w * row + i];
                    }
                }
            }
            let mut one: Option<Vec<f64>> = None;
            for threads in [1, 2, 5] {
                let mut y = x.clone();
                let pool = NativePool::new(threads).unwrap();
                apply::<f64x4>(&pool, &layout, &eigen, &weights, &x, &mut y);
                for (y, expected) in y.iter().zip(&expected) {
                    assert!((y - expected).abs() < 1e-12, "{y} instead of {expected}");
                }
                let bits = |y: &[f64]| y.iter().map(|y| y.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&y), bits(one.get_or_insert_with(|| y.clone())));
            }
        }
    }
}
