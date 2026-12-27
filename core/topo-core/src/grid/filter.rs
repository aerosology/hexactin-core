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
use std::ops::{AddAssign, Div};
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

fn apply<L: Lanes>(
    pool: &Pool,
    layout: &Layout,
    eigen: &[f64; 8],
    weights: &[L::Real],
    x: &[L::Real],
    y: &mut [L::Real],
) {
    assert!(x.len() == layout.len && y.len() == layout.len);
    change(pool, [&mut *y], |_, [y]| y.fill(L::Real::default()));
    let y = Parts::new(y);
    let eigen = eigen.map(L::splat);
    let row = stored_row(layout);
    layout.cell_rows(pool, 5, &|j, k| {
        let around = layout.around(j, k);
        let weights = &weights[(j + layout.cells[1] * k) * row..][..row];
        for i in (0..layout.cells[0]).step_by(L::N) {
            let weight = L::load(&weights[i..]);
            if weight.total() == 0.0 {
                continue;
            }
            // SAFETY: the length is checked above, and `i` lies in the row.
            let mut v = transform::<L>(unsafe { layout.corners(x.as_ptr(), &around, i) });
            for (v, eigen) in v.iter_mut().zip(eigen) {
                *v = *v * eigen;
            }
            let sums = transform(v).map(|v| v * weight);
            // SAFETY: as above, and `cell_rows` gives the four rows to nobody else at the same time.
            unsafe { layout.add_to_corners(sums, y.as_ptr(), &around, i) };
        }
    });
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
    weights: Vec<f32>,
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
            weights,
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
    weights: Vec<f64>,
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
            weights,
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
        self.weights[cell / nx * stored_row(&self.layout) + cell % nx]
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
            let (cell, weights) = (&cell[w * nx..][..nx], &self.weights[w * stored_row(layout)..][..nx]);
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
            let weights = &self.weights[w * stored_row(layout)..];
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
            direct.factorized = direct.factorized || direct.factorize(cx, &self.layout, &self.eigen, &self.weights)?;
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
