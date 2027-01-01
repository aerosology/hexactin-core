//! The preconditioner of the elasticity solver: one cycle of geometric multigrid in single precision. The finest
//! level has no matrix; the coarser ones are Pᵀ K P with its 27 neighbors per node. Chebyshev polynomials over the
//! inverted 3×3 blocks of the diagonal smooth; the coarsest level is solved directly.
//!
//! Coarse cells are too stiff for struts that are thinner than they are, and for the soft surroundings of small stiff
//! bodies. So the levels between the finest and the coarsest are solved with two steps of conjugate gradients instead of
//! one cycle (a K-cycle: Notay, Vassilevski 2008), which finds the right length of each correction.

use super::coarsen::Coarsening;
use super::elasticity::{BLOCK, Density, Elasticity, FAR, NEAR, cell_matrices, stored_row};
use super::layout::{Field, Lanes, Layout};
use crate::accelerator::Grid;
use crate::banded::Banded;
use crate::faces::Face;
use crate::job::{Context, JobError, try_collect, try_vec};
use crate::pool::{Parts, Pool};
use crate::vector::{self, change, chebyshev, lanes, slices, slices_mut};
use std::collections::BTreeMap;
use std::ops::{AddAssign, Mul};
use std::simd::{f32x8, f64x4};
use std::sync::Arc;

/// Of the smoothing polynomial, which covers the eigenvalues from the largest down to a sixth of it.
const DEGREE: usize = 2;
const RANGE: f64 = 6.0;
/// The estimate of the largest eigenvalue comes from below.
const MARGIN: f64 = 1.1;
/// A level with fewer cells is solved directly.
const COARSEST: usize = 200;
/// On the graphics card only so many of the coarser levels get two steps: there a small level takes as long as a large one.
const TWICE_ON_CARD: usize = 2;
const STENCIL: usize = 243;

type Packed = [f64x4; 75];
type Full = [[f64; 24]; 24];

const NOTHING: Packed = [f64x4::from_array([0.0; 4]); 75];

fn pack(full: &Full) -> Packed {
    let mut packed = [0.0; 300];
    let upper = full.iter().enumerate().flat_map(|(r, row)| &row[r..]);
    packed.iter_mut().zip(upper).for_each(|(p, x)| *p = *x);
    std::array::from_fn(|i| f64x4::from_slice(&packed[4 * i..]))
}

fn unpack(packed: &Packed) -> Full {
    let mut full = [[0.0; 24]; 24];
    let mut values = packed.iter().flat_map(|p| p.to_array());
    for r in 0..24 {
        for c in r..24 {
            let x = values.next().unwrap_or(0.0);
            full[r][c] = x;
            full[c][r] = x;
        }
    }
    full
}

/// Pᵀ K P for a fine cell whose corners take their values from those of the coarse cell with `weights`.
fn project(weights: &[[f64; 8]; 8], k: &Full) -> Full {
    let mut half = [[0.0; 24]; 24];
    let mut full = [[0.0; 24]; 24];
    let pairs = || {
        (0..64)
            .map(|p| (p / 8, p % 8, weights[p / 8][p % 8]))
            .filter(|p| p.2 != 0.0)
    };
    for (f, c, w) in pairs() {
        for r in 0..3 {
            for (to, k) in half[3 * c + r].iter_mut().zip(&k[3 * f + r]) {
                *to += w * k;
            }
        }
    }
    // The same from the other side; `half` is read by columns, so its transpose comes first.
    let turned: Full = std::array::from_fn(|r| std::array::from_fn(|c| half[c][r]));
    for (f, c, w) in pairs() {
        for r in 0..3 {
            for (to, h) in full[3 * c + r].iter_mut().zip(&turned[3 * f + r]) {
                *to += w * h;
            }
        }
    }
    full
}

fn project_scalar(weights: &[[f64; 8]; 8], k: &[[f64; 8]; 8]) -> [[f64; 8]; 8] {
    let times = |k: &[[f64; 8]; 8]| -> [[f64; 8]; 8] {
        std::array::from_fn(|c| std::array::from_fn(|j| (0..8).map(|f| weights[f][c] * k[j][f]).sum()))
    };
    times(&times(k))
}

/// The matrices of the Gauss points of a fine cell, seen from the coarse cell.
type Shares = [Packed; 8];

enum Matrix {
    None,
    /// For each row of nodes [`STENCIL`] rows: neighbor · 9 + row of the block · 3 + column.
    Stencil(Vec<f32>),
}

pub type Estimate = (f64, Field<f32>);

struct Level {
    layout: Layout,
    matrix: Matrix,
    /// Six values per node in the order of [`BLOCK`].
    inverse: Vec<f32>,
    largest: f64,
    /// The vector whose growth measures `largest`.
    probe: Field<f32>,
    x: Field<f32>,
    b: Field<f32>,
    r: Field<f32>,
    d: Field<f32>,
    /// The first of two steps and the forces that belong to it; empty where there is only one.
    first: [Field<f32>; 2],
}

/// What depends on where the part is held
pub struct Supports {
    held: Held<f32>,
    /// In the order of the cells of level 1.
    springs: Vec<Spring>,
    /// In the order of the cells of level 1.
    faces: Vec<FacePlace>,
    /// For every fine cell the entry in `shares`; cells with the same place and fixed components share one.
    kind: Vec<u32>,
    shares: Vec<Shares>,
}

impl Supports {
    /// `cell` has the matrices of a cell, `weights` those of the `step` to level 1.
    fn new(
        step: &Coarsening,
        weights: &[[[f64; 8]; 8]; 8],
        cell: &[Full; 8],
        held: &Held<f64>,
        inside: &[f32],
    ) -> Result<Self, JobError> {
        let (kind, shares) = kinds(step, weights, cell, &held.fixed, inside)?;
        Ok(Self {
            springs: springs(step, held),
            faces: face_places(step, held)?,
            held: Held {
                fixed: held.fixed.clone(),
                springs: held
                    .springs
                    .each_ref()
                    .map(|s| s.iter().map(|(node, k)| (*node, *k as f32)).collect()),
                faces: try_collect(held.faces.iter().map(Face::single))?,
            },
            kind,
            shares,
        })
    }
}

pub struct Multigrid {
    size: [f64; 3],
    poisson: f64,
    material: Elasticity<f32x8>,
    void: f64,
    levels: Vec<Level>,
    steps: Vec<Coarsening>,
    /// `weights[l][place]` of `steps[l]`.
    weights: Vec<[[[f64; 8]; 8]; 8]>,
    supports: Supports,
    /// Of the Gauss points: `[corner][entry][q]`.
    blocks: [[[f32x8; 8]; 6]; 8],
    direct: Banded,
    order: Vec<usize>,
    solution: Vec<f64>,
}

pub fn field<T: Clone>(zero: T, len: usize) -> Result<Field<T>, JobError> {
    Ok([
        try_vec(zero.clone(), len)?,
        try_vec(zero.clone(), len)?,
        try_vec(zero, len)?,
    ])
}

/// Components that stay at 0 or are held by springs. Nodes are places in the padded numbering.
pub struct Held<T> {
    /// Per component; nodes without a cell count as fixed.
    pub fixed: Arc<[Vec<u32>; 3]>,
    pub springs: [Vec<(u32, T)>; 3],
    pub faces: Vec<Face<T>>,
}

impl<T: Copy + Default + AddAssign + Mul<Output = T>> Held<T> {
    pub fn clear(&self, field: &mut Field<T>) {
        for (values, fixed) in field.iter_mut().zip(&*self.fixed) {
            for &node in fixed {
                values[node as usize] = T::default();
            }
        }
    }

    pub fn apply(&self, u: &Field<T>, f: &mut Field<T>) {
        for face in &self.faces {
            face.add_forces(u, f);
        }
        self.clear(f);
        for ((f, u), springs) in f.iter_mut().zip(u).zip(&self.springs) {
            for &(node, stiffness) in springs {
                f[node as usize] += stiffness * u[node as usize];
            }
        }
    }
}

/// Any vector without symmetry, always the same one.
fn probe(layout: &Layout) -> Result<Field<f32>, JobError> {
    let mut field = field(0.0, layout.len)?;
    for (c, values) in field.iter_mut().enumerate() {
        for k in 0..=layout.cells[2] {
            for j in 0..=layout.cells[1] {
                for i in 0..=layout.cells[0] {
                    let mixed = (i * 7919 + j * 104_729 + k * 1_299_709 + c * 15_485_863) % 1000;
                    values[layout.node(i, j, k)] = mixed as f32 / 500.0 - 1.0;
                }
            }
        }
    }
    Ok(field)
}

/// Adds the matrix of the cell `at` to the stencils of its nodes.
///
/// # Safety
/// Nobody else may use the rows of nodes around the cell at the same time.
unsafe fn assemble(layout: &Layout, stencil: &Parts<'_, f32>, at: [usize; 3], k: &Full) {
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

fn invert(pool: &Pool, blocks: &mut [f32]) {
    let len = blocks.len() / 6;
    if len == 0 {
        return;
    }
    let mut entries = blocks.chunks_exact_mut(len);
    let entries: [&mut [f32]; 6] = std::array::from_fn(|_| entries.next().unwrap_or_default());
    change(pool, entries, |piece, mut m| {
        for i in 0..piece.len() {
            let [a, b, c, d, e, f] = std::array::from_fn(|entry| f64::from(m[entry][i]));
            let (aa, bb, cc) = (d * f - e * e, c * e - b * f, b * e - c * d);
            let determinant = a * aa + b * bb + c * cc;
            if determinant > 0.0 {
                let inverse = [aa, bb, cc, a * f - c * c, b * c - a * e, a * d - b * b];
                for (m, x) in m.iter_mut().zip(inverse) {
                    m[i] = (x / determinant) as f32;
                }
            } else {
                m.iter_mut().for_each(|m| m[i] = 0.0);
            }
        }
    });
}

fn norm(pool: &Pool, x: &Field<f32>) -> f64 {
    vector::sum(pool, x[0].len(), |piece| {
        x.iter()
            .map(|x| {
                let x = &x[piece.clone()];
                lanes(x.len(), |i| f64::from(x[i]) * f64::from(x[i]))
            })
            .sum()
    })
    .sqrt()
}

struct Finest<'a> {
    material: &'a Elasticity<f32x8>,
    density: &'a Density<f32>,
    held: &'a Held<f32>,
}

/// The springs of one fine node, given to one of the cells around it.
struct Spring {
    /// The cell of level 1 around that cell.
    parent: usize,
    /// Its place in there and the corner where the node is.
    place: usize,
    corner: usize,
    stiffness: [f64; 3],
}

/// Where a spring over a face lies.
struct FacePlace {
    parent: usize,
    place: usize,
    face: usize,
    /// Per direction, the corners that are not fixed.
    free: [[bool; 8]; 3],
}

impl Level {
    fn new(layout: Layout, finest: bool, twice: bool) -> Result<Self, JobError> {
        let vector = || field(0.0, layout.len);
        Ok(Self {
            layout,
            matrix: if finest {
                Matrix::None
            } else {
                Matrix::Stencil(try_vec(0.0, STENCIL * layout.row * layout.rows())?)
            },
            inverse: try_vec(0.0, 6 * layout.len)?,
            largest: 0.0,
            probe: probe(&layout)?,
            x: vector()?,
            b: if finest { Field::default() } else { vector()? },
            r: vector()?,
            d: vector()?,
            first: if twice {
                [vector()?, vector()?]
            } else {
                Default::default()
            },
        })
    }

    fn apply(&self, pool: &Pool, finest: &Finest<'_>, x: &Field<f32>, y: &mut Field<f32>) {
        match &self.matrix {
            Matrix::None => {
                finest.material.apply(pool, &self.layout, finest.density, x, y);
                finest.held.apply(x, y);
            }
            Matrix::Stencil(matrix) => multiply(pool, &self.layout, matrix, x, y),
        }
    }

    fn steps_twice(&self) -> bool {
        !self.first[0][0].is_empty()
    }

    fn grid(&self, halved: [bool; 3], twice: bool) -> Grid<'_> {
        let mut steps = chebyshev(self.largest / RANGE, self.largest).map(|(keep, add)| [keep, add]);
        Grid {
            cells: self.layout.cells,
            row: self.layout.row,
            len: self.layout.len,
            halved,
            twice,
            matrix: match &self.matrix {
                Matrix::None => &[],
                Matrix::Stencil(matrix) => matrix,
            },
            inverse: &self.inverse,
            steps: [(); DEGREE].map(|()| steps.next().unwrap_or_default()),
        }
    }

    /// With `from_zero` the old `x` counts as 0.
    fn smooth(&mut self, pool: &Pool, finest: &Finest<'_>, b: &Field<f32>, from_zero: bool) {
        let factors = chebyshev(self.largest / RANGE, self.largest);
        for (step, (keep, add)) in factors.take(DEGREE).enumerate() {
            let zero = step == 0 && from_zero;
            if !zero {
                let mut r = std::mem::take(&mut self.r);
                self.apply(pool, finest, &self.x, &mut r);
                self.r = r;
            }
            self.correct(pool, b, zero, keep, add);
        }
    }

    /// d = `keep` d + `add` D⁻¹ (b - r) and x += d; with `zero`, r and the old x count as 0.
    fn correct(&mut self, pool: &Pool, b: &Field<f32>, zero: bool, keep: f64, add: f64) {
        let len = self.layout.len;
        let (r, inverse) = (&self.r, &self.inverse);
        let ([x0, x1, x2], [d0, d1, d2]) = (slices_mut(&mut self.x), slices_mut(&mut self.d));
        let (keep, add) = (f32x8::splat(keep as f32), f32x8::splat(add as f32));
        change(pool, [x0, x1, x2, d0, d1, d2], |piece, [x0, x1, x2, d0, d1, d2]| {
            let (x, d) = ([x0, x1, x2], [d0, d1, d2]);
            let (size, start) = (piece.len(), piece.start);
            let b = b.each_ref().map(|b| &b[piece.clone()]);
            let r = r.each_ref().map(|r| &r[piece.clone()]);
            let m: [&[f32]; 6] = std::array::from_fn(|e| &inverse[e * len + start..][..size]);
            // The length of every array is a multiple of 8.
            for i in (0..size).step_by(8) {
                let q: [f32x8; 3] = std::array::from_fn(|c| {
                    let b = f32x8::load(&b[c][i..]);
                    if zero { b } else { b - f32x8::load(&r[c][i..]) }
                });
                let m = m.map(|m| f32x8::load(&m[i..]));
                let z = [
                    m[0] * q[0] + m[1] * q[1] + m[2] * q[2],
                    m[1] * q[0] + m[3] * q[1] + m[4] * q[2],
                    m[2] * q[0] + m[4] * q[1] + m[5] * q[2],
                ];
                for c in 0..3 {
                    let step = keep * f32x8::load(&d[c][i..]) + add * z[c];
                    step.copy_to_slice(&mut d[c][i..]);
                    let new = if zero { step } else { f32x8::load(&x[c][i..]) + step };
                    new.copy_to_slice(&mut x[c][i..]);
                }
            }
        });
    }

    /// Measures the largest eigenvalue of D⁻¹ K by repeated products, starting from the vector of the last time.
    fn measure(&mut self, pool: &Pool, finest: &Finest<'_>) {
        let first = self.largest == 0.0;
        let mut growth = 0.0;
        for _ in 0..if first { 15 } else { 2 } {
            let scale = 1.0 / norm(pool, &self.probe) as f32;
            for x in &mut self.probe {
                x.iter_mut().for_each(|x| *x *= scale);
            }
            if matches!(self.matrix, Matrix::None) {
                finest.held.clear(&mut self.probe);
            }
            let mut r = std::mem::take(&mut self.r);
            self.apply(pool, finest, &self.probe, &mut r);
            let len = self.layout.len;
            for i in 0..len {
                let m: [f32; 6] = std::array::from_fn(|e| self.inverse[e * len + i]);
                let q = [r[0][i], r[1][i], r[2][i]];
                self.probe[0][i] = m[0] * q[0] + m[1] * q[1] + m[2] * q[2];
                self.probe[1][i] = m[1] * q[0] + m[3] * q[1] + m[4] * q[2];
                self.probe[2][i] = m[2] * q[0] + m[4] * q[1] + m[5] * q[2];
            }
            self.r = r;
            growth = norm(pool, &self.probe);
        }
        // Two products find a sudden rise only in part, so an old bound is given up slowly.
        let (new, old) = (MARGIN * growth, 0.98 * self.largest);
        self.largest = if new > old { new } else { old };
    }
}

fn multiply(pool: &Pool, layout: &Layout, matrix: &[f32], x: &Field<f32>, y: &mut Field<f32>) {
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

impl Multigrid {
    /// `held` are the supports, `inside` the shares as in [`Density::inside`].
    pub fn new(
        finest: Layout,
        size: [f64; 3],
        poisson: f64,
        epsilon: f64,
        held: &Held<f64>,
        inside: &[f32],
    ) -> Result<Self, JobError> {
        let (mut steps, mut layout, mut edge) = (vec![], finest, size);
        while steps.is_empty() || layout.cell_count() >= COARSEST {
            let Some((step, next)) = Coarsening::new(layout, edge) else {
                break;
            };
            steps.push(step);
            (layout, edge) = (step.coarse, next);
        }
        if steps.is_empty() {
            steps.push(Coarsening::none(finest));
        }
        let mut levels = vec![Level::new(finest, true, false)?];
        for (n, step) in steps.iter().enumerate() {
            levels.push(Level::new(step.coarse, false, n + 1 < steps.len())?);
        }

        let cell = cell_matrices(size, poisson);
        let weights: Vec<_> = steps
            .iter()
            .map(|s| std::array::from_fn(|place| s.weights(place)))
            .collect();
        let supports = Supports::new(&steps[0], &weights[0], &cell, held, inside)?;
        let blocks = std::array::from_fn(|corner| {
            BLOCK.map(|(r, c)| std::array::from_fn(|q| f32x8::splat(cell[q][3 * corner + r][3 * corner + c] as f32)))
        });

        // The shortest directions come first, which keeps the band narrow.
        let mut axes = [0, 1, 2];
        axes.sort_by_key(|&d| layout.cells[d]);
        let count = layout.cells.map(|c| c + 1);
        let place = |at: [usize; 3]| at[axes[0]] + count[axes[0]] * (at[axes[1]] + count[axes[1]] * at[axes[2]]);
        let mut order = vec![];
        for k in 0..count[2] {
            for j in 0..count[1] {
                order.extend((0..count[0]).map(|i| place([i, j, k])));
            }
        }
        let furthest = 1 + count[axes[0]] * (1 + count[axes[1]]);
        Ok(Self {
            size,
            poisson,
            material: Elasticity::new(size, poisson, epsilon),
            void: epsilon,
            levels,
            weights,
            supports,
            blocks,
            direct: Banded::new(3 * order.len(), 3 * furthest + 2)?,
            solution: vec![0.0; 3 * order.len()],
            order,
            steps,
        })
    }

    /// For the same cells held in another way
    pub fn supports(&self, held: &Held<f64>, inside: &[f32]) -> Result<Supports, JobError> {
        let cell = cell_matrices(self.size, self.poisson);
        Supports::new(&self.steps[0], &self.weights[0], &cell, held, inside)
    }

    /// Takes effect with the next [`Multigrid::update`].
    pub fn swap_supports(&mut self, supports: &mut Supports) {
        std::mem::swap(&mut self.supports, supports);
    }

    /// Makes it a V-cycle, which is linear and symmetric.
    #[cfg(test)]
    pub fn step_once(&mut self) {
        self.levels
            .iter_mut()
            .for_each(|level| level.first = Default::default());
    }

    /// Restarts and returns the estimates of the eigenvalues, for a density that has little to do with the one before.
    pub fn forget(&mut self) -> Result<Vec<Estimate>, JobError> {
        let fresh = self.levels.iter().map(|level| Ok((0.0, probe(&level.layout)?)));
        let mut estimates = fresh.collect::<Result<Vec<_>, JobError>>()?;
        self.swap(&mut estimates);
        Ok(estimates)
    }

    pub fn swap(&mut self, estimates: &mut [Estimate]) {
        for (level, (largest, probe)) in self.levels.iter_mut().zip(estimates) {
            std::mem::swap(&mut level.largest, largest);
            std::mem::swap(&mut level.probe, probe);
        }
    }

    pub fn update(&mut self, cx: &Context<'_>, density: &Density<f32>, faces: &[Face<f64>]) -> Result<(), JobError> {
        let pool = cx.pool;
        for (to, from) in self.supports.held.faces.iter_mut().zip(faces) {
            to.stiffness = from.stiffness.map(|k| k as f32);
        }
        self.invert_finest(pool, density);
        cx.check_cancelled()?;
        self.assemble_levels(cx, density)?;
        for level in &mut self.levels[1..] {
            invert_stencil(pool, level);
        }
        let finest = Finest {
            material: &self.material,
            density,
            held: &self.supports.held,
        };
        let smoothed = self.levels.len() - 1;
        for level in &mut self.levels[..smoothed] {
            cx.check_cancelled()?;
            level.measure(pool, &finest);
        }
        self.factorize();
        Ok(())
    }

    fn invert_finest(&mut self, pool: &Pool, density: &Density<f32>) {
        let level = &mut self.levels[0];
        let layout = level.layout;
        level.inverse.fill(0.0);
        let to = Parts::new(&mut level.inverse);
        layout.cell_rows(pool, 30, &|j, k| {
            let around = layout.around(j, k);
            for i in (0..layout.cells[0]).step_by(8) {
                let e = self.material.stiffness(&layout, density, j, k, i);
                for (corner, entries) in self.blocks.iter().enumerate() {
                    for (entry, shares) in entries.iter().enumerate() {
                        let value = e
                            .iter()
                            .zip(shares)
                            .fold(f32x8::splat(0.0), |sum, (e, share)| sum + e * share);
                        let start = entry * layout.len + around[corner >> 1] + i + (corner & 1);
                        // SAFETY: `cell_rows` gives the four rows to nobody else at the same time.
                        let at = unsafe { to.part(start, 8) };
                        (f32x8::load(at) + value).copy_to_slice(at);
                    }
                }
            }
        });
        for (component, springs) in self.supports.held.springs.iter().enumerate() {
            let entry = [0, 3, 5][component];
            for &(node, stiffness) in springs {
                level.inverse[entry * layout.len + node as usize] += stiffness;
            }
        }
        for face in &self.supports.held.faces {
            for (entry, stiffness) in [0, 3, 5].into_iter().zip(face.stiffness) {
                for (corner, &node) in face.nodes.iter().enumerate() {
                    level.inverse[entry * layout.len + node as usize] += stiffness * face.shape[corner][corner];
                }
            }
        }
        for (component, fixed) in self.supports.held.fixed.iter().enumerate() {
            for &node in fixed {
                for (entry, (r, c)) in BLOCK.into_iter().enumerate() {
                    if r == component || c == component {
                        level.inverse[entry * layout.len + node as usize] = if r == c { 1.0 } else { 0.0 };
                    }
                }
            }
        }
        invert(pool, &mut level.inverse);
    }

    fn first_matrix(&self, density: &Density<f32>, cell: [usize; 3]) -> Full {
        let fine = &self.levels[0].layout;
        let mut sum = NOTHING;
        for (_, [i, j, k]) in self.steps[0].cells_in(cell) {
            let kind = self.supports.kind[i + fine.cells[0] * (j + fine.cells[1] * k)];
            if kind == OUTSIDE {
                continue;
            }
            let shares = &self.supports.shares[kind as usize];
            for (e, share) in stiffness(fine, density, self.void, [i, j, k]).into_iter().zip(shares) {
                let e = f64x4::splat(e);
                for (sum, share) in sum.iter_mut().zip(share) {
                    *sum += e * share;
                }
            }
        }
        let mut full = unpack(&sum);
        let [nx, ny, _] = self.steps[0].coarse.cells;
        let number = cell[0] + nx * (cell[1] + ny * cell[2]);
        let first = self.supports.springs.partition_point(|s| s.parent < number);
        for spring in self.supports.springs[first..].iter().take_while(|s| s.parent == number) {
            // Pᵀ K P for a matrix K with the stiffness on its diagonal
            let weights = &self.weights[0][spring.place][spring.corner];
            for (p, a) in weights.iter().enumerate() {
                for (q, b) in weights.iter().enumerate() {
                    for (c, stiffness) in spring.stiffness.iter().enumerate() {
                        full[3 * p + c][3 * q + c] += a * b * stiffness;
                    }
                }
            }
        }
        let first = self.supports.faces.partition_point(|f| f.parent < number);
        for at in self.supports.faces[first..].iter().take_while(|f| f.parent == number) {
            let face = &self.supports.held.faces[at.face];
            for (c, stiffness) in face.stiffness.into_iter().enumerate() {
                let shape: [[f64; 8]; 8] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        if at.free[c][i] && at.free[c][j] {
                            f64::from(stiffness) * f64::from(face.shape[i][j])
                        } else {
                            0.0
                        }
                    })
                });
                let projected = project_scalar(&self.weights[0][at.place], &shape);
                for (p, row) in projected.iter().enumerate() {
                    for (q, x) in row.iter().enumerate() {
                        full[3 * p + c][3 * q + c] += x;
                    }
                }
            }
        }
        full
    }

    fn assemble_levels(&mut self, cx: &Context<'_>, density: &Density<f32>) -> Result<(), JobError> {
        let mut matrices: Vec<Vec<f32>> = vec![];
        for level in &mut self.levels[1..] {
            if let Matrix::Stencil(matrix) = &mut level.matrix {
                matrices.push(std::mem::take(matrix));
            }
        }
        let filled = self.fill(cx, density, &mut matrices);
        for (level, matrix) in self.levels[1..].iter_mut().zip(matrices) {
            level.matrix = Matrix::Stencil(matrix);
        }
        filled
    }

    fn fill(&self, cx: &Context<'_>, density: &Density<f32>, matrices: &mut [Vec<f32>]) -> Result<(), JobError> {
        for matrix in matrices.iter_mut() {
            matrix.fill(0.0);
        }
        let stencils: Vec<_> = matrices.iter_mut().map(|m| Parts::new(m)).collect();
        let layout = |l: usize| self.levels[l].layout;
        if self.steps.len() == 1 {
            let first = layout(1);
            first.cell_rows(cx.pool, 10_000, &|j, k| {
                for i in 0..first.cells[0] {
                    let matrix = self.first_matrix(density, [i, j, k]);
                    // SAFETY: `cell_rows` gives the rows around the cell to nobody else at the same time.
                    unsafe { assemble(&first, &stencils[0], [i, j, k], &matrix) };
                }
            });
            return Ok(());
        }
        // The matrices of the cells of level 1 would need more memory than all the rest, so they are not kept.
        let mut cells: Vec<Packed> = vec![];
        for l in 2..=self.steps.len() {
            cx.check_cancelled()?;
            let (step, fine, coarse) = (&self.steps[l - 1], layout(l - 1), layout(l));
            let mut next = try_vec(NOTHING, coarse.cell_count())?;
            let kept = Parts::new(&mut next);
            coarse.cell_rows(cx.pool, 10_000, &|j, k| {
                for i in 0..coarse.cells[0] {
                    let mut sum = [[0.0; 24]; 24];
                    for (place, at) in step.cells_in([i, j, k]) {
                        let matrix = if l == 2 {
                            let matrix = self.first_matrix(density, at);
                            // SAFETY: rows of level 2 without a common node have no common node of level 1 around them.
                            unsafe { assemble(&fine, &stencils[0], at, &matrix) };
                            matrix
                        } else {
                            unpack(&cells[at[0] + fine.cells[0] * (at[1] + fine.cells[1] * at[2])])
                        };
                        let projected = project(&self.weights[l - 1][place], &matrix);
                        for (sum, row) in sum.iter_mut().flatten().zip(projected.iter().flatten()) {
                            *sum += row;
                        }
                    }
                    // SAFETY: `cell_rows` gives the rows around the cell to nobody else at the same time.
                    unsafe { assemble(&coarse, &stencils[l - 1], [i, j, k], &sum) };
                    // SAFETY: every cell has its own element.
                    unsafe { kept.part(i + coarse.cells[0] * (j + coarse.cells[1] * k), 1)[0] = pack(&sum) };
                }
            });
            cells = next;
        }
        Ok(())
    }

    fn factorize(&mut self) {
        let Some(level) = self.levels.last() else { return };
        let Matrix::Stencil(matrix) = &level.matrix else { return };
        let layout = &level.layout;
        let [nx, ny, nz] = layout.cells.map(|c| c + 1);
        self.direct.clear();
        for (node, &index) in self.order.iter().enumerate() {
            let (i, w) = (node % nx, node / nx);
            let (j, k) = (w % ny, w / ny);
            for n in 0..27 {
                // One more than the neighbor's position
                let (x, y, z) = (i + n % 3, j + n / 3 % 3, k + n / 9);
                if !(1..=nx).contains(&x) || !(1..=ny).contains(&y) || !(1..=nz).contains(&z) {
                    continue;
                }
                let other = self.order[x - 1 + nx * (y - 1 + ny * (z - 1))];
                for entry in 0..9 {
                    let (row, column) = (3 * index + entry / 3, 3 * other + entry % 3);
                    if column <= row {
                        let value = matrix[(STENCIL * w + 9 * n + entry) * layout.row + i];
                        self.direct.set(row, column, f64::from(value));
                    }
                }
            }
        }
        self.direct.factorize();
    }

    /// Three rows per node, x first, without padding.
    pub fn inverse_of_coarsest(&self, pool: &Pool) -> Result<Vec<f32>, JobError> {
        let n = self.solution.len();
        let mut inverse = try_vec(0.0, n * n)?;
        let to = Parts::new(&mut inverse);
        let mut place = vec![0; self.order.len()];
        for (node, index) in self.order.iter().enumerate() {
            place[*index] = node;
        }
        pool.run(n, 1, &|column| {
            let mut x = vec![0.0; n];
            x[3 * self.order[column / 3] + column % 3] = 1.0;
            self.direct.solve(&mut x);
            // SAFETY: every item has its own row; the matrix is symmetric.
            let row = unsafe { to.part(n * column, n) };
            for (x, node) in x.as_chunks::<3>().0.iter().zip(&place) {
                row[3 * node..][..3]
                    .iter_mut()
                    .zip(x)
                    .for_each(|(to, x)| *to = *x as f32);
            }
        });
        Ok(inverse)
    }

    pub fn grids(&self) -> Vec<Grid<'_>> {
        let halved = self.steps.iter().map(|s| s.halved).chain([[false; 3]]);
        self.levels
            .iter()
            .zip(halved)
            .enumerate()
            .map(|(n, (level, halved))| level.grid(halved, n <= TWICE_ON_CARD && level.steps_twice()))
            .collect()
    }

    /// One cycle for K x = `b`: positive, but not quite linear in `b`.
    pub fn solve(&mut self, pool: &Pool, density: &Density<f32>, b: &Field<f32>) -> &Field<f32> {
        let finest = Finest {
            material: &self.material,
            density,
            held: &self.supports.held,
        };
        let (order, solution, direct) = (&self.order, &mut self.solution, &self.direct);
        let mut end = |layout: &Layout, b: &Field<f32>, x: &mut Field<f32>| {
            let nodes = layout.cells[0] + 1;
            let place = |node: usize| layout.node(0, 0, 0) + node / nodes * layout.row + node % nodes;
            for (node, &index) in order.iter().enumerate() {
                for (c, b) in b.iter().enumerate() {
                    solution[3 * index + c] = f64::from(b[place(node)]);
                }
            }
            direct.solve(solution);
            for (node, &index) in order.iter().enumerate() {
                for (c, x) in x.iter_mut().enumerate() {
                    x[place(node)] = solution[3 * index + c] as f32;
                }
            }
        };
        cycle(pool, &finest, &mut self.levels, &self.steps, b, &mut end);
        &self.levels[0].x
    }
}

type Direct<'a> = dyn FnMut(&Layout, &Field<f32>, &mut Field<f32>) + 'a;

/// Solves roughly on the first of `levels`; `direct` solves on the last one.
fn cycle(
    pool: &Pool,
    finest: &Finest<'_>,
    levels: &mut [Level],
    steps: &[Coarsening],
    b: &Field<f32>,
    direct: &mut Direct<'_>,
) {
    let Some((level, coarser)) = levels.split_first_mut() else {
        return;
    };
    let (Some(step), Some(next)) = (steps.first(), coarser.first_mut()) else {
        return direct(&level.layout, b, &mut level.x);
    };
    level.smooth(pool, finest, b, true);
    let mut r = std::mem::take(&mut level.r);
    level.apply(pool, finest, &level.x, &mut r);
    let mut coarse = std::mem::take(&mut next.b);
    change(pool, slices_mut(&mut r), |piece, r| {
        for (r, b) in r.into_iter().zip(b) {
            r.iter_mut().zip(&b[piece.clone()]).for_each(|(r, b)| *r = b - *r);
        }
    });
    step.restrict(pool, slices(&r), slices_mut(&mut coarse));
    level.r = r;
    if next.steps_twice() {
        cycle_twice(pool, finest, coarser, &steps[1..], &mut coarse, direct);
    } else {
        cycle(pool, finest, coarser, &steps[1..], &coarse, direct);
    }
    let next = &mut coarser[0];
    next.b = coarse;
    step.prolong(pool, slices(&next.x), slices_mut(&mut level.x));
    if matches!(level.matrix, Matrix::None) {
        finest.held.clear(&mut level.x);
    }
    level.smooth(pool, finest, b, false);
}

/// Two steps of conjugate gradients on the first of `levels`, with a cycle as their preconditioner. Uses up `b`.
fn cycle_twice(
    pool: &Pool,
    finest: &Finest<'_>,
    levels: &mut [Level],
    steps: &[Coarsening],
    b: &mut Field<f32>,
    direct: &mut Direct<'_>,
) {
    cycle(pool, finest, levels, steps, b, direct);
    let [mut p, mut kp] = std::mem::take(&mut levels[0].first);
    std::mem::swap(&mut p, &mut levels[0].x);
    levels[0].apply(pool, finest, &p, &mut kp);
    let [work, energy] = products(pool, &p, [b, &kp]);
    // Without forces everything is 0.
    let length = if energy > 0.0 { work / energy } else { 0.0 };
    add(pool, 1.0, b, -length, &kp);
    cycle(pool, finest, levels, steps, b, direct);
    let level = &mut levels[0];
    let mut kx = std::mem::take(&mut level.r);
    level.apply(pool, finest, &level.x, &mut kx);
    let [work, shared, own] = products(pool, &level.x, [b, &kp, &kx]);
    let shared = if energy > 0.0 { shared / energy } else { 0.0 };
    let left = own - shared * shared * energy;
    let second = if left > 0.0 { work / left } else { 0.0 };
    add(pool, second, &mut level.x, length - second * shared, &p);
    level.r = kx;
    level.first = [p, kp];
}

/// x · y for each of `y`
fn products<const N: usize>(pool: &Pool, x: &Field<f32>, y: [&Field<f32>; N]) -> [f64; N] {
    vector::sums(pool, x[0].len(), |piece| {
        y.map(|y| {
            let pairs = x.iter().zip(y).map(|(x, y)| (&x[piece.clone()], &y[piece.clone()]));
            pairs
                .map(|(x, y)| lanes(x.len(), |i| f64::from(x[i]) * f64::from(y[i])))
                .sum()
        })
    })
}

/// `to` = `keep` · `to` + `share` · `x`
fn add(pool: &Pool, keep: f64, to: &mut Field<f32>, share: f64, x: &Field<f32>) {
    let (keep, share) = (keep as f32, share as f32);
    change(pool, slices_mut(to), |piece, to| {
        for (to, x) in to.into_iter().zip(x) {
            to.iter_mut()
                .zip(&x[piece.clone()])
                .for_each(|(to, x)| *to = keep * *to + share * x);
        }
    });
}

/// Inverts the blocks on the diagonal of a stencil. A component that no cell or only fixed nodes reach has an empty
/// row; it counts as 1 here. Not in the matrix: the next level interpolates to such nodes, and would be held by them.
fn invert_stencil(pool: &Pool, level: &mut Level) {
    let Level {
        layout,
        matrix,
        inverse,
        ..
    } = level;
    let Matrix::Stencil(matrix) = matrix else { return };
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

fn springs(step: &Coarsening, held: &Held<f64>) -> Vec<Spring> {
    let mut at_nodes = BTreeMap::new();
    for (c, springs) in held.springs.iter().enumerate() {
        for &(node, stiffness) in springs {
            at_nodes.entry(node as usize).or_insert([0.0; 3])[c] = stiffness;
        }
    }
    let mut springs: Vec<Spring> = at_nodes
        .into_iter()
        .map(|(node, stiffness)| {
            let node = step.fine.position(node);
            let cell: [usize; 3] = std::array::from_fn(|d| node[d].min(step.fine.cells[d] - 1));
            let (parent, place) = step.parent(cell);
            Spring {
                parent,
                place,
                corner: (0..3).map(|d| (node[d] - cell[d]) << d).sum(),
                stiffness,
            }
        })
        .collect();
    springs.sort_by_key(|s| s.parent);
    springs
}

fn face_places(step: &Coarsening, held: &Held<f64>) -> Result<Vec<FacePlace>, JobError> {
    let places = held.faces.iter().enumerate().map(|(face, Face { cell, nodes, .. })| {
        let (parent, place) = step.parent(*cell);
        FacePlace {
            parent,
            place,
            face,
            // The lists of fixed nodes are in ascending order.
            free: std::array::from_fn(|c| nodes.map(|node| held.fixed[c].binary_search(&node).is_err())),
        }
    });
    let mut places = try_collect(places)?;
    places.sort_unstable_by_key(|f| (f.parent, f.face));
    Ok(places)
}

const OUTSIDE: u32 = u32::MAX;

/// Sorts the fine cells by their place in the coarse cell and their fixed components, and computes the matrices of each
/// kind that occurs.
fn kinds(
    step: &Coarsening,
    weights: &[[[f64; 8]; 8]; 8],
    cell: &[Full; 8],
    fixed: &[Vec<u32>; 3],
    inside: &[f32],
) -> Result<(Vec<u32>, Vec<Shares>), JobError> {
    let (fine, coarse) = (&step.fine, &step.coarse);
    let mut held = try_vec(0u8, fine.len)?;
    for (c, fixed) in fixed.iter().enumerate() {
        for &node in fixed {
            held[node as usize] |= 1 << c;
        }
    }
    let mut kind = try_vec(OUTSIDE, fine.cell_count())?;
    let mut shares = vec![];
    let mut known = BTreeMap::new();
    for cell_k in 0..coarse.cells[2] {
        for cell_j in 0..coarse.cells[1] {
            for cell_i in 0..coarse.cells[0] {
                for (place, [i, j, k]) in step.cells_in([cell_i, cell_j, cell_k]) {
                    let row = stored_row(fine);
                    let first = (j + fine.cells[1] * k) * 8 * row + i;
                    if !inside.is_empty() && (0..8).all(|q| inside[first + q * row] == 0.0) {
                        continue;
                    }
                    let around = fine.around(j, k);
                    let mask = (0..8).fold(0u32, |mask, c| {
                        mask | u32::from(held[around[c >> 1] + i + (c & 1)]) << (3 * c)
                    });
                    kind[i + fine.cells[0] * (j + fine.cells[1] * k)] =
                        *known.entry((place, mask)).or_insert_with(|| {
                            let free = |row: usize| mask >> row & 1 == 0;
                            shares.push(std::array::from_fn(|q| {
                                let held: Full = std::array::from_fn(|r| {
                                    std::array::from_fn(|c| if free(r) && free(c) { cell[q][r][c] } else { 0.0 })
                                });
                                pack(&project(&weights[place], &held))
                            }));
                            shares.len() as u32 - 1
                        });
                }
            }
        }
    }
    Ok((kind, shares))
}

/// Weights of the corners at the Gauss points: `[corner][q]`.
const POINTS: [f32x8; 8] = {
    let mut points = [[0.0; 8]; 8];
    let mut at = 0;
    while at < 64 {
        let (corner, q) = (at / 8, at % 8);
        let mut weight = 1.0;
        let mut d = 0;
        while d < 3 {
            weight *= if corner >> d & 1 == q >> d & 1 { NEAR } else { FAR };
            d += 1;
        }
        points[corner][q] = weight as f32;
        at += 1;
    }
    let mut lanes = [f32x8::from_array([0.0; 8]); 8];
    let mut corner = 0;
    while corner < 8 {
        lanes[corner] = f32x8::from_array(points[corner]);
        corner += 1;
    }
    lanes
};

fn stiffness(layout: &Layout, density: &Density<f32>, void: f64, [i, j, k]: [usize; 3]) -> [f64; 8] {
    let row = stored_row(layout);
    let first = (j + layout.cells[1] * k) * 8 * row + i;
    if density.stored.is_empty() {
        let around = layout.around(j, k);
        let rho = (0..8).fold(f32x8::splat(0.0), |sum, c| {
            sum + f32x8::splat(density.nodal[around[c >> 1] + i + (c & 1)]) * POINTS[c]
        });
        let e = rho.positive().to_array().map(|rho| {
            let rho = f64::from(rho);
            void + (1.0 - void) * (rho * rho * rho)
        });
        if density.inside.is_empty() {
            e
        } else {
            std::array::from_fn(|q| e[q] * f64::from(density.inside[first + q * row]))
        }
    } else {
        std::array::from_fn(|q| f64::from(density.stored[first + q * row]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discretization::{Discretization, Grid};
    use crate::grid::Cubes;
    use crate::job::CancelWord;
    use crate::problem::{FaceSpring, Material, Parameters, Problem};

    fn noise(i: usize) -> f64 {
        (i * 7919 % 1009) as f64 / 1008.0
    }

    fn weights_at(u: [f64; 3]) -> [f64; 8] {
        std::array::from_fn(|c| {
            (0..3)
                .map(|d| if c >> d & 1 == 1 { u[d] } else { 1.0 - u[d] })
                .product()
        })
    }

    fn dot(a: &[f64; 8], b: [f64; 8]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    /// Springs at one point of every third cell, some corners of which are fixed. The finest operator, its diagonal
    /// blocks and the matrices of level 1 have to agree on them; an error in the last two only costs iterations.
    #[test]
    fn springs_over_faces_are_the_same_on_every_level() {
        const EPSILON: f64 = 1e-6;
        for cells in [[7, 5, 3], [6, 9, 1]] {
            let grid = Grid {
                cells,
                size: [0.5; 3],
                origin: [0.0; 3],
            };
            let nodes = grid.node_count();
            let (young, areas) = (70.0, 0.1);
            let springs = [f64::INFINITY, 3.0 * young, 0.2 * young];
            let at = |cell: usize| [1, 2, 3].map(|d| noise(3 * cell + d));
            let numbers: Vec<usize> = (0..grid.cell_count()).step_by(3).collect();
            let spring = |&cell: &usize| {
                let n = weights_at(at(cell));
                let mut entries = (0..8).flat_map(|i| (i..8).map(move |j| areas * n[i] * n[j]));
                FaceSpring {
                    cell,
                    shape: std::array::from_fn(|_| entries.next().unwrap()),
                    stiffness: springs,
                }
            };
            let material = Material { young, poisson: 0.3 };
            let problem = Problem {
                fixed: (0..3 * nodes).map(|i| i % 11 == 0).collect(),
                face_springs: numbers.iter().map(spring).collect(),
                ..Problem::new(material, grid.cell_count(), 0).unwrap()
            };
            let parameters = Parameters {
                volume_fraction: 0.5,
                penalty: 3.0,
                epsilon: EPSILON,
                filter_radius: 1.0,
                move_limit: 0.02,
                beta_interval: 50,
                beta_max: 128.0,
                max_iterations: 10,
                tolerance: 1e-5,
                max_compliance: None,
                max_displacement: None,
                max_stress: None,
                conservatism: None,
                bending_modes: false,
                solver_tolerance: None,
            };
            let mut on = Cubes::new(&grid, None, &problem, &parameters, &[[None; 3]]).unwrap();
            let (pool, cancel) = (Pool::new(), CancelWord::new());
            let cx = Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            };
            // The filter may leave values a little below 0, here around the first cell.
            let mut density: Vec<f64> = (0..nodes).map(|n| 0.05 + 0.9 * noise(n)).collect();
            let [nx, ny, _] = cells.map(|n| n + 1);
            for corner in 0..8 {
                density[(corner & 1) + nx * ((corner >> 1 & 1) + ny * (corner >> 2))] = -0.01;
            }
            on.set_density(&cx, &density).unwrap();
            on.update_grids(&cx).unwrap();

            // The springs in series with the layer for the density at their point
            for (face, &cell) in on.held.faces.iter().zip(&numbers) {
                let mean = dot(&weights_at(at(cell)), face.nodes.map(|n| on.density.nodal[n as usize]));
                let layer = (EPSILON + (1.0 - EPSILON) * mean.max(0.0).powi(3)) * 10.0;
                for (found, spring) in face.stiffness.into_iter().zip(springs) {
                    let exact = 1.0 / (1.0 / (spring * 0.5 / young) + 1.0 / layer);
                    assert!((found / exact - 1.0).abs() < 1e-12, "{cells:?} {cell}: {found} {exact}");
                }
            }

            // The blocks of the diagonal, column by column of the operator
            let layout = on.layout;
            for (_, node) in crate::grid::nodes(&layout) {
                let mut block = [[0.0; 3]; 3];
                for c in 0..3 {
                    if fixed_at(&on, c, node as u32) {
                        block[c][c] = 1.0;
                        continue;
                    }
                    let (mut u, mut f) = (field(0.0, layout.len).unwrap(), field(0.0, layout.len).unwrap());
                    u[c][node] = 1.0;
                    on.elasticity.apply(&pool, &layout, &on.density, &u, &mut f);
                    on.held.apply(&u, &mut f);
                    (0..3).for_each(|r| block[r][c] = f[r][node]);
                }
                let mut inverse = [[0.0; 3]; 3];
                for (entry, (r, c)) in BLOCK.into_iter().enumerate() {
                    let x = f64::from(on.multigrid.levels[0].inverse[entry * layout.len + node]);
                    (inverse[r][c], inverse[c][r]) = (x, x);
                }
                for (r, c) in (0..3).flat_map(|r| (0..3).map(move |c| (r, c))) {
                    let product: f64 = (0..3).map(|i| block[r][i] * inverse[i][c]).sum();
                    let wanted = f64::from(u8::from(r == c));
                    assert!((product - wanted).abs() < 1e-4, "{cells:?} {node}: {product}");
                }
            }

            // The energy of the springs in a motion of a cell of level 1
            let step = on.multigrid.steps[0];
            let coarse = step.coarse.cells;
            let motion: [[f64; 8]; 3] = std::array::from_fn(|c| std::array::from_fn(|i| noise(8 * c + i + 1)));
            let energy = |on: &Cubes, cell: [usize; 3]| -> f64 {
                let k = on.multigrid.first_matrix(&on.density32, cell);
                let value = |i: usize| motion[i % 3][i / 3];
                (0..24)
                    .map(|i| (0..24).map(|j| value(i) * k[i][j] * value(j)).sum::<f64>())
                    .sum()
            };
            let cells_of_level: Vec<[usize; 3]> = (0..coarse.iter().product())
                .map(|n| [n % coarse[0], n / coarse[0] % coarse[1], n / coarse[0] / coarse[1]])
                .collect();
            let with: Vec<f64> = cells_of_level.iter().map(|cell| energy(&on, *cell)).collect();
            on.multigrid.supports.faces.clear();
            for (cell, with) in cells_of_level.into_iter().zip(with) {
                let mut exact = 0.0;
                for (face, &number) in on.held.faces.iter().zip(&numbers) {
                    let size = [0, 1, 2].map(|d| if step.halved[d] { 2 } else { 1 });
                    if (0..3).any(|d| face.cell[d] / size[d] != cell[d]) {
                        continue;
                    }
                    for (c, motion) in motion.iter().enumerate() {
                        let corners = std::array::from_fn(|i| {
                            let place = |d: usize| (face.cell[d] % size[d] + (i >> d & 1)) as f64 / size[d] as f64;
                            let free = !fixed_at(&on, c, face.nodes[i]);
                            if free {
                                dot(motion, weights_at([0, 1, 2].map(place)))
                            } else {
                                0.0
                            }
                        });
                        let there = dot(&weights_at(at(number)), corners);
                        exact += face.stiffness[c] * areas / 0.25 * there * there;
                    }
                }
                let found = with - energy(&on, cell);
                assert!(
                    (found - exact).abs() < 1e-5 * with,
                    "{cells:?} {cell:?}: {found} {exact}"
                );
            }
        }
    }

    /// A motion of one level has the same energy as what it becomes on the next finer one, also beside a part and at supports.
    #[test]
    fn every_level_has_the_energy_of_the_one_below() {
        let grid = Grid {
            cells: [23, 18, 14],
            size: [0.5; 3],
            origin: [0.0; 3],
        };
        let nodes = grid.node_count();
        let place = |cell: usize| [cell % 23, cell / 23 % 18, cell / 23 / 18];
        // An angle, whose hollow is filled with cells outside of it
        let inside: Vec<[f32; 8]> = (0..grid.cell_count())
            .map(|cell| {
                [if place(cell)[0] < 7 || place(cell)[1] < 5 {
                    1.0
                } else {
                    0.0
                }; 8]
            })
            .collect();
        let material = Material {
            young: 70.0,
            poisson: 0.3,
        };
        let problem = Problem {
            fixed: (0..3 * nodes).map(|i| i % 11 == 0).collect(),
            ..Problem::new(material, grid.cell_count(), 0).unwrap()
        };
        let parameters = Parameters {
            volume_fraction: 0.5,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: 1.0,
            move_limit: 0.02,
            beta_interval: 50,
            beta_max: 128.0,
            max_iterations: 10,
            tolerance: 1e-5,
            max_compliance: None,
            max_displacement: None,
            max_stress: None,
            conservatism: None,
            bending_modes: false,
            solver_tolerance: None,
        };
        let mut on = Cubes::new(&grid, Some(&inside), &problem, &parameters, &[[None; 3]]).unwrap();
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let density: Vec<f64> = (0..nodes).map(noise).collect();
        on.set_density(&cx, &density).unwrap();
        on.update_grids(&cx).unwrap();
        let Multigrid {
            material,
            levels,
            steps,
            supports,
            ..
        } = &on.multigrid;
        assert_eq!(levels.len(), 3);
        let finest = Finest {
            material,
            density: &on.density32,
            held: &supports.held,
        };
        let energy = |level: &Level, x: &Field<f32>| {
            let mut forces = field(0.0, level.layout.len).unwrap();
            level.apply(&pool, &finest, x, &mut forces);
            let [energy] = products(&pool, x, [&forces]);
            energy
        };
        for (step, pair) in steps.iter().zip(levels.windows(2)) {
            let motion = probe(&pair[1].layout).unwrap();
            let mut same = field(0.0, pair[0].layout.len).unwrap();
            step.prolong(&pool, slices(&motion), slices_mut(&mut same));
            if matches!(pair[0].matrix, Matrix::None) {
                supports.held.clear(&mut same);
            }
            let (coarse, fine) = (energy(&pair[1], &motion), energy(&pair[0], &same));
            assert!((coarse / fine - 1.0).abs() < 1e-5, "{coarse} {fine}");
        }
    }

    fn fixed_at(on: &Cubes, component: usize, node: u32) -> bool {
        on.held.fixed[component].contains(&node)
    }
}
