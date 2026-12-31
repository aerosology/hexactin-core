//! K(ρ) u on equal box cells without a stored matrix: trilinear displacements, 2×2×2 Gauss points, and at each of them
//! the stiffness ε + (1 - ε) ρᵖ with ρ interpolated from the nodes, as in FEniTop.
//!
//! Everything here has no unit: Young's modulus and the longest edge of a cell are 1. K is that times E and the edge.
//!
//! Gauss point `q` lies near corner `q` of the cell. A derivative along an axis is constant on that axis, so each of
//! the nine derivatives has four values, numbered by the other two axes.

use super::layout::{Field, Lanes, Layout};
use crate::discretization::range_of;
use crate::job::{JobError, try_vec};
use crate::math;
use crate::pool::{Parts, Pool};
use crate::stress::square_of;
use crate::vector::{change, slices_mut};
use std::simd::{Select, cmp::SimdPartialOrd, f64x4};
use std::sync::Arc;

/// Weights of the near and the far corner at a Gauss point.
pub const NEAR: f64 = (1.0 + GAUSS) / 2.0;
pub const FAR: f64 = (1.0 - GAUSS) / 2.0;
const GAUSS: f64 = 0.577_350_269_189_625_8;

/// The entries of a symmetric 3×3 block: xx, xy, xz, yy, yz, zz.
pub const BLOCK: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Lamé's constants for E = 1, times the volume of a Gauss point.
fn lame(size: [f64; 3], poisson: f64) -> (f64, f64) {
    let volume = size[0] * size[1] * size[2] / 8.0;
    (
        volume * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
        volume / (2.0 * (1.0 + poisson)),
    )
}

/// Of the shape function of each corner along x, y and z, at the Gauss point `q`.
pub fn slopes(size: [f64; 3], q: usize) -> [[f64; 3]; 8] {
    std::array::from_fn(|corner| {
        std::array::from_fn(|axis| {
            (0..3)
                .map(|d| match (d == axis, corner >> d & 1, q >> d & 1) {
                    (true, 0, _) => -1.0 / size[d],
                    (true, ..) => 1.0 / size[d],
                    (false, a, b) if a == b => NEAR,
                    _ => FAR,
                })
                .product()
        })
    })
}

/// The share of each Gauss point in the matrix of a cell, for stiffness 1. Three rows per corner.
pub fn cell_matrices(size: [f64; 3], poisson: f64) -> [[[f64; 24]; 24]; 8] {
    let (lambda, mu) = lame(size, poisson);
    std::array::from_fn(|q| {
        let gradient = slopes(size, q);
        std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                let ((a, r), (b, c)) = ((gradient[row / 3], row % 3), (gradient[column / 3], column % 3));
                let shear: f64 = if r == c { (0..3).map(|d| a[d] * b[d]).sum() } else { 0.0 };
                lambda * a[r] * b[c] + mu * (a[c] * b[r] + shear)
            })
        })
    })
}

#[derive(Default)]
pub struct Density<T> {
    pub nodal: Vec<T>,
    /// Stiffness at the Gauss points for exponents other than 3, which take too long to compute in every product. For
    /// each row of cells eight rows, one per Gauss point.
    pub stored: Vec<T>,
    /// The shares of the eighths of each cell in the part, in the order of `stored`; empty for a full box. They weigh
    /// the stiffness, also the stored one.
    pub inside: Arc<Vec<f32>>,
}

impl<T> Density<T> {
    /// For the cells from `i` on; `None` for a full box.
    #[inline(always)]
    fn shares<L: Lanes>(&self, layout: &Layout, j: usize, k: usize, i: usize) -> Option<[L; 8]> {
        if self.inside.is_empty() {
            return None;
        }
        let row = stored_row(layout);
        let first = (j + layout.cells[1] * k) * 8 * row + i;
        Some(std::array::from_fn(|q| L::load_single(&self.inside[first + q * row..])))
    }

    /// Whether none of the `L::N` cells from `i` on lies in the part. They add nothing to any sum.
    #[inline(always)]
    fn is_empty<L: Lanes>(&self, layout: &Layout, j: usize, k: usize, i: usize) -> bool {
        self.shares::<L>(layout, j, k, i)
            .is_some_and(|s| (s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7]).total() == 0.0)
    }
}

/// This part of the share of a cell is spread evenly over its eighths, so that the outer nodes of a cell with a single
/// full eighth cannot move without strain. The volume of the cell and its answer to a constant strain stay.
const SPREAD: f32 = 0.01;
/// Least share of the stiffness of a cell: times ε, its inverse has to fit into single precision.
const SMALLEST: f32 = 1e-12;

pub fn arrange(layout: &Layout, inside: &[[f32; 8]]) -> Result<Vec<f32>, JobError> {
    let (nx, row) = (layout.cells[0], stored_row(layout));
    let mut to = try_vec(0.0, 8 * row * layout.cells[1] * layout.cells[2])?;
    for (to, cells) in to.chunks_exact_mut(8 * row).zip(inside.chunks_exact(nx)) {
        for (i, shares) in cells.iter().enumerate().filter(|(_, s)| **s != [0.0; 8]) {
            let mean = shares.iter().sum::<f32>() / 8.0;
            let mean = if mean > SMALLEST { mean } else { SMALLEST };
            for (q, share) in shares.iter().enumerate() {
                to[q * row + i] = share + SPREAD * (mean - share);
            }
        }
    }
    Ok(to)
}

/// Between two rows of cells in [`Density::stored`] and in the weights of the filter.
pub fn stored_row(layout: &Layout) -> usize {
    layout.cells[0].next_multiple_of(8)
}

#[derive(Clone, Copy)]
pub struct Elasticity<L> {
    near: L,
    far: L,
    slope: [L; 3],
    lambda: L,
    mu: L,
    /// ε and 1 - ε
    void: L,
    solid: L,
}

/// Applies [`NEAR`] and [`FAR`] along both axes of four values; it is its own transpose.
#[inline(always)]
fn face<L: Lanes>(near: L, far: L, x: [L; 4]) -> [L; 4] {
    let y = [
        near * x[0] + far * x[1],
        far * x[0] + near * x[1],
        near * x[2] + far * x[3],
        far * x[2] + near * x[3],
    ];
    [
        near * y[0] + far * y[2],
        near * y[1] + far * y[3],
        far * y[0] + near * y[2],
        far * y[1] + near * y[3],
    ]
}

impl<L: Lanes> Elasticity<L> {
    pub fn new(size: [f64; 3], poisson: f64, epsilon: f64) -> Self {
        let (lambda, mu) = lame(size, poisson);
        Self {
            near: L::splat(NEAR),
            far: L::splat(FAR),
            slope: size.map(|h| L::splat(1.0 / h)),
            lambda: L::splat(lambda),
            mu: L::splat(mu),
            void: L::splat(epsilon),
            solid: L::splat(1.0 - epsilon),
        }
    }

    /// From the corners to the Gauss points, or the transpose: both are the same.
    #[inline(always)]
    fn interpolate(&self, x: [L; 8]) -> [L; 8] {
        let (near, far) = (self.near, self.far);
        let low = face(near, far, [x[0], x[1], x[2], x[3]]);
        let high = face(near, far, [x[4], x[5], x[6], x[7]]);
        std::array::from_fn(|q| {
            if q < 4 {
                near * low[q] + far * high[q]
            } else {
                far * low[q - 4] + near * high[q - 4]
            }
        })
    }

    /// At the Gauss points of the cells from `i` on; 0 behind the end of the row.
    #[inline(always)]
    pub fn stiffness(&self, layout: &Layout, density: &Density<L::Real>, j: usize, k: usize, i: usize) -> [L; 8] {
        let nx = layout.cells[0];
        assert!(density.nodal.len() == layout.len && i < nx && i.is_multiple_of(L::N));
        if density.stored.is_empty() {
            // SAFETY: the length and the place are checked above.
            let rho = unsafe { layout.corners(density.nodal.as_ptr(), &layout.around(j, k), i) };
            let e = self.interpolate(rho).map(|rho| {
                let rho = rho.positive();
                self.void + self.solid * (rho * rho * rho)
            });
            let e = match density.shares::<L>(layout, j, k, i) {
                Some(shares) => std::array::from_fn(|q| e[q] * shares[q]),
                None => e,
            };
            if nx - i < L::N {
                e.map(|e| e * L::first(nx - i))
            } else {
                e
            }
        } else {
            let row = stored_row(layout);
            let first = (j + layout.cells[1] * k) * 8 * row + i;
            std::array::from_fn(|q| L::load(&density.stored[first + q * row..]))
        }
    }

    #[inline(always)]
    fn gradient(&self, u: [L; 8]) -> [[L; 4]; 3] {
        let along = |axis: usize, from: [usize; 4]| {
            face(
                self.near,
                self.far,
                from.map(|c| (u[c + (1 << axis)] - u[c]) * self.slope[axis]),
            )
        };
        [along(0, [0, 2, 4, 6]), along(1, [0, 1, 4, 5]), along(2, [0, 1, 2, 3])]
    }

    /// The transpose of [`Elasticity::gradient`], for one component.
    #[inline(always)]
    fn spread(&self, s: [[L; 4]; 3]) -> [L; 8] {
        let [x, y, z]: [[L; 4]; 3] =
            std::array::from_fn(|axis| face(self.near, self.far, s[axis]).map(|s| s * self.slope[axis]));
        [
            -x[0] - y[0] - z[0],
            x[0] - y[1] - z[1],
            y[0] - x[1] - z[2],
            x[1] + y[1] - z[3],
            z[0] - x[2] - y[2],
            x[2] - y[3] + z[1],
            y[2] - x[3] + z[2],
            x[3] + y[3] + z[3],
        ]
    }

    /// f = K u, as if no component were fixed.
    pub fn apply(
        &self,
        pool: &Pool,
        layout: &Layout,
        density: &Density<L::Real>,
        u: &Field<L::Real>,
        f: &mut Field<L::Real>,
    ) {
        assert!(u.iter().chain(&*f).all(|values| values.len() == layout.len));
        change(pool, slices_mut(f), |_, f| f.map(|f| f.fill(L::Real::default())));
        let f = slices_mut(f).map(Parts::new);
        layout.cell_rows(pool, 30, &|j, k| {
            let around = layout.around(j, k);
            for i in (0..layout.cells[0]).step_by(L::N) {
                if density.is_empty::<L>(layout, j, k, i) {
                    continue;
                }
                let e = self.stiffness(layout, density, j, k, i);
                // SAFETY: the lengths are checked above, and `i` lies in the row.
                let u = u.each_ref().map(|u| unsafe { layout.corners(u.as_ptr(), &around, i) });
                let d = u.map(|u| self.gradient(u));
                let zero = L::splat(0.0);
                // s[c][axis]: stress on that axis, summed over the Gauss points that share the derivative
                let mut s = [[[zero; 4]; 3]; 3];
                for (q, e) in e.into_iter().enumerate() {
                    let (a, b, c) = (q & 1, q >> 1 & 1, q >> 2);
                    let (yz, xz, xy) = (b + 2 * c, a + 2 * c, a + 2 * b);
                    let (xx, yy, zz) = (d[0][0][yz], d[1][1][xz], d[2][2][xy]);
                    let (lambda, mu) = (e * self.lambda, e * self.mu);
                    let pressure = lambda * (xx + yy + zz);
                    let twice = mu + mu;
                    s[0][0][yz] += pressure + twice * xx;
                    s[1][1][xz] += pressure + twice * yy;
                    s[2][2][xy] += pressure + twice * zz;
                    let shear = mu * (d[0][1][xz] + d[1][0][yz]);
                    s[0][1][xz] += shear;
                    s[1][0][yz] += shear;
                    let shear = mu * (d[0][2][xy] + d[2][0][yz]);
                    s[0][2][xy] += shear;
                    s[2][0][yz] += shear;
                    let shear = mu * (d[1][2][xy] + d[2][1][xz]);
                    s[1][2][xy] += shear;
                    s[2][1][xz] += shear;
                }
                for (f, s) in f.iter().zip(s) {
                    // SAFETY: as above, and `cell_rows` gives the four rows to nobody else at the same time.
                    unsafe { layout.add_to_corners(self.spread(s), f.as_ptr(), &around, i) };
                }
            }
        });
    }
}

/// Those of the cells from `i` on, 0 behind the end of the row
fn lane_of(weights: &[f64], layout: &Layout, j: usize, k: usize, i: usize) -> f64x4 {
    let [nx, ny, _] = layout.cells;
    let row = &weights[nx * (j + ny * k)..][..nx];
    f64x4::from_array(std::array::from_fn(|lane| row.get(i + lane).copied().unwrap_or(0.0)))
}

/// 1 where at least half of the eighth of a cell around the Gauss point `q` lies in the part, otherwise 0: the strain of
/// a cell reaches beyond the part, where it says nothing about the stress.
#[inline(always)]
fn filled(shares: &Option<[f64x4; 8]>, q: usize) -> f64x4 {
    let (none, one) = (f64x4::splat(0.0), f64x4::splat(1.0));
    shares.map_or(one, |shares| shares[q].simd_ge(f64x4::splat(0.5)).select(one, none))
}

/// The square of the von Mises stress at the Gauss point `q` for a shear modulus of 1, and its derivatives with respect to
/// those of each component along each axis, `d` as from [`Elasticity::gradient`].
#[inline(always)]
fn stress_square(d: &[[[f64x4; 4]; 3]; 3], q: usize) -> (f64x4, [[f64x4; 3]; 3]) {
    let (a, b, c) = (q & 1, q >> 1 & 1, q >> 2);
    let places = [b + 2 * c, a + 2 * c, a + 2 * b];
    square_of(std::array::from_fn(|component| {
        std::array::from_fn(|axis| d[component][axis][places[axis]])
    }))
}

impl Elasticity<f64x4> {
    pub fn with_void(self, epsilon: f64) -> Self {
        let (void, solid) = (f64x4::splat(epsilon), f64x4::splat(1.0 - epsilon));
        Self { void, solid, ..self }
    }

    /// Fills in [`Density::stored`]. `stiffness` takes the density at a Gauss point and how much it varies across the
    /// cell.
    pub fn store_stiffness(
        &self,
        pool: &Pool,
        layout: &Layout,
        density: &mut Density<f64>,
        stiffness: &(impl Fn(f64, f64) -> f64 + Sync),
    ) {
        let row = stored_row(layout);
        let Density { nodal, stored, inside } = density;
        assert_eq!(nodal.len(), layout.len);
        let stored = Parts::new(stored);
        pool.run(layout.cells[1] * layout.cells[2], 2, &|w| {
            // SAFETY: every item has its own rows.
            let to = unsafe { stored.part(w * 8 * row, 8 * row) };
            let around = layout.around(w % layout.cells[1], w / layout.cells[1]);
            for i in (0..layout.cells[0]).step_by(4) {
                let mask = f64x4::first(layout.cells[0] - i);
                // SAFETY: the length is checked above, and `i` lies in the row.
                let rho: [f64x4; 8] = unsafe { layout.corners(nodal.as_ptr(), &around, i) };
                let corners = rho.map(|rho| rho.to_array());
                let ranges: [f64; 4] = std::array::from_fn(|lane| range_of(corners.iter().map(|rho| rho[lane])));
                for (q, rho) in self.interpolate(rho).into_iter().enumerate() {
                    let rho = rho.positive().to_array();
                    let mut e =
                        f64x4::from_array(std::array::from_fn(|lane| stiffness(rho[lane], ranges[lane]))) * mask;
                    if !inside.is_empty() {
                        e *= f64x4::load_single(&inside[(w * 8 + q) * row + i..]);
                    }
                    e.copy_to_slice(&mut to[q * row + i..]);
                }
            }
        });
    }

    /// For a design with nodal densities ρ: the largest value of ρ σ² at the Gauss points of the cells that `count`, with
    /// the von Mises stress σ of solid material under the strain of `u` for a shear modulus of 1.
    pub fn largest_stress(
        &self,
        pool: &Pool,
        layout: &Layout,
        density: &Density<f64>,
        weights: &[f64],
        u: &Field<f64>,
    ) -> f64 {
        let [nx, ny, nz] = layout.cells;
        assert!(weights.len() == nx * ny * nz && density.nodal.len() == layout.len);
        assert!(u.iter().all(|values| values.len() == layout.len));
        let mut rows = vec![0.0; ny * nz];
        let largest_of = Parts::new(&mut rows);
        layout.cell_rows(pool, 60, &|j, k| {
            let around = layout.around(j, k);
            let mut most = f64x4::splat(0.0);
            for i in (0..nx).step_by(4) {
                let own = lane_of(weights, layout, j, k, i);
                if density.is_empty::<f64x4>(layout, j, k, i) {
                    continue;
                }
                // SAFETY: the lengths are checked above, and `i` lies in the row.
                let d = u
                    .each_ref()
                    .map(|u| self.gradient(unsafe { layout.corners(u.as_ptr(), &around, i) }));
                // SAFETY: as above.
                let rho = self.interpolate(unsafe { layout.corners(density.nodal.as_ptr(), &around, i) });
                let shares = density.shares::<f64x4>(layout, j, k, i);
                for (q, rho) in rho.into_iter().enumerate() {
                    let (square, _) = stress_square(&d, q);
                    let relaxed = own * filled(&shares, q) * rho.positive() * square;
                    most = relaxed.simd_gt(most).select(relaxed, most);
                }
            }
            let most = most.to_array().into_iter().fold(0.0, |a, b| if b > a { b } else { a });
            // SAFETY: every row of cells has its own value.
            unsafe { largest_of.part(j + ny * k, 1)[0] = most };
        });
        rows.into_iter().fold(0.0, |a, b| if b > a { b } else { a })
    }

    /// Returns ∫ t⁶ dV for t = ρ σ² / `largest` as in [`Elasticity::largest_stress`], over the cells that count, in cubed
    /// longest edges, and adds its derivatives with respect to `u` and to the nodal densities.
    #[allow(clippy::too_many_arguments)]
    pub fn stress_mean(
        &self,
        pool: &Pool,
        layout: &Layout,
        density: &Density<f64>,
        weights: &[f64],
        largest: f64,
        u: &Field<f64>,
        by_u: &mut Field<f64>,
        by_density: &mut [f64],
    ) -> f64 {
        let [nx, ny, nz] = layout.cells;
        assert!(weights.len() == nx * ny * nz && density.nodal.len() == layout.len && by_density.len() == layout.len);
        assert!(u.iter().chain(&*by_u).all(|values| values.len() == layout.len));
        let [a, b, c] = self.slope.map(|s| s.to_array()[0]);
        let volume = f64x4::splat(1.0 / (8.0 * a * b * c));
        let by = f64x4::splat(1.0 / largest);
        let mut sums = vec![0.0; ny * nz];
        let (sums_of, by_density) = (Parts::new(&mut sums), Parts::new(by_density));
        let by_u = slices_mut(by_u).map(Parts::new);
        layout.cell_rows(pool, 90, &|j, k| {
            let around = layout.around(j, k);
            let mut sum = f64x4::splat(0.0);
            for i in (0..nx).step_by(4) {
                let own = lane_of(weights, layout, j, k, i) * by;
                let volume = f64x4::first(nx - i) * volume;
                if density.is_empty::<f64x4>(layout, j, k, i) {
                    continue;
                }
                // SAFETY: the lengths are checked above, and `i` lies in the row.
                let d = u
                    .each_ref()
                    .map(|u| self.gradient(unsafe { layout.corners(u.as_ptr(), &around, i) }));
                // SAFETY: as above.
                let rho = self.interpolate(unsafe { layout.corners(density.nodal.as_ptr(), &around, i) });
                let shares = density.shares::<f64x4>(layout, j, k, i);
                let zero = f64x4::splat(0.0);
                let mut s = [[[zero; 4]; 3]; 3];
                let at_points: [f64x4; 8] = std::array::from_fn(|q| {
                    let rho = rho[q].positive();
                    let weight = shares.map_or(volume, |shares| volume * shares[q]);
                    let (square, slopes) = stress_square(&d, q);
                    let own = own * filled(&shares, q);
                    let square = square * own;
                    let t = rho * square;
                    let power = t * t * (t * t) * t * weight;
                    sum += power * t;
                    let factor = f64x4::splat(6.0) * power;
                    let places = [
                        (q >> 1 & 1) + 2 * (q >> 2),
                        (q & 1) + 2 * (q >> 2),
                        (q & 1) + 2 * (q >> 1 & 1),
                    ];
                    for (s, slopes) in s.iter_mut().zip(slopes) {
                        for ((s, slope), place) in s.iter_mut().zip(slopes).zip(places) {
                            s[place] += factor * rho * own * slope;
                        }
                    }
                    factor * square
                });
                for (f, s) in by_u.iter().zip(s) {
                    // SAFETY: as above, and `cell_rows` gives the four rows to nobody else at the same time.
                    unsafe { layout.add_to_corners(self.spread(s), f.as_ptr(), &around, i) };
                }
                // SAFETY: as before.
                unsafe { layout.add_to_corners(self.interpolate(at_points), by_density.as_ptr(), &around, i) };
            }
            // SAFETY: every row of cells has its own sum.
            unsafe { sums_of.part(j + ny * k, 1)[0] = sum.total() };
        });
        sums.iter().sum()
    }

    /// Returns uᵀ K v and adds `weight` times its derivative with respect to the nodal densities to `derivative`.
    /// Without `v` it takes `u` twice.
    #[allow(clippy::too_many_arguments)]
    pub fn energy(
        &self,
        pool: &Pool,
        layout: &Layout,
        density: &Density<f64>,
        penalty: f64,
        weight: f64,
        u: &Field<f64>,
        v: Option<&Field<f64>>,
        derivative: &mut [f64],
    ) -> f64 {
        let [nx, ny, nz] = layout.cells;
        assert!(
            u.iter()
                .chain(v.into_iter().flatten())
                .all(|values| values.len() == layout.len)
        );
        assert!(density.nodal.len() == layout.len && derivative.len() == layout.len);
        let mut sums = vec![0.0; ny * nz];
        let (sums_of, derivative) = (Parts::new(&mut sums), Parts::new(derivative));
        layout.cell_rows(pool, 60, &|j, k| {
            let around = layout.around(j, k);
            let of = |u: &Field<f64>, i: usize| -> [[[f64x4; 4]; 3]; 3] {
                // SAFETY: the lengths are checked above, and `i` lies in the row.
                std::array::from_fn(|c| self.gradient(unsafe { layout.corners(u[c].as_ptr(), &around, i) }))
            };
            let mut sum = f64x4::splat(0.0);
            for i in (0..nx).step_by(4) {
                if density.is_empty::<f64x4>(layout, j, k, i) {
                    continue;
                }
                let e = self.stiffness(layout, density, j, k, i);
                let mask = f64x4::first(nx - i);
                let u = of(u, i);
                let v = v.map_or(u, |v| of(v, i));
                // SAFETY: as above.
                let rho = unsafe { layout.corners(density.nodal.as_ptr(), &around, i) };
                let slope = self.interpolate(rho).map(|rho| {
                    let rho = rho.positive();
                    let power = if penalty == 3.0 {
                        rho * rho
                    } else {
                        f64x4::from_array(rho.to_array().map(|rho| math::pow(rho, penalty - 1.0)))
                    };
                    f64x4::splat(weight * penalty) * self.solid * power
                });
                let slope = match density.shares::<f64x4>(layout, j, k, i) {
                    Some(shares) => std::array::from_fn(|q| slope[q] * shares[q]),
                    None => slope,
                };
                let at_points: [f64x4; 8] = std::array::from_fn(|q| {
                    let (a, b, c) = (q & 1, q >> 1 & 1, q >> 2);
                    let (yz, xz, xy) = (b + 2 * c, a + 2 * c, a + 2 * b);
                    let strain = |d: &[[[f64x4; 4]; 3]; 3]| {
                        let normal = [d[0][0][yz], d[1][1][xz], d[2][2][xy]];
                        let shear = [
                            d[0][1][xz] + d[1][0][yz],
                            d[0][2][xy] + d[2][0][yz],
                            d[1][2][xy] + d[2][1][xz],
                        ];
                        (normal, shear)
                    };
                    let ((n, s), (m, t)) = (strain(&u), strain(&v));
                    let normal = n[0] * m[0] + n[1] * m[1] + n[2] * m[2];
                    let shear = s[0] * t[0] + s[1] * t[1] + s[2] * t[2];
                    let energy =
                        self.lambda * (n[0] + n[1] + n[2]) * (m[0] + m[1] + m[2]) + self.mu * (normal + normal + shear);
                    sum += energy * e[q];
                    energy * slope[q] * mask
                });
                // SAFETY: as above, and `cell_rows` gives the four rows to nobody else at the same time.
                unsafe { layout.add_to_corners(self.interpolate(at_points), derivative.as_ptr(), &around, i) };
            }
            // SAFETY: every row of cells has its own sum.
            unsafe { sums_of.part(j + ny * k, 1)[0] = sum.total() };
        });
        sums.iter().sum()
    }
}
