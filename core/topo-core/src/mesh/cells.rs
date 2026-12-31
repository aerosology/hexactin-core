//! The four kinds of cells: linear shape functions, quadrature, and the integrals of one cell.
//!
//! | Kind | Points | Exact for |
//! |---|---|---|
//! | tetrahedron | 4, as FEniTop takes them | degree 2 |
//! | hexahedron | 2×2×2 Gauss, as FEniTop takes them | degree 3 in each direction |
//! | prism | 6 in the triangle × 2 along the axis | degree 4 in the triangle, 3 along the axis |
//! | pyramid | 2×2×2 Gauss-Jacobi, drawn together to the apex | degree 3 |
//!
//! So prisms and pyramids integrate the stiffness ρ³ of a linear density at a constant strain exactly.

use crate::discretization::{range_of, share_above, stiffness_above};
use crate::math::pow;
use crate::stress::square_of;

/// On the reference cell, with `N` nodes and `Q` quadrature points.
pub struct Shape<const N: usize, const Q: usize> {
    /// By node and point.
    values: [[f64; Q]; N],
    /// By node, axis and point.
    slopes: [[[f64; Q]; 3]; N],
    weights: [f64; Q],
}

pub struct Shapes {
    pub tetrahedron: Shape<4, 4>,
    pub pyramid: Shape<5, 8>,
    pub prism: Shape<6, 12>,
    pub hexahedron: Shape<8, 8>,
}

/// Evaluates `$run` with the shape of a cell kind, compiled once for each.
macro_rules! by_kind {
    ($shapes:expr, $kind:expr, |$shape:ident| $run:expr) => {
        match $kind {
            $crate::discretization::CellKind::Tetrahedron => {
                let $shape = &$shapes.tetrahedron;
                $run
            }
            $crate::discretization::CellKind::Pyramid => {
                let $shape = &$shapes.pyramid;
                $run
            }
            $crate::discretization::CellKind::Prism => {
                let $shape = &$shapes.prism;
                $run
            }
            $crate::discretization::CellKind::Hexahedron => {
                let $shape = &$shapes.hexahedron;
                $run
            }
        }
    };
}
pub(super) use by_kind;

/// The Gauss points on [0, 1]; each has the weight ½.
fn gauss(i: usize) -> f64 {
    let half = 0.5 / 3f64.sqrt();
    if i == 0 { 0.5 - half } else { 0.5 + half }
}

const SQUARE: [[bool; 2]; 4] = [[false, false], [true, false], [true, true], [false, true]];

/// The bilinear function of a corner of the unit square: value and both derivatives.
fn bilinear(corner: usize, [u, v]: [f64; 2]) -> (f64, [f64; 2]) {
    let along = |x: f64, far: bool| if far { (x, 1.0) } else { (1.0 - x, -1.0) };
    let ((a, da), (b, db)) = (along(u, SQUARE[corner][0]), along(v, SQUARE[corner][1]));
    (a * b, [da * b, a * db])
}

impl Shapes {
    pub fn new() -> Self {
        let tetrahedron = Shape::new(
            |q| {
                let (near, far) = (0.585_410_196_624_968_5, 0.138_196_601_125_010_5);
                let at = |corner| if q == corner { near } else { far };
                ([at(1), at(2), at(3)], 1.0 / 24.0)
            },
            |a, x| {
                if a == 0 {
                    (1.0 - x[0] - x[1] - x[2], [-1.0; 3])
                } else {
                    let mut slope = [0.0; 3];
                    slope[a - 1] = 1.0;
                    (x[a - 1], slope)
                }
            },
        );
        let pyramid = Shape::new(
            |q| {
                // Gauss points for the weight t², t the distance from the apex: the zeros of t² - 4/3 t + 2/5.
                let root = (2f64 / 45.0).sqrt();
                let (t, other) = if q < 4 {
                    (2.0 / 3.0 + root, 2.0 / 3.0 - root)
                } else {
                    (2.0 / 3.0 - root, 2.0 / 3.0 + root)
                };
                let weight = (0.25 - other / 3.0) / (t - other);
                ([gauss(q & 1) * t, gauss(q >> 1 & 1) * t, 1.0 - t], weight / 4.0)
            },
            |a, [x, y, z]| {
                if a == 4 {
                    return (z, [0.0, 0.0, 1.0]);
                }
                let t = 1.0 - z;
                let (u, v) = (x / t, y / t);
                let (value, [du, dv]) = bilinear(a, [u, v]);
                (value * t, [du, dv, u * du + v * dv - value])
            },
        );
        let prism = Shape::new(
            |q| {
                // Six points of degree 4 on the triangle (Dunavant 1985): two orbits of three.
                let (at, weight) = if q % 6 < 3 {
                    (0.445_948_490_915_964_9, 0.223_381_589_678_011_47)
                } else {
                    (0.091_576_213_509_770_74, 0.109_951_743_655_321_87)
                };
                let far = 1.0 - 2.0 * at;
                let [r, s] = [[at, at], [far, at], [at, far]][q % 3];
                ([r, s, gauss(q / 6)], weight / 4.0)
            },
            |a, [r, s, z]| {
                let (flat, [dr, ds]) = [(1.0 - r - s, [-1.0, -1.0]), (r, [1.0, 0.0]), (s, [0.0, 1.0])][a % 3];
                let (height, dz) = if a < 3 { (1.0 - z, -1.0) } else { (z, 1.0) };
                (flat * height, [dr * height, ds * height, flat * dz])
            },
        );
        let hexahedron = Shape::new(
            |q| ([gauss(q & 1), gauss(q >> 1 & 1), gauss(q >> 2)], 0.125),
            |a, [x, y, z]| {
                let (flat, [dx, dy]) = bilinear(a % 4, [x, y]);
                let (height, dz) = if a < 4 { (1.0 - z, -1.0) } else { (z, 1.0) };
                (flat * height, [dx * height, dy * height, flat * dz])
            },
        );
        Self {
            tetrahedron,
            pyramid,
            prism,
            hexahedron,
        }
    }
}

/// Derivatives of the shape functions along x, y and z, by node, axis and point, and the volume each point stands for.
type Geometry<const N: usize, const Q: usize> = ([[[f64; Q]; 3]; N], [f64; Q]);

/// Material and density. Young's modulus is 1.
pub struct Stiffness {
    pub lambda: f64,
    pub mu: f64,
    /// ε
    pub void: f64,
    pub penalty: f64,
    /// Solid where the density exceeds this, void elsewhere.
    pub solid_above: Option<f64>,
    /// Hexahedra get [`Bending`].
    pub bending_modes: bool,
}

/// Displacements that a hexahedron has beside those of its nodes: 1 - ξ² along each axis ξ of the reference cell (-1 to 1),
/// with an amplitude for x, y and z. Without them it answers bending with shear and is far too stiff, the more the
/// longer it is. Taylor's form (1976) with the axes of the middle of the cell, so that a constant strain needs no mode.
/// Neighbors do not share them, so each cell finds its amplitudes from its nodes.
struct Bending<const N: usize, const Q: usize> {
    /// Derivatives of the modes along x, y and z, by mode, axis and point.
    slopes: [[[f64; Q]; 3]; 3],
    /// Stiffness between modes and nodes, by mode and its component, node, component.
    with_nodes: [[[f64; 3]; N]; 9],
    /// The amplitudes a unit displacement of a node causes, with the opposite sign.
    amplitudes: [[[f64; 3]; N]; 9],
}

impl<const N: usize, const Q: usize> Bending<N, Q> {
    /// What the modes take off the stiffness between two nodes, by component of `b` and `a`.
    #[inline(always)]
    fn relief(&self, a: usize, b: usize) -> [[f64; 3]; 3] {
        let mut relief = [[0.0; 3]; 3];
        for (with, amplitudes) in self.with_nodes.iter().zip(&self.amplitudes) {
            for (relief, amplitude) in relief.iter_mut().zip(amplitudes[b]) {
                for (relief, with) in relief.iter_mut().zip(with[a]) {
                    *relief += with * amplitude;
                }
            }
        }
        relief
    }

    /// Adds the modes to the derivatives `slopes` of a displacement, by component, axis and point; `u(a)` is that of
    /// node `a` of the cell.
    #[inline(always)]
    fn add(&self, u: impl Fn(usize) -> [f64; 3], slopes: &mut [[[f64; Q]; 3]; 3]) {
        for (i, by_node) in self.amplitudes.iter().enumerate() {
            let mut amplitude = 0.0;
            for (a, by_component) in by_node.iter().enumerate() {
                let u = u(a);
                (0..3).for_each(|c| amplitude -= by_component[c] * u[c]);
            }
            for (slopes, mode) in slopes[i % 3].iter_mut().zip(&self.slopes[i / 3]) {
                for q in 0..Q {
                    slopes[q] += amplitude * mode[q];
                }
            }
        }
    }
}

/// Replaces `b` by the solution x of a x = b; `a` is symmetric and positive definite.
fn solve_modes<const N: usize>(a: &mut [[f64; 9]; 9], b: &mut [[[f64; 3]; N]; 9]) {
    let take_off = |b: &mut [[[f64; 3]; N]; 9], from: usize, row: usize, factor: f64| {
        let other = b[row];
        for (b, other) in b[from].as_flattened_mut().iter_mut().zip(other.as_flattened()) {
            *b -= factor * other;
        }
    };
    for row in 0..9 {
        for below in row + 1..9 {
            let factor = a[below][row] / a[row][row];
            (row..9).for_each(|c| a[below][c] -= factor * a[row][c]);
            take_off(b, below, row, factor);
        }
    }
    for row in (0..9).rev() {
        for (right, factor) in a[row].iter().enumerate().skip(row + 1) {
            take_off(b, row, right, *factor);
        }
        b[row].as_flattened_mut().iter_mut().for_each(|b| *b /= a[row][row]);
    }
}

impl Stiffness {
    pub fn new(poisson: f64, epsilon: f64, penalty: f64, bending_modes: bool) -> Self {
        Self {
            lambda: poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
            mu: 1.0 / (2.0 * (1.0 + poisson)),
            void: epsilon,
            penalty,
            solid_above: None,
            bending_modes,
        }
    }

    #[inline(always)]
    fn of(&self, rho: f64) -> f64 {
        let rho = if rho > 0.0 { rho } else { 0.0 };
        let power = if self.penalty == 3.0 {
            rho * rho * rho
        } else {
            pow(rho, self.penalty)
        };
        self.void + (1.0 - self.void) * power
    }

    /// The stiffness between two functions with the derivatives `a` and `b`, by component of the first and the second.
    #[inline(always)]
    fn between<const Q: usize>(&self, a: &[[f64; Q]; 3], b: &[[f64; Q]; 3], weight: &[f64; Q]) -> [[f64; 3]; 3] {
        let mut m = [[0.0; 3]; 3];
        for (m, a) in m.iter_mut().zip(a) {
            for (m, b) in m.iter_mut().zip(b) {
                for q in 0..Q {
                    *m += weight[q] * a[q] * b[q];
                }
            }
        }
        let trace = self.mu * (m[0][0] + m[1][1] + m[2][2]);
        std::array::from_fn(|r| {
            std::array::from_fn(|c| self.lambda * m[r][c] + self.mu * m[c][r] + if r == c { trace } else { 0.0 })
        })
    }

    #[inline(always)]
    fn slope(&self, rho: f64) -> f64 {
        let rho = if rho > 0.0 { rho } else { 0.0 };
        let power = if self.penalty == 3.0 {
            rho * rho
        } else {
            pow(rho, self.penalty - 1.0)
        };
        (1.0 - self.void) * self.penalty * power
    }
}

/// The derivatives of each component along the axes at the point `q`, from the displacement of the nodes
fn slopes_at<const N: usize, const Q: usize>(
    gradients: &[[[f64; Q]; 3]; N],
    u: &[[f64; 3]; N],
    q: usize,
) -> [[f64; 3]; 3] {
    let slope = |c: usize, d: usize| (0..N).map(|a| u[a][c] * gradients[a][d][q]).sum();
    std::array::from_fn(|c| std::array::from_fn(|d| slope(c, d)))
}

impl<const N: usize, const Q: usize> Shape<N, Q> {
    /// `point(q)` is a quadrature point with its weight, `function(a, x)` the shape function of node `a` with its
    /// slopes.
    fn new(point: impl Fn(usize) -> ([f64; 3], f64), function: impl Fn(usize, [f64; 3]) -> (f64, [f64; 3])) -> Self {
        let at = |a, q| function(a, point(q).0);
        Self {
            values: std::array::from_fn(|a| std::array::from_fn(|q| at(a, q).0)),
            slopes: std::array::from_fn(|a| std::array::from_fn(|d| std::array::from_fn(|q| at(a, q).1[d]))),
            weights: std::array::from_fn(|q| point(q).1),
        }
    }

    /// Derivatives of the position along the axes of the reference cell: by axis, direction and point.
    #[inline(always)]
    fn edges(&self, points: &[[f64; 3]], cell: &[u32]) -> [[[f64; Q]; 3]; 3] {
        let mut j = [[[0.0; Q]; 3]; 3];
        for (slopes, &node) in self.slopes.iter().zip(cell) {
            let x = points[node as usize];
            for (j, slope) in j.iter_mut().zip(slopes) {
                for (j, x) in j.iter_mut().zip(x) {
                    for q in 0..Q {
                        j[q] += x * slope[q];
                    }
                }
            }
        }
        j
    }

    /// Whether the volume is positive at each point. Below the share `flat` of the box spanned by the edges it counts
    /// as none.
    pub fn is_sound(&self, points: &[[f64; 3]], cell: &[u32], flat: f64) -> bool {
        let j = self.edges(points, cell);
        (0..Q).all(|q| {
            let [a, b, c] = j.map(|j| j.map(|j| j[q]));
            let length = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            let volume = a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0]);
            volume > flat * length(a) * length(b) * length(c)
        })
    }

    #[inline(always)]
    fn geometry(&self, points: &[[f64; 3]], cell: &[u32]) -> Geometry<N, Q> {
        let j = self.edges(points, cell);
        // The cofactors: for each reference axis the cross product of the other two edges.
        let mut inverse = [[[0.0; Q]; 3]; 3];
        for (axis, inverse) in inverse.iter_mut().enumerate() {
            let (a, b) = (&j[(axis + 1) % 3], &j[(axis + 2) % 3]);
            for (d, inverse) in inverse.iter_mut().enumerate() {
                let (e, f) = ((d + 1) % 3, (d + 2) % 3);
                for q in 0..Q {
                    inverse[q] = a[e][q] * b[f][q] - a[f][q] * b[e][q];
                }
            }
        }
        let mut volume = [0.0; Q];
        for q in 0..Q {
            let determinant =
                j[0][0][q] * inverse[0][0][q] + j[0][1][q] * inverse[0][1][q] + j[0][2][q] * inverse[0][2][q];
            for inverse in inverse.iter_mut().flatten() {
                inverse[q] /= determinant;
            }
            volume[q] = determinant * self.weights[q];
        }
        let mut gradients = [[[0.0; Q]; 3]; N];
        for (gradients, slopes) in gradients.iter_mut().zip(&self.slopes) {
            for (slope, inverse) in slopes.iter().zip(&inverse) {
                for (gradient, inverse) in gradients.iter_mut().zip(inverse) {
                    for q in 0..Q {
                        gradient[q] += inverse[q] * slope[q];
                    }
                }
            }
        }
        (gradients, volume)
    }

    /// `weight` is the stiffness at each point times the volume it stands for.
    #[inline(always)]
    fn bending(
        &self,
        material: &Stiffness,
        points: &[[f64; 3]],
        cell: &[u32],
        (gradients, volume): &Geometry<N, Q>,
        weight: &[f64; Q],
    ) -> Option<Bending<N, Q>> {
        if !material.bending_modes || N != 8 {
            return None;
        }
        // In a hexahedron the mean over the points is the value in the middle.
        let j = self
            .edges(points, cell)
            .map(|j| j.map(|j| j.iter().sum::<f64>() / Q as f64));
        let slopes = std::array::from_fn(|mode| {
            let (a, b) = (j[(mode + 1) % 3], j[(mode + 2) % 3]);
            std::array::from_fn(|d| {
                let (e, f) = ((d + 1) % 3, (d + 2) % 3);
                let across = a[e] * b[f] - a[f] * b[e];
                // The scale of a mode is free.
                std::array::from_fn(|q| (1.0 - 2.0 * gauss(q >> mode & 1)) * across * self.weights[q] / volume[q])
            })
        });
        let mut own = [[0.0; 9]; 9];
        let mut with_nodes = [[[0.0; 3]; N]; 9];
        for (m, mode) in slopes.iter().enumerate() {
            for (n, other) in slopes.iter().enumerate() {
                let block = material.between(mode, other, weight);
                (0..3).for_each(|r| own[3 * m + r][3 * n..][..3].copy_from_slice(&block[r]));
            }
            for (a, gradient) in gradients.iter().enumerate() {
                let block = material.between(mode, gradient, weight);
                (0..3).for_each(|r| with_nodes[3 * m + r][a] = block[r]);
            }
        }
        let mut amplitudes = with_nodes;
        solve_modes(&mut own, &mut amplitudes);
        Some(Bending {
            slopes,
            with_nodes,
            amplitudes,
        })
    }

    /// Of the shape functions over the cell; their sum is its volume.
    pub fn integrals(&self, points: &[[f64; 3]], cell: &[u32], to: &mut [f64]) {
        let (_, volume) = self.geometry(points, cell);
        for (to, values) in to.iter_mut().zip(&self.values) {
            *to = (0..Q).map(|q| values[q] * volume[q]).sum();
        }
    }

    /// Hands the volume that is solid above `level` to `add`, divided among the nodes that are.
    pub fn solid(
        &self,
        points: &[[f64; 3]],
        cell: &[u32],
        density: impl Fn(u32) -> f64,
        level: f64,
        mut add: impl FnMut(usize, f64),
    ) {
        let (_, volume) = self.geometry(points, cell);
        let nodal: [f64; N] = std::array::from_fn(|a| density(cell[a]));
        // As for the stiffness
        let range = 0.5 * range_of(nodal.into_iter());
        for (q, volume) in volume.into_iter().enumerate() {
            let middle = (0..N).map(|a| nodal[a] * self.values[a][q]).sum();
            let solid = || (0..N).filter(|a| nodal[*a] > level);
            let whole: f64 = solid().map(|a| self.values[a][q]).sum();
            let filled = volume * share_above(level, middle, range);
            solid().for_each(|a| add(a, filled * self.values[a][q] / whole));
        }
    }

    /// Hands the entries of R² K + M of the filter to `add`: node, node from there on, value.
    #[inline(always)]
    pub fn filter(&self, points: &[[f64; 3]], cell: &[u32], radius: f64, mut add: impl FnMut(usize, usize, f64)) {
        let (gradients, volume) = self.geometry(points, cell);
        for a in 0..N {
            for b in a..N {
                let mut sum = 0.0;
                for q in 0..Q {
                    let slopes: f64 = (0..3).map(|d| gradients[a][d][q] * gradients[b][d][q]).sum();
                    sum += volume[q] * (self.values[a][q] * self.values[b][q] + radius * radius * slopes);
                }
                add(a, b, sum);
            }
        }
    }

    /// Hands the strain at each quadrature point to `add`: the stiffness it stands for, its place, and the derivatives
    /// of each component of `u` along the axes.
    #[inline(always)]
    pub fn strain(
        &self,
        material: &Stiffness,
        points: &[[f64; 3]],
        cell: &[u32],
        nodal: &[f64],
        u: impl Fn(usize) -> [f64; 3],
        mut add: impl FnMut(f64, [f64; 3], [[f64; 3]; 3]),
    ) {
        let geometry = self.geometry(points, cell);
        let mut weight = self.stiffnesses(material, nodal, cell);
        for q in 0..Q {
            weight[q] *= geometry.1[q];
        }
        let mut of_modes = [[[0.0; Q]; 3]; 3];
        if let Some(bending) = self.bending(material, points, cell, &geometry, &weight) {
            bending.add(|a| u(cell[a] as usize), &mut of_modes);
        }
        for q in 0..Q {
            let mut place = [0.0; 3];
            let mut slopes = of_modes.map(|of_modes| of_modes.map(|of_modes| of_modes[q]));
            for ((node, gradient), values) in cell.iter().zip(&geometry.0).zip(&self.values) {
                let (x, u) = (points[*node as usize], u(*node as usize));
                for c in 0..3 {
                    place[c] += values[q] * x[c];
                    (0..3).for_each(|d| slopes[c][d] += u[c] * gradient[d][q]);
                }
            }
            add(weight[q], place, slopes);
        }
    }

    /// The largest value of ρ σ² at the quadrature points, with the von Mises stress σ of solid material for a shear modulus of
    /// 1 under the displacement `u` of the nodes. The bending modes do not count.
    pub fn largest_stress(&self, points: &[[f64; 3]], cell: &[u32], nodal: &[f64], u: &[[f64; 3]; N]) -> f64 {
        let (gradients, _) = self.geometry(points, cell);
        let density = self.density(nodal, cell);
        let at = |q: usize| density[q].max(0.0) * square_of(slopes_at(&gradients, u, q)).0;
        (0..Q).map(at).fold(0.0, |a, b| if b > a { b } else { a })
    }

    /// Returns ∫ t⁶ dV for t = ρ σ² / `largest` as in [`Shape::largest_stress`], and writes its derivatives with respect to
    /// `u` and to the densities of the nodes.
    pub fn stress_mean(
        &self,
        points: &[[f64; 3]],
        cell: &[u32],
        nodal: &[f64],
        largest: f64,
        u: &[[f64; 3]; N],
    ) -> (f64, [[f64; 3]; N], [f64; N]) {
        let (gradients, volume) = self.geometry(points, cell);
        let density = self.density(nodal, cell);
        let (mut sum, mut by_u, mut by_density) = (0.0, [[0.0; 3]; N], [0.0; N]);
        for q in 0..Q {
            let (square, slopes) = square_of(slopes_at(&gradients, u, q));
            let (rho, square) = (density[q].max(0.0), square / largest);
            let t = rho * square;
            let power = volume[q] * (t * t * (t * t) * t);
            sum += power * t;
            for a in 0..N {
                by_density[a] += 6.0 * power * square * self.values[a][q];
                for (to, slopes) in by_u[a].iter_mut().zip(&slopes) {
                    let along: f64 = (0..3).map(|d| slopes[d] * gradients[a][d][q]).sum();
                    *to += 6.0 * power * rho / largest * along;
                }
            }
        }
        (sum, by_u, by_density)
    }

    /// Hands K u of the cell to `add`, node by node.
    pub fn answer(
        &self,
        material: &Stiffness,
        points: &[[f64; 3]],
        cell: &[u32],
        nodal: &[f64],
        u: impl Fn(usize) -> [f64; 3],
        mut add: impl FnMut(usize, [f64; 3]),
    ) {
        self.stiffness(material, points, cell, nodal, |a, b, block| {
            let of = |a: usize| u(cell[a] as usize);
            // The block has a column for each component at `b`.
            let (at_a, at_b) = (of(a), of(b));
            add(a, std::array::from_fn(|r| (0..3).map(|c| block[c][r] * at_b[c]).sum()));
            if a != b {
                add(b, std::array::from_fn(|c| (0..3).map(|r| block[c][r] * at_a[r]).sum()));
            }
        });
    }

    #[inline(always)]
    fn density(&self, nodal: &[f64], cell: &[u32]) -> [f64; Q] {
        let mut density = [0.0; Q];
        for (values, &node) in self.values.iter().zip(cell) {
            let rho = nodal[node as usize];
            for q in 0..Q {
                density[q] += rho * values[q];
            }
        }
        density
    }

    #[inline(always)]
    fn stiffnesses(&self, material: &Stiffness, nodal: &[f64], cell: &[u32]) -> [f64; Q] {
        let density = self.density(nodal, cell);
        let Some(level) = material.solid_above else {
            return density.map(|rho| material.of(rho));
        };
        // A point stands for a piece of about half the size of the cell.
        let range = 0.5 * range_of(cell.iter().map(|node| nodal[*node as usize]));
        density.map(|rho| stiffness_above(level, rho, range))
    }

    /// Hands the 3×3 blocks of the stiffness matrix to `add`: node, node from there on, block by columns.
    #[inline(always)]
    pub fn stiffness(
        &self,
        material: &Stiffness,
        points: &[[f64; 3]],
        cell: &[u32],
        nodal: &[f64],
        mut add: impl FnMut(usize, usize, [[f64; 3]; 3]),
    ) {
        let geometry = self.geometry(points, cell);
        let mut weight = self.stiffnesses(material, nodal, cell);
        for q in 0..Q {
            weight[q] *= geometry.1[q];
        }
        let bending = self.bending(material, points, cell, &geometry, &weight);
        let gradients = &geometry.0;
        let (lambda, mu) = (material.lambda, material.mu);
        for a in 0..N {
            let mut scaled = gradients[a];
            for scaled in &mut scaled {
                for q in 0..Q {
                    scaled[q] *= weight[q];
                }
            }
            for (b, other) in gradients.iter().enumerate().skip(a) {
                // m[r][c] = ∫ E ∂a/∂r ∂b/∂c
                let mut m = [[0.0; 3]; 3];
                for (m, scaled) in m.iter_mut().zip(&scaled) {
                    for (m, other) in m.iter_mut().zip(other) {
                        let mut sum = 0.0;
                        for q in 0..Q {
                            sum += scaled[q] * other[q];
                        }
                        *m = sum;
                    }
                }
                let trace = mu * (m[0][0] + m[1][1] + m[2][2]);
                let mut block: [[f64; 3]; 3] = std::array::from_fn(|c| {
                    std::array::from_fn(|r| lambda * m[r][c] + mu * m[c][r] + if r == c { trace } else { 0.0 })
                });
                if let Some(bending) = &bending {
                    for (block, relief) in block.iter_mut().zip(bending.relief(a, b)) {
                        (0..3).for_each(|r| block[r] -= relief[r]);
                    }
                }
                add(a, b, block);
            }
        }
    }

    /// Returns uᵀ K v of the cell and writes `weight` times its derivatives with respect to the densities of the nodes.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn energy(
        &self,
        material: &Stiffness,
        points: &[[f64; 3]],
        cell: &[u32],
        nodal: &[f64],
        weight: f64,
        u: &[[f64; 3]],
        v: &[[f64; 3]],
        derivatives: &mut [f64],
    ) -> f64 {
        let geometry = self.geometry(points, cell);
        let (gradients, volume) = &geometry;
        let (density, stiffness) = (self.density(nodal, cell), self.stiffnesses(material, nodal, cell));
        let at_point = std::array::from_fn(|q| stiffness[q] * volume[q]);
        let bending = self.bending(material, points, cell, &geometry, &at_point);
        let slopes = |u: &[[f64; 3]]| {
            let mut h = [[[0.0; Q]; 3]; 3];
            for (gradient, &node) in gradients.iter().zip(cell) {
                for (h, u) in h.iter_mut().zip(u[node as usize]) {
                    for (h, gradient) in h.iter_mut().zip(gradient) {
                        for q in 0..Q {
                            h[q] += u * gradient[q];
                        }
                    }
                }
            }
            if let Some(bending) = &bending {
                bending.add(|a| u[cell[a] as usize], &mut h);
            }
            h
        };
        let g = slopes(u);
        let h = if std::ptr::eq(u, v) { g } else { slopes(v) };
        let mut at_points = [0.0; Q];
        let mut total = 0.0;
        for q in 0..Q {
            let trace = |g: &[[[f64; Q]; 3]; 3]| g[0][0][q] + g[1][1][q] + g[2][2][q];
            let normal: f64 = (0..3).map(|d| g[d][d][q] * h[d][d][q]).sum();
            let shear: f64 = [(0, 1), (0, 2), (1, 2)]
                .map(|(c, d)| (g[c][d][q] + g[d][c][q]) * (h[c][d][q] + h[d][c][q]))
                .iter()
                .sum();
            let energy = volume[q] * (material.lambda * trace(&g) * trace(&h) + material.mu * (2.0 * normal + shear));
            total += stiffness[q] * energy;
            at_points[q] = weight * material.slope(density[q]) * energy;
        }
        for (to, values) in derivatives.iter_mut().zip(&self.values) {
            *to = (0..Q).map(|q| values[q] * at_points[q]).sum();
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ∫ xᵃ yᵇ zᶜ over the reference cell by its quadrature.
    fn integral<const N: usize, const Q: usize>(shape: &Shape<N, Q>, corners: [[f64; 3]; N], power: [i32; 3]) -> f64 {
        (0..Q)
            .map(|q| {
                let x: [f64; 3] = std::array::from_fn(|d| (0..N).map(|a| shape.values[a][q] * corners[a][d]).sum());
                shape.weights[q] * (0..3).map(|d| x[d].powi(power[d])).product::<f64>()
            })
            .sum()
    }

    fn factorial(n: i32) -> f64 {
        (1..=n).map(f64::from).product()
    }

    fn powers(most: i32) -> impl Iterator<Item = [i32; 3]> {
        (0..=most).flat_map(move |a| (0..=most).flat_map(move |b| (0..=most).map(move |c| [a, b, c])))
    }

    fn assert_close(found: f64, exact: f64, what: &str, power: [i32; 3]) {
        assert!((found / exact - 1.0).abs() < 1e-14, "{what} {power:?}: {found} {exact}");
    }

    #[test]
    fn the_quadrature_is_as_exact_as_stated() {
        let shapes = Shapes::new();
        let one = |n: i32| 1.0 / f64::from(n + 1);
        let square = SQUARE.map(|c| c.map(|far| f64::from(u8::from(far))));
        for p @ [a, b, c] in powers(4) {
            let sum = a + b + c;
            if sum <= 2 {
                let corners = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                let exact = factorial(a) * factorial(b) * factorial(c) / factorial(sum + 3);
                assert_close(integral(&shapes.tetrahedron, corners, p), exact, "tetrahedron", p);
            }
            if a.max(b).max(c) <= 3 {
                let corners = std::array::from_fn(|n| [square[n % 4][0], square[n % 4][1], (n / 4) as f64]);
                assert_close(
                    integral(&shapes.hexahedron, corners, p),
                    one(a) * one(b) * one(c),
                    "hexahedron",
                    p,
                );
            }
            if a + b <= 4 && c <= 3 {
                let triangle = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
                let corners = std::array::from_fn(|n| [triangle[n % 3][0], triangle[n % 3][1], (n / 3) as f64]);
                let exact = factorial(a) * factorial(b) / factorial(a + b + 2) * one(c);
                assert_close(integral(&shapes.prism, corners, p), exact, "prism", p);
            }
            if sum <= 3 {
                let corners = std::array::from_fn(|n| match square.get(n) {
                    Some([x, y]) => [*x, *y, 0.0],
                    None => [0.0, 0.0, 1.0],
                });
                // ∫ (1 - z)^(a + b + 2) zᶜ dz is a beta function
                let along = factorial(a + b + 2) * factorial(c) / factorial(sum + 3);
                assert_close(
                    integral(&shapes.pyramid, corners, p),
                    one(a) * one(b) * along,
                    "pyramid",
                    p,
                );
            }
        }
    }
}
