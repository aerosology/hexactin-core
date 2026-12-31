//! Von Mises stress at the nodes, from the strain at the quadrature points of the cells around each: that of solid
//! material under this strain, as in the Python version.

use std::ops::{Add, Mul, Sub};

/// A linear function of the place is fitted to the strain at the quadrature points around a node, each weighted with
/// the stiffness it stands for. So void beside a part hardly counts, and the stress at its surface is not that of half
/// a cell further in.
#[derive(Default)]
pub struct Fit {
    /// Σ weight · place · placeᵀ, with places (1, x, y, z) from the node
    places: [[f64; 4]; 4],
    /// Σ weight · strain · place, for xx, yy, zz and twice xy, xz, yz
    strains: [[f64; 4]; 6],
}

/// Added to the moments of the places, as a share of their size: where all points lie in one plane or place, the strain
/// counts as constant across it.
const FLAT: f64 = 1e-6;

impl Fit {
    /// A quadrature point `from` the node with the derivatives of each component of the displacement along x, y and z.
    pub fn add(&mut self, weight: f64, from: [f64; 3], slopes: [[f64; 3]; 3]) {
        let place = [1.0, from[0], from[1], from[2]];
        for (row, a) in self.places.iter_mut().zip(place) {
            row.iter_mut().zip(place).for_each(|(sum, b)| *sum += weight * a * b);
        }
        let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = slopes;
        for (row, strain) in self.strains.iter_mut().zip([xx, yy, zz, xy + yx, xz + zx, yz + zy]) {
            row.iter_mut()
                .zip(place)
                .for_each(|(sum, b)| *sum += weight * strain * b);
        }
    }

    /// For a shear modulus of 1; 0 without a point of any weight.
    pub fn von_mises(mut self) -> f64 {
        if self.places[0][0] <= 0.0 {
            return 0.0;
        }
        let size = FLAT * (self.places[1][1] + self.places[2][2] + self.places[3][3]);
        (1..4).for_each(|d| self.places[d][d] += size);
        // Elimination from the last row up leaves the value at the node in the first; the matrix is positive.
        for pivot in (1..4).rev() {
            for row in 0..pivot {
                let factor = self.places[row][pivot] / self.places[pivot][pivot];
                for column in 0..pivot {
                    self.places[row][column] -= factor * self.places[pivot][column];
                }
                self.strains.iter_mut().for_each(|s| s[row] -= factor * s[pivot]);
            }
        }
        let [xx, yy, zz, xy, xz, yz] = self.strains.map(|s| s[0] / self.places[0][0]);
        let squares = |a: f64, b: f64, c: f64| a * a + b * b + c * c;
        (2.0 * squares(xx - yy, yy - zz, zz - xx) + 3.0 * squares(xy, xz, yz)).sqrt()
    }
}

/// The square of the von Mises stress for a shear modulus of 1 and its derivatives, from the derivatives of each component
/// of the displacement along x, y and z.
#[inline(always)]
pub fn square_of<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>>(
    slopes: [[T; 3]; 3],
) -> (T, [[T; 3]; 3]) {
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = slopes;
    let twice = |x: T| x + x;
    let (a, b, c) = (xx - yy, yy - zz, zz - xx);
    let (xy, xz, yz) = (xy + yx, xz + zx, yz + zy);
    let shear = xy * xy + xz * xz + yz * yz;
    let square = twice(a * a + b * b + c * c) + twice(shear) + shear;
    let [a, b, c] = [a - c, b - a, c - b].map(|x| twice(twice(x)));
    let [xy, xz, yz] = [xy, xz, yz].map(|x| twice(twice(x) + x));
    (square, [[a, xy, xz], [xy, b, yz], [xz, yz, c]])
}
