//! Conjugate gradients for the displacements, on a grid and on a free mesh.

use crate::job::{Context, JobError, try_vec};
use crate::pool::Pool;
use crate::vector::{change, dots, slices, slices_mut};

/// Relative residual of the displacements, in the norm of the preconditioner.
pub const TOLERANCE: f64 = 1e-8;
/// Far more than a problem that is held properly needs, even at the highest contrast.
const LIMIT: usize = 1000;

/// For K x = b, in `N` arrays each.
pub struct Gradients<const N: usize> {
    pub b: [Vec<f64>; N],
    pub x: [Vec<f64>; N],
    pub r: [Vec<f64>; N],
    z: [Vec<f64>; N],
    p: [Vec<f64>; N],
    q: [Vec<f64>; N],
}

impl<const N: usize> Gradients<N> {
    pub fn new(len: usize) -> Result<Self, JobError> {
        let vector = || -> Result<[Vec<f64>; N], JobError> {
            let mut arrays = std::array::from_fn(|_| vec![]);
            for array in &mut arrays {
                *array = try_vec(0.0, len)?;
            }
            Ok(arrays)
        };
        Ok(Self {
            b: vector()?,
            x: vector()?,
            r: vector()?,
            z: vector()?,
            p: vector()?,
            q: vector()?,
        })
    }

    /// Improves `x`, once `b` and `r` are set. `multiply(p, q)` sets q = K p, and `precondition(r, z)` makes z an
    /// approximate solution for r. Returns the number of iterations.
    pub fn solve(
        &mut self,
        cx: &Context<'_>,
        multiply: impl Fn(&[Vec<f64>; N], &mut [Vec<f64>; N]),
        mut precondition: impl FnMut(&[Vec<f64>; N], &mut [Vec<f64>; N]),
    ) -> Result<usize, JobError> {
        let pool = cx.pool;
        let dot = |a: &[Vec<f64>; N], b: &[Vec<f64>; N]| dots(pool, slices(a), slices(b));
        let Self { b, x, r, z, p, q } = self;
        precondition(b, z);
        let goal = TOLERANCE * dot(z, z).sqrt();
        if goal == 0.0 {
            x.iter_mut().for_each(|x| x.fill(0.0));
            return Ok(0);
        }
        precondition(r, z);
        let mut energy = dot(r, z);
        let mut beta = 0.0;
        for iteration in 0..LIMIT {
            cx.check_cancelled()?;
            if dot(z, z).sqrt() <= goal {
                return Ok(iteration);
            }
            change(pool, slices_mut(p), |piece, p| {
                for (p, z) in p.into_iter().zip(&*z) {
                    p.iter_mut()
                        .zip(&z[piece.clone()])
                        .for_each(|(p, z)| *p = z + beta * *p);
                }
            });
            multiply(p, q);
            let curvature = dot(p, q);
            let alpha = energy / curvature;
            if !(curvature > 0.0 && alpha.is_finite()) {
                return Err(JobError::NotConverged { iterations: iteration });
            }
            add(pool, alpha, p, x);
            add(pool, -alpha, q, r);
            precondition(r, z);
            // Not r·z / (old r·z): this form also allows for a preconditioner rounded to single precision.
            beta = -alpha * dot(z, q) / energy;
            beta = if beta > 0.0 { beta } else { 0.0 };
            energy = dot(r, z);
        }
        Err(JobError::NotConverged { iterations: LIMIT })
    }
}

fn add<const N: usize>(pool: &Pool, factor: f64, x: &[Vec<f64>; N], to: &mut [Vec<f64>; N]) {
    change(pool, slices_mut(to), |piece, to| {
        for (to, x) in to.into_iter().zip(x) {
            to.iter_mut()
                .zip(&x[piece.clone()])
                .for_each(|(to, x)| *to += factor * x);
        }
    });
}
