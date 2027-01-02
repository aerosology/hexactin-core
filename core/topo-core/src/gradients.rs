//! Conjugate gradients for the displacements, on a grid and on a free mesh.

use crate::job::{Context, JobError, try_vec};
use crate::pool::Pool;
use crate::vector::{change, dots, slices, slices_mut};

/// Relative residual of the displacements, in the norm of the preconditioner, unless less is asked for.
pub const TOLERANCE: f64 = 1e-8;
/// Far more than a problem that is held properly needs, even at the highest contrast.
pub const LIMIT: usize = 1000;
/// So often the estimates of a multigrid method are raised, by so much, until it is positive. What is left then comes from rounding.
pub const RAISES: usize = 5;
pub const RAISED: f64 = 1.2;

#[derive(Clone, Copy, PartialEq)]
pub enum Preconditioner {
    /// It needs a good start: the one in `x`, to which `r` belongs.
    Rough,
    /// The same, but it is positive only if its estimates are right. Where it turns out not to be, [`Gradients::solve`] ends before its limit.
    Estimated,
    /// It needs no start, as each answer has several more digits right.
    NearlyExact,
}

/// With this much less left after a step, the next one is as good.
const GREAT_STEP: f64 = 0.01;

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

    /// Improves `x`, once `b` is set, and for a [rough](Preconditioner) preconditioner `r` as well. `multiply(p, q)` sets
    /// q = K p, and `precondition(r, z)` makes z an approximate solution for r. Ends once the residual is `tolerance` times as
    /// large as for x = 0. Returns the number of iterations; more than `limit` are an error. With a `tolerance` of 1, `x` is what the
    /// preconditioner makes of `b`, and `r` is not needed.
    pub fn solve(
        &mut self,
        cx: &Context<'_>,
        kind: Preconditioner,
        tolerance: f64,
        limit: usize,
        multiply: impl Fn(&[Vec<f64>; N], &mut [Vec<f64>; N]),
        mut precondition: impl FnMut(&[Vec<f64>; N], &mut [Vec<f64>; N]),
    ) -> Result<usize, JobError> {
        let pool = cx.pool;
        let dot = |a: &[Vec<f64>; N], b: &[Vec<f64>; N]| dots(pool, slices(a), slices(b));
        let Self { b, x, r, z, p, q } = self;
        precondition(b, z);
        if tolerance >= 1.0 {
            if kind == Preconditioner::Estimated && dot(b, z) < 0.0 {
                return Err(JobError::NotConverged { iterations: 0 });
            }
            std::mem::swap(x, z);
            return Ok(1);
        }
        let goal = tolerance * dot(z, z).sqrt();
        if goal == 0.0 {
            x.iter_mut().for_each(|x| x.fill(0.0));
            return Ok(0);
        }
        match kind {
            // From 0 on r is b, for which z is known.
            Preconditioner::Rough | Preconditioner::Estimated if x.iter().flatten().all(|x| *x == 0.0) => {}
            Preconditioner::Rough | Preconditioner::Estimated => precondition(r, z),
            Preconditioner::NearlyExact => {
                x.iter_mut().for_each(|x| x.fill(0.0));
                r.iter_mut().zip(b).for_each(|(r, b)| r.copy_from_slice(b));
            }
        }
        let mut energy = dot(r, z);
        let (mut beta, mut before) = (0.0, 0.0);
        for iteration in 0..limit {
            cx.check_cancelled()?;
            let left = dot(z, z).sqrt();
            if left <= goal {
                return Ok(iteration);
            }
            // z is about what x lacks, and lacks itself what the step before suggests.
            let shrinks = left / before;
            if kind == Preconditioner::NearlyExact && shrinks < GREAT_STEP && left * shrinks <= 0.1 * goal {
                add(pool, 1.0, z, x);
                return Ok(iteration);
            }
            before = left;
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
            if kind == Preconditioner::Estimated && energy < 0.0 {
                return Err(JobError::NotConverged { iterations: iteration });
            }
        }
        Err(JobError::NotConverged { iterations: limit })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::CancelWord;
    use crate::pool::NativePool;

    #[test]
    fn a_nearly_exact_preconditioner_ends_with_a_step_that_needs_no_check() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let stiffness = |i: usize| 1.0 + i as f64;
        for (error, expected) in [(1e-5, 1), (1e-3, 2)] {
            let mut on = Gradients::<1>::new(100).unwrap();
            on.b[0].fill(1.0);
            on.x[0].fill(f64::NAN);
            let multiply = |p: &[Vec<f64>; 1], q: &mut [Vec<f64>; 1]| {
                (0..100).for_each(|i| q[0][i] = stiffness(i) * p[0][i]);
            };
            let precondition = |r: &[Vec<f64>; 1], z: &mut [Vec<f64>; 1]| {
                (0..100).for_each(|i| z[0][i] = r[0][i] / stiffness(i) * (1.0 + error * (i as f64).sin()));
            };
            let iterations = on.solve(&cx, Preconditioner::NearlyExact, TOLERANCE, 10, multiply, precondition);
            assert_eq!(iterations.unwrap(), expected);
            let wrong = (0..100).map(|i| (on.x[0][i] - 1.0 / stiffness(i)).abs());
            assert!(wrong.fold(0.0, f64::max) < TOLERANCE);
        }
    }
}
