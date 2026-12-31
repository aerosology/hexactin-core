//! The density filter on a free mesh: (R² K + M) x = b, solved by conjugate gradients. On a single layer of
//! cells a direct solver preconditions; elsewhere multigrid where the radius spans many cells, and otherwise the diagonal.

use super::multigrid::{Multigrid, Nodes, Smoothing};
use super::sheet::{Layer, Sheet};
use super::sparse::Graph;
use crate::job::{Context, JobError, try_vec};
use crate::vector::{change, convert, dot, to_single};
use std::sync::Arc;

/// Relative residual, in the norm of the preconditioner. Well below the tolerance of the displacements.
const TOLERANCE: f64 = 1e-9;
const LIMIT: usize = 1000;
/// A solve that takes more iterations than this is the last to use the diagonal.
const PATIENCE: usize = 40;

pub struct Filter {
    graph: Arc<Graph>,
    /// For the entries of [`Graph::half`].
    values: Vec<[[f64; 1]; 1]>,
    inverse: Vec<f64>,
    multigrid: Option<Multigrid<1, 1>>,
    sheet: Option<Sheet<1>>,
    /// In single precision, for `sheet`: the right-hand side and the solution
    single: [Vec<[f32; 1]>; 2],
    pub b: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
}

impl Filter {
    pub fn new(graph: Arc<Graph>, values: Vec<[[f64; 1]; 1]>, layer: Option<Arc<Layer>>) -> Result<Self, JobError> {
        let nodes = graph.full.rows();
        let mut inverse = try_vec(0.0, nodes)?;
        for (i, inverse) in inverse.iter_mut().enumerate() {
            *inverse = 1.0 / values[graph.half.row(i).start][0][0];
        }
        let vector = || try_vec(0.0, nodes);
        let sheet = layer.and_then(|layer| {
            let unknowns = vec![(0, false); layer.pairs.len()];
            Sheet::new(layer, &graph, 1, unknowns)
        });
        let of_sheet = if sheet.is_some() { nodes } else { 0 };
        Ok(Self {
            sheet,
            single: [try_vec([0.0], of_sheet)?, try_vec([0.0], of_sheet)?],
            graph,
            values,
            inverse,
            multigrid: None,
            b: vector()?,
            r: vector()?,
            z: vector()?,
            p: vector()?,
            q: vector()?,
        })
    }

    #[cfg(test)]
    pub fn uses_multigrid(&self) -> bool {
        self.multigrid.is_some()
    }

    #[cfg(test)]
    pub fn is_direct(&self) -> bool {
        self.sheet.is_some()
    }

    #[cfg(test)]
    pub fn solve_without_sheet(&mut self) {
        self.sheet = None;
    }

    /// For the right-hand side in `b`, from the start vector `x`. `points` are the places of the nodes.
    pub fn solve(&mut self, cx: &Context<'_>, points: &[[f64; 3]], x: &mut [f64]) -> Result<(), JobError> {
        if let Some(sheet) = &mut self.sheet
            && !sheet.prepare(cx, &self.values, self.b.as_chunks().0)?
        {
            self.sheet = None;
        }
        if let Some(mut sheet) = self.sheet.take() {
            let [mut from, mut to] = std::mem::take(&mut self.single);
            x.fill(0.0);
            let solved = self.conjugate_gradients(cx, x, |r, z| {
                let size = to_single(cx.pool, [r], [from.as_flattened_mut()]);
                sheet.solve(cx.pool, &from, &mut to);
                convert(cx.pool, [to.as_flattened()], [z], |z| f64::from(z) * size);
            });
            (self.sheet, self.single) = (Some(sheet), [from, to]);
            return solved.map(|_| ());
        }
        let solved = self.solve_roughly(cx, x);
        let enough = match solved {
            Ok(iterations) => iterations <= PATIENCE,
            // On very flat cells the diagonal alone is not enough.
            Err(JobError::NotConverged { .. }) => false,
            Err(_) => true,
        };
        if enough || self.multigrid.is_some() {
            return solved.map(|_| ());
        }
        let count = points.len();
        let smoothing = Smoothing { degree: 1, range: 4.0 };
        let nodes = Nodes {
            points: points.to_vec(),
            motions: try_vec([[1.0]], count)?,
        };
        let mut multigrid = Multigrid::new(cx, self.graph.clone(), smoothing, &try_vec(false, count)?, &nodes)?;
        // Single precision has a small range, so the largest entry becomes 1.
        let largest = self.values.iter().fold(0.0, |a: f64, b| a.max(b[0][0].abs()));
        let scaled: Vec<_> = self.values.iter().map(|value| [[value[0][0] / largest]]).collect();
        multigrid.update(cx, &scaled)?;
        self.multigrid = Some(multigrid);
        if solved.is_err() {
            self.solve_roughly(cx, x)?;
        }
        Ok(())
    }

    fn solve_roughly(&mut self, cx: &Context<'_>, x: &mut [f64]) -> Result<usize, JobError> {
        let pool = cx.pool;
        let (mut multigrid, inverse) = (self.multigrid.take(), std::mem::take(&mut self.inverse));
        let solved = self.conjugate_gradients(cx, x, |r, z| {
            let Some(multigrid) = &mut multigrid else {
                change(pool, [z], |piece, [z]| {
                    for ((z, r), inverse) in z.iter_mut().zip(&r[piece.clone()]).zip(&inverse[piece]) {
                        *z = r * inverse;
                    }
                });
                return;
            };
            let size = to_single(pool, [r], [multigrid.right_hand_side().as_flattened_mut()]);
            convert(pool, [multigrid.solve(pool).as_flattened()], [z], |z| {
                f64::from(z) * size
            });
        });
        (self.multigrid, self.inverse) = (multigrid, inverse);
        solved
    }

    fn conjugate_gradients(
        &mut self,
        cx: &Context<'_>,
        x: &mut [f64],
        mut precondition: impl FnMut(&[f64], &mut [f64]),
    ) -> Result<usize, JobError> {
        let pool = cx.pool;
        let Self {
            graph,
            values,
            b,
            r,
            z,
            p,
            q,
            ..
        } = self;
        let add_product = |factor: f64, x: &[f64], y: &mut [f64]| {
            graph.add_product(pool, factor, values, x.as_chunks::<1>().0, y.as_chunks_mut::<1>().0);
        };
        precondition(b, z);
        let goal = TOLERANCE * TOLERANCE * dot(pool, b, z);
        if goal == 0.0 {
            x.fill(0.0);
            return Ok(0);
        }
        r.copy_from_slice(b);
        add_product(-1.0, x, r);
        precondition(r, z);
        let mut energy = dot(pool, r, z);
        let mut beta = 0.0;
        for iteration in 0..LIMIT {
            cx.check_cancelled()?;
            if energy <= goal {
                return Ok(iteration);
            }
            change(pool, [&mut *p, &mut *q], |piece, [p, q]| {
                p.iter_mut().zip(&z[piece]).for_each(|(p, z)| *p = z + beta * *p);
                q.fill(0.0);
            });
            add_product(1.0, p, q);
            let alpha = energy / dot(pool, p, q);
            if !alpha.is_finite() {
                return Err(JobError::NotConverged { iterations: iteration });
            }
            change(pool, [&mut *x, &mut *r], |piece, [x, r]| {
                let (p, q) = (&p[piece.clone()], &q[piece.clone()]);
                for i in 0..piece.len() {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * q[i];
                }
            });
            precondition(r, z);
            // This form also allows for a preconditioner rounded to single precision.
            beta = -alpha * dot(pool, z, q) / energy;
            energy = dot(pool, r, z);
        }
        Err(JobError::NotConverged { iterations: LIMIT })
    }
}
