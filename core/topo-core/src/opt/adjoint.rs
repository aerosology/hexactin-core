//! How a value that depends on the displacement changes with the design, for one more solution.

use super::analysis::multiply;
use super::weight::Weight;
use crate::discretization::Discretization;
use crate::job::{Context, JobError, try_vec};

/// Of the densities that the displacement belongs to
pub struct Densities<'a> {
    pub physical: &'a [f64],
    /// Derivative of the physical with respect to the filtered density
    pub slope: &'a [f64],
    pub weight: Option<&'a Weight>,
    /// The number of the one that moves it
    pub load: usize,
}

/// Start vectors of the equations for one value
pub struct Adjoint {
    /// Of the solver
    tolerance: f64,
    /// The displacement if the derivative of the value with respect to the displacement were the load
    displacement: Vec<f64>,
    filtered: Vec<f64>,
}

impl Adjoint {
    pub fn new(nodes: usize, tolerance: f64) -> Result<Self, JobError> {
        Ok(Self {
            tolerance,
            displacement: try_vec(0.0, 3 * nodes)?,
            filtered: try_vec(0.0, nodes)?,
        })
    }

    /// The derivative with respect to the density of each cell, and the iterations of the solver. `pull` is the derivative of the
    /// value with respect to the displacement `u`, and `change` that with respect to the physical density at a fixed `u`.
    /// `on` still has the stiffness with which `u` was found.
    pub fn back_to_cells(
        &mut self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        densities: &Densities<'_>,
        u: &[f64],
        pull: &[f64],
        mut change: Vec<f64>,
    ) -> Result<(Vec<f64>, usize), JobError> {
        let Densities {
            physical,
            slope,
            weight,
            load,
        } = *densities;
        let iterations = on.solve(cx, self.tolerance, pull, &mut self.displacement)?;
        on.add_energy(cx, -1.0, u, &self.displacement, &mut change)?;
        if let Some(weight) = weight {
            weight.add_change(cx.pool, load, 1.0, physical, &self.displacement, &mut change);
        }
        let mut back = try_vec(0.0, change.len())?;
        multiply(cx, &change, slope, &mut back);
        let mut change = try_vec(0.0, on.cells())?;
        on.filter_transposed(cx, &back, &mut self.filtered, &mut change)?;
        Ok((change, iterations))
    }
}
