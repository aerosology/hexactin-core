//! The stress of a design, as a mean with its derivative, and that of its finished part, as the highest value.

use super::adjoint::{Adjoint, Densities};
use super::lightest::shown_from;
use super::{Carried, Optimization};
use crate::discretization::{Discretization, StressMean};
use crate::job::{Context, JobError, try_collect, try_vec};
use crate::problem::Zone;
use crate::vector::largest;

/// How much of the stress counts close to supports and loads. With none of it the material there could be taken away.
const SPARED: f64 = 0.6;

/// Where the stress counts
pub struct Counted {
    /// Nodes at which the highest one does not count
    spared: Vec<bool>,
    /// One per cell, for the square of the stress in the mean
    weights: Vec<f64>,
}

impl Counted {
    /// `spared` as in [`Problem::spared`](crate::problem::Problem::spared)
    pub fn new(spared: &[bool], zones: &[Zone], on: &dyn Discretization) -> Result<Self, JobError> {
        let mut own = try_vec(false, on.nodes())?;
        own.iter_mut().zip(spared).for_each(|(to, from)| *to = *from);
        let counting = on.cells_beside(&own)?;
        let less = SPARED * SPARED;
        let weights = try_collect(counting.iter().map(|counts| if *counts { 1.0 } else { less }))?;
        // Cells beside the part are void as well.
        let mut counting = counting.iter().zip(zones);
        if !counting.any(|(counts, zone)| *counts && *zone != Zone::Void) {
            return Err(JobError::BadInput(
                "no place is left whose stress counts: spare less around supports and loads".into(),
            ));
        }
        Ok(Self { spared: own, weights })
    }

    /// Of the design. Adds the derivatives of the logarithm of the mean with respect to `u` to `pull`, and those with respect to the
    /// physical density at a fixed `u` to `change`.
    pub fn mean(
        &self,
        cx: &Context<'_>,
        on: &dyn Discretization,
        u: &[f64],
        pull: &mut [f64],
        change: &mut [f64],
    ) -> Result<StressMean, JobError> {
        let none = StressMean {
            largest: 0.0,
            mean: 0.0,
        };
        Ok(on.stress_mean(cx, &self.weights, u, pull, change)?.unwrap_or(none))
    }

    /// The highest one in a finished part. Nodes with a load count as solid.
    pub fn highest(
        &self,
        cx: &Context<'_>,
        on: &dyn Discretization,
        loaded: &[bool],
        finished: &Carried,
    ) -> Result<f64, JobError> {
        let Carried {
            density, displacement, ..
        } = finished;
        let mut stress = try_vec(0.0, density.len())?;
        on.von_mises(cx, displacement, &mut stress)?;
        let level = shown_from(density);
        let there = |node: &usize| !self.spared[*node] && (loaded[*node] || density[*node] >= level);
        Ok(largest((0..stress.len()).filter(there).map(|node| stress[node])))
    }
}

/// What [`Optimization::evaluate`] says of the stress under each load
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stress {
    Nothing,
    Mean,
    MeanAndFinished,
}

/// What the stress under each load needs, kept from one design to the next
pub struct Stressed {
    counted: Counted,
    /// With any of the loads
    loaded: Vec<bool>,
    /// One per load
    adjoints: Vec<Adjoint>,
}

impl Stressed {
    /// The mean under the load `number` with the derivative of its logarithm with respect to the density of each cell, and the
    /// iterations of the solver. The rest is as for [`Adjoint::back_to_cells`].
    pub fn mean(
        &mut self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        densities: &Densities<'_>,
        number: usize,
        u: &[f64],
    ) -> Result<((f64, Vec<f64>), usize), JobError> {
        let (mut pull, mut change) = (try_vec(0.0, u.len())?, try_vec(0.0, on.nodes())?);
        let StressMean { mean, .. } = self.counted.mean(cx, on, u, &mut pull, &mut change)?;
        let (change, iterations) = self.adjoints[number].back_to_cells(cx, on, densities, u, &pull, change)?;
        Ok(((mean, change), iterations))
    }
}

impl Optimization {
    pub(super) fn prepare_stress(&mut self) -> Result<(), JobError> {
        if self.directions.is_some() {
            return Err(JobError::BadInput(
                "the stress cannot be evaluated with forces of uncertain direction".into(),
            ));
        }
        if self.stressed.is_none() {
            let adjoints = (0..self.loads()).map(|_| Adjoint::new(self.on.nodes()));
            self.stressed = Some(Stressed {
                counted: Counted::new(&self.spared, &self.zones, &*self.on)?,
                loaded: self.loaded_by_any()?,
                adjoints: adjoints.collect::<Result<_, _>>()?,
            });
        }
        Ok(())
    }

    /// The highest stress of the finished part under each load, where that is carried. Comes after the analysis of the design, whose
    /// contacts still hold.
    pub(super) fn finished_stress(&mut self, cx: &Context<'_>) -> Result<Vec<Option<f64>>, JobError> {
        let level = shown_from(&self.physical);
        let mut all = vec![];
        for number in 0..self.loads() {
            let carried = self.carry_if_solved(cx, level, number)?;
            let highest = |of: &Stressed, part| of.counted.highest(cx, &*self.on, &of.loaded, part);
            let found = self.stressed.as_ref().zip(carried.as_ref());
            all.push(found.map(|(of, part)| highest(of, part)).transpose()?);
        }
        Ok(all)
    }
}
