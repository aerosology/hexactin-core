//! The stress of a design, as a mean with its derivative, and that of its finished part, as the highest value.

use super::adjoint::{Adjoint, Densities};
use super::lightest::shown_from;
use super::{Carried, MOST_IN_VOID, Optimization, loaded_by_any, weight};
use crate::discretization::{Discretization, StressMean};
use crate::job::{Context, JobError, try_collect, try_vec};
use crate::problem::Zone;
use crate::vector::largest;
use std::mem::swap;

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

    /// The highest one in a finished part, which is solid from `level` on. Nodes with a load count as solid.
    pub fn highest(
        &self,
        cx: &Context<'_>,
        on: &dyn Discretization,
        loaded: &[bool],
        finished: &Carried,
        level: f64,
    ) -> Result<f64, JobError> {
        let Carried {
            density, displacement, ..
        } = finished;
        let mut stress = try_vec(0.0, density.len())?;
        on.von_mises(cx, displacement, &mut stress)?;
        let there = |node: &usize| !self.spared[*node] && (loaded[*node] || density[*node] >= level);
        Ok(largest((0..stress.len()).filter(there).map(|node| stress[node])))
    }
}

/// What [`Optimization::evaluate`] says of the stress under each load
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stress {
    Nothing,
    /// Of the design; [`Optimization::finished_stress`] then has that of the finished part
    Mean,
}

/// What the stress under each load needs, kept from one design to the next
pub struct Stressed {
    counted: Counted,
    /// With any of the loads
    loaded: Vec<bool>,
    /// One per load
    adjoints: Vec<Adjoint>,
    /// As in [`State`](super::State), for the design evaluated last
    pub contact: Vec<bool>,
}

impl Stressed {
    /// The mean under the load of `densities` with the derivative of its logarithm with respect to the density of each cell, and the
    /// iterations of the solver. The rest is as for [`Adjoint::back_to_cells`].
    pub fn mean(
        &mut self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        densities: &Densities<'_>,
        u: &[f64],
    ) -> Result<((f64, Vec<f64>), usize), JobError> {
        let (mut pull, mut change) = (try_vec(0.0, u.len())?, try_vec(0.0, on.nodes())?);
        let StressMean { mean, .. } = self.counted.mean(cx, on, u, &mut pull, &mut change)?;
        let (change, iterations) = self.adjoints[densities.load].back_to_cells(cx, on, densities, u, &pull, change)?;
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
            let adjoints = (0..self.loads()).map(|_| Adjoint::new(self.on.nodes(), self.parameters.solver_tolerance()));
            self.stressed = Some(Stressed {
                counted: Counted::new(&self.spared, &self.zones, &*self.on)?,
                loaded: loaded_by_any(&self.load, self.on.nodes())?,
                adjoints: adjoints.collect::<Result<_, _>>()?,
                contact: vec![],
            });
        }
        Ok(())
    }

    /// The highest stress under each load in the finished part of the design that was evaluated last, with its stress; `None` where the
    /// part does not carry the load. Contacts hold as in that evaluation.
    pub fn finished_stress(&mut self, cx: &Context<'_>) -> Result<Vec<Option<f64>>, JobError> {
        let Some(mut stressed) = self.stressed.take() else {
            return Err(JobError::BadInput("no design was evaluated with its stress".into()));
        };
        swap(&mut self.state.contact, &mut stressed.contact);
        let Stressed { counted, loaded, .. } = &stressed;
        let level = shown_from(&self.physical);
        let found = (0..self.loads()).map(|number| match self.carry_if_solved(cx, level, number)? {
            Some(part) => self.highest_stress(cx, counted, loaded, &part, level, number),
            None => Ok(None),
        });
        let found = found.collect();
        swap(&mut self.state.contact, &mut stressed.contact);
        self.stressed = Some(stressed);
        found
    }

    /// In the finished `part` under the load `number`, `None` where that is not carried by material. `loaded`: nodes with any load
    pub(super) fn highest_stress(
        &self,
        cx: &Context<'_>,
        counted: &Counted,
        loaded: &[bool],
        part: &Carried,
        level: f64,
        number: usize,
    ) -> Result<Option<f64>, JobError> {
        if !self.has_material(counted, part, level, number)? {
            return Ok(None);
        }
        counted.highest(cx, &*self.on, loaded, part, level).map(Some)
    }

    /// Whether material of the design carries the load. What is solid under the loads only because they have to act on something may be
    /// held by a support or a spring right there, without any part. So every body the load acts on needs material whose stress counts.
    /// Material whose stress does not count will do as well if it reaches the nodes where the load acts: otherwise it may just stand
    /// beside what a spring holds.
    fn has_material(&self, counted: &Counted, part: &Carried, level: f64, number: usize) -> Result<bool, JobError> {
        let is_void = try_collect(self.physical.iter().map(|rho| *rho <= level))?;
        let size = part.displacement.len();
        let on_faces = &self.load[size * number..][..size];
        let weight = self.weight_on(number, part.weighing.as_deref());
        let weighs = weight.as_ref().is_some_and(|(force, _)| *force != [0.0; 3]);
        let load = weight::with(on_faces, weight)?;
        let work = |node: usize| -> f64 {
            let at = 3 * node..3 * node + 3;
            let both = load[at.clone()].iter().zip(&part.displacement[at]);
            both.map(|(f, u)| f * u).sum()
        };
        let all: f64 = (0..is_void.len()).map(work).sum();
        // Either only a weight acts and nothing has one, or nothing acts where the part can move, which a natural frequency allows.
        if all <= 0.0 {
            return Ok(!weighs);
        }
        let in_every_body = |material: &dyn Fn(usize) -> bool| -> Result<bool, JobError> {
            let joined = self.on.around_bodies(&part.density, level, material)?;
            let without: f64 = (0..joined.len()).filter(|node| !joined[*node]).map(work).sum();
            Ok(without <= MOST_IN_VOID * all)
        };
        if in_every_body(&|node| !is_void[node] && !counted.spared[node])? {
            return Ok(true);
        }
        let filled = self.on.cells_beside(&is_void)?;
        let apart = self.on.nodes_inside(&|cell| !filled[cell])?;
        let mut acts_on = (0..apart.len()).filter(|node| on_faces[3 * node..][..3].iter().any(|f| *f != 0.0));
        let reached = acts_on.clone().next().is_none() || acts_on.any(|node| !apart[node]);
        Ok(reached && in_every_body(&|node| !is_void[node])?)
    }
}
