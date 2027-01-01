//! The analysis of designs for an optimizer outside.

use super::{Optimization, Stress};
use crate::job::{Context, JobError};
use crate::problem::Zone;
use crate::symmetry::average;

/// What [`Optimization::evaluate`] returns, of the whole part.
pub struct Evaluation {
    /// For each load, with its derivative with respect to the density of each cell of the design
    pub compliances: Vec<(f64, Vec<f64>)>,
    /// The mean stress under each load, as in [`StressMean`](crate::discretization::StressMean), with its derivative as above; empty
    /// unless asked for
    pub stresses: Vec<(f64, Vec<f64>)>,
    /// The highest stress of the finished part under each load, `None` where that does not carry it; empty unless asked for
    pub highest: Vec<Option<f64>>,
    /// Share of the part that is filled
    pub volume: f64,
    pub volume_change: Vec<f64>,
    pub solver_iterations: usize,
}

impl Optimization {
    /// For an optimizer outside: what each load does to a part with this `design` and how that changes with it. Zones
    /// keep their density, whatever `design` has there. Which contacts hold is found for the first design; from then on
    /// each one sets them for the next, as in an optimization. A mechanism is refused, and the stress where the direction of a
    /// force is uncertain.
    pub fn evaluate(
        &mut self,
        cx: &Context<'_>,
        design: Vec<f64>,
        beta: f64,
        stress: Stress,
    ) -> Result<Evaluation, JobError> {
        if self.mechanism.is_some() {
            return Err(JobError::BadInput("a mechanism cannot be evaluated".into()));
        }
        if self.lightest.is_some() {
            return Err(JobError::BadInput(
                "an evaluation has no goal, so no limit of the displacement".into(),
            ));
        }
        if design.len() != self.zones.len() || !design.iter().all(|x| (0.0..=1.0).contains(x)) {
            return Err(JobError::BadInput(
                "a design needs a density from 0 to 1 for each cell that is computed".into(),
            ));
        }
        if !(beta.is_finite() && beta >= 1.0) {
            return Err(JobError::BadInput(format!("β must be at least 1, not {beta}")));
        }
        if stress != Stress::Nothing {
            self.prepare_stress()?;
        }
        self.placed = None;
        self.state.design = design;
        self.state.beta = beta;
        for (x, zone) in self.state.design.iter_mut().zip(&self.zones) {
            match zone {
                Zone::Free => {}
                Zone::Solid => *x = 1.0,
                Zone::Void => *x = 0.0,
            }
        }
        if self.search.is_some() {
            self.find_physical(cx, beta)?;
            self.find_contacts(cx, None)?;
        }
        let analysis = self.analyze(cx, beta, stress != Stress::Nothing)?;
        let highest = match stress {
            Stress::MeanAndFinished => self.finished_stress(cx)?,
            _ => vec![],
        };
        self.state.contact = analysis.contact;
        let finish = |mut derivative: Vec<f64>, factor: f64| -> Result<Vec<f64>, JobError> {
            if !self.orbits.is_empty() {
                average(&self.orbits, &mut derivative)?;
            }
            for (x, zone) in derivative.iter_mut().zip(&self.zones) {
                *x = if *zone == Zone::Free { factor * *x } else { 0.0 };
            }
            Ok(derivative)
        };
        let compliances = analysis
            .compliances
            .into_iter()
            .map(|(compliance, change)| Ok((self.copies * compliance, finish(change, self.copies)?)));
        // Each half of a symmetric part has the mean of the whole.
        let stresses = analysis
            .stresses
            .into_iter()
            .map(|(mean, change)| Ok((mean, finish(change, mean)?)));
        Ok(Evaluation {
            compliances: compliances.collect::<Result<_, JobError>>()?,
            stresses: stresses.collect::<Result<_, JobError>>()?,
            highest,
            volume: analysis.volume,
            volume_change: finish(analysis.volume_change, 1.0)?,
            solver_iterations: analysis.solver_iterations,
        })
    }
}
