//! One update of the design, by the method that its goal and limits need.

use super::analysis::Analysis;
use super::asymptotes::{Curvature, Goal};
use super::lightest::{Followed, Largest};
use super::vibration::Swung;
use super::{FORMED, Optimization, State, asymptotes, criteria};
use crate::job::{Context, JobError, try_vec};
use crate::math::tanh;
use crate::problem::Parameters;
use crate::vector::{change, largest as largest_of};
use std::iter;

/// By so much the volume shrinks even with the highest stress at its limit. Otherwise a run would rest at the first design there, though
/// another one can do with less.
const SHRINKS: f64 = 0.99;
/// As much below the limit, so that the volume, which follows the root of the stress, stays as it is where the stress is at its limit.
const AIM: f64 = SHRINKS * SHRINKS;
/// The volume changes in one iteration at most by this share of itself…
const VOLUME_AT_ONCE: f64 = 0.05;
/// …and falls at most by this share of the full part: with much material left, struts that are needed later would vanish with the others.
const FALLS_AT_ONCE: f64 = 0.01;
/// While the finished part does not carry its loads and masses, its values are not known, and it grows by so much.
const GROWS_APART: f64 = 0.1;
/// The most by which the stress may rise or has to fall in one iteration, by its limit. The place of the highest one jumps, and a design that
/// had to follow it at once would never settle.
const AT_ONCE: f64 = 0.1;
/// The densities follow a design the more steeply, the larger β is. With a limited stress it changes by at most so much divided by β, or struts
/// would vanish at once.
const STEP: f64 = 0.4;

impl Optimization {
    /// The most by which a density may change in one iteration
    pub(super) fn move_limit(&self, beta: f64) -> f64 {
        let most = self.parameters.move_limit;
        match &self.lightest {
            Some(lightest) if !lightest.is_displacement_alone(self.loads()) => most.min(STEP / beta),
            _ => most,
        }
    }

    /// Whether the run may end after this `change` of the design
    pub(super) fn rests(&self, change: f64, beta: f64, finished: &Followed) -> bool {
        let Parameters {
            move_limit,
            tolerance,
            beta_max,
            ..
        } = self.parameters;
        let is_known = beta >= FORMED.min(beta_max) && finished.is_measured && finished.values.is_some();
        change * (move_limit / self.move_limit(beta)) <= tolerance && (self.lightest.is_none() || is_known)
    }

    /// Material that is no longer strained would go as well where a part has come `apart`. So its displacement then is the
    /// goal until it holds together again.
    pub(super) fn update(
        &mut self,
        cx: &Context<'_>,
        number: usize,
        beta: f64,
        analysis: &mut Analysis,
        apart: bool,
    ) -> Result<f64, JobError> {
        let move_limit = self.move_limit(beta);
        let Parameters { volume_fraction, .. } = self.parameters;
        let Analysis {
            compliances,
            volume,
            volume_change,
            movement,
            largest,
            swung,
            ..
        } = analysis;
        let loads = self.loads();
        let anew = beta != self.state.beta;
        let carries = self.state.finished.iter().all(|factor| *factor > 0.0);
        let State { design, asymptotes, .. } = &mut self.state;
        let scale = |values: &mut [f64], factor: f64| {
            change(cx.pool, [values], |_, [values]| {
                values.iter_mut().for_each(|x| *x *= factor);
            });
        };
        let by_criteria = !self.worst && self.weight.is_none() && swung.is_none();
        if !by_criteria && self.mechanism.is_none() && self.lightest.is_none() {
            // The optimality criteria can treat neither several goals nor more material that makes a part less stiff or swing more slowly, as it
            // may if that carries itself. The second limit is none.
            let none = try_vec(0.0, design.len())?;
            // Of the whole part, as a later version may compute another share of it.
            let whole = self.copies;
            compliances.iter_mut().for_each(|(_, change)| scale(change, whole));
            let of_loads = compliances.iter().map(|(value, change)| Goal {
                value: whole * value,
                change,
            });
            let goals: Vec<Goal> = match swung {
                Some(Swung { level, change, .. }) => vec![Goal { value: *level, change }],
                None => of_loads.collect(),
            };
            return asymptotes::Update {
                goals: &goals,
                limited: &[volume_change, &none],
                excess: &[*volume - volume_fraction, -1.0],
                zones: &self.zones,
                move_limit,
                iteration: number,
                curvature: Curvature::Fitted { anew },
            }
            .apply(cx.pool, design, asymptotes);
        }
        let (compliance, compliance_change) = &mut compliances[0];
        if let Some(lightest) = &self.lightest {
            let shares = largest.iter().zip(lightest.limits(loads));
            let shares: Vec<f64> = shares
                .map(|((Largest { value, .. }, _), limit)| value / limit.most())
                .collect();
            if let (Some(_), Some((_, swing)), Some((of_swing, of_loads))) =
                (lightest.of_swing, largest.last(), shares.split_last())
            {
                // A percent less is worth the same under each load and for the vibration. But what is stiffest against its own weight alone is
                // a lump beside the supports, which carries no mass well: that counts only as far as the weight comes close to a limit.
                if !compliance_change.is_empty() && self.load.iter().all(|f| *f == 0.0) {
                    scale(
                        compliance_change,
                        (largest_of(of_loads.iter().copied()) / of_swing).min(1.0),
                    );
                }
                let share = 1.0 / loads as f64;
                compliance_change.resize(swing.len(), 0.0);
                change(cx.pool, [compliance_change], |piece, [to]| {
                    to.iter_mut().zip(&swing[piece]).for_each(|(to, x)| *to += share * x);
                });
            }
            for ((_, value_change), share) in largest.iter_mut().zip(&shares) {
                scale(value_change, *share);
            }
            let mut limited: Vec<&[f64]> = vec![volume_change];
            limited.extend(largest.iter().map(|(_, change)| &change[..]));
            if !lightest.is_displacement_alone(loads) {
                // As stiff as possible for its volume, or struts with little stress would vanish that hold others in place. The
                // volume follows that value of the finished part that is the closest to its limit, or the farthest above.
                let shares = shares.iter().map(|share| share / AIM);
                let highest = largest_of(shares.clone());
                let least = (1.0 - VOLUME_AT_ONCE).max(1.0 - FALLS_AT_ONCE / *volume);
                let next = *volume
                    * match carries {
                        true => (SHRINKS * highest.sqrt()).clamp(least, 1.0 + VOLUME_AT_ONCE),
                        false => 1.0 + GROWS_APART,
                    };
                let above = |share: f64| AT_ONCE * tanh((share - 1.0) / AT_ONCE);
                let excess: Vec<f64> = iter::once(*volume - next.min(1.0)).chain(shares.map(above)).collect();
                return asymptotes::Update {
                    goals: &only(compliance_change),
                    limited: &limited,
                    excess: &excess,
                    zones: &self.zones,
                    move_limit,
                    iteration: number,
                    curvature: Curvature::Least,
                }
                .apply(cx.pool, design, asymptotes);
            }
            return asymptotes::Update {
                goals: &only(if apart { limited[1] } else { volume_change }),
                limited: &limited,
                excess: &[*volume - volume_fraction, shares[0] - 1.0],
                zones: &self.zones,
                move_limit,
                iteration: number,
                curvature: Curvature::Least,
            }
            .apply(cx.pool, design, asymptotes);
        }
        let (Some(mechanism), Some((_, movement_change))) = (&self.mechanism, movement) else {
            return Ok(criteria::Update {
                compliance: compliance_change,
                volume: volume_change,
                zones: &self.zones,
                excess: *volume - volume_fraction,
                move_limit,
            }
            .apply(cx.pool, design));
        };
        // What is computed may use its share of the limit.
        let most = mechanism.max_compliance / self.copies;
        // The update makes its goal small.
        scale(movement_change, -1.0);
        scale(compliance_change, 1.0 / most);
        asymptotes::Update {
            goals: &only(movement_change),
            limited: &[volume_change, compliance_change],
            excess: &[*volume - volume_fraction, *compliance / most - 1.0],
            zones: &self.zones,
            move_limit,
            iteration: number,
            curvature: Curvature::Least,
        }
        .apply(cx.pool, design, asymptotes)
    }
}

pub fn only(change: &[f64]) -> [Goal<'_>; 1] {
    [Goal { value: 1.0, change }]
}
