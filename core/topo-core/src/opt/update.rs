//! One update of the design, by the method that its goal and limits need.

use super::analysis::Analysis;
use super::asymptotes::{Curvature, Goal};
use super::lightest::{Largest, Limit};
use super::{Optimization, State, asymptotes, criteria};
use crate::job::{Context, JobError, try_vec};
use crate::problem::Parameters;
use crate::vector::change;

/// The volume changes in one iteration by this power of the stress, by its limit…
const FOLLOWS: f64 = 0.5;
/// …but at most by these factors.
const LESS: f64 = 0.97;
const MORE: f64 = 1.05;
/// The share of its limit that the stress aims at, as it varies a little from one iteration to the next
const AIM: f64 = 0.97;
/// How far above that an update takes it to be at most. The place of the highest stress jumps, and a design that had to follow
/// it at once would never settle; the volume brings the stress down.
const EXCESS: f64 = 0.005;

impl Optimization {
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
        let Parameters {
            volume_fraction,
            move_limit,
            ..
        } = self.parameters;
        let Analysis {
            compliances,
            volume,
            volume_change,
            movement,
            largest,
            ..
        } = analysis;
        let anew = beta != self.state.beta;
        let State { design, asymptotes, .. } = &mut self.state;
        let scale = |values: &mut [f64], factor: f64| {
            change(cx.pool, [values], |_, [values]| {
                values.iter_mut().for_each(|x| *x *= factor);
            });
        };
        if (self.worst || self.weight.is_some()) && self.mechanism.is_none() && self.lightest.is_none() {
            // The optimality criteria can treat neither several goals nor more material that makes a part less stiff, as it may if
            // that carries itself. The second limit is none.
            let none = try_vec(0.0, design.len())?;
            // Of the whole part, as a later version may compute another share of it.
            let whole = self.copies;
            compliances.iter_mut().for_each(|(_, change)| scale(change, whole));
            let goals: Vec<Goal> = compliances
                .iter()
                .map(|(value, change)| Goal {
                    value: whole * value,
                    change,
                })
                .collect();
            return asymptotes::Update {
                goals: &goals,
                limited: [volume_change, &none],
                excess: [*volume - volume_fraction, -1.0],
                zones: &self.zones,
                move_limit,
                iteration: number,
                curvature: Curvature::Fitted { anew },
            }
            .apply(cx.pool, design, asymptotes);
        }
        let (compliance, compliance_change) = &mut compliances[0];
        if let (Some(lightest), Some((Largest { value, .. }, value_change))) = (&self.lightest, largest) {
            let share = *value / lightest.limit.most();
            scale(value_change, share);
            if let Limit::Stress(_) = lightest.limit {
                // As stiff as possible for its volume, or struts with little stress would vanish that hold others in place. The
                // volume follows the stress of the finished part.
                let follows = crate::math::pow(share, FOLLOWS).clamp(LESS, MORE);
                return asymptotes::Update {
                    goals: &only(compliance_change),
                    limited: [volume_change, value_change],
                    excess: [*volume - (*volume * follows).min(1.0), (share - AIM).min(EXCESS)],
                    zones: &self.zones,
                    move_limit,
                    iteration: number,
                    curvature: Curvature::Least,
                }
                .apply(cx.pool, design, asymptotes);
            }
            return asymptotes::Update {
                goals: &only(if apart { value_change } else { volume_change }),
                limited: [volume_change, value_change],
                excess: [*volume - volume_fraction, share - 1.0],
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
            limited: [volume_change, compliance_change],
            excess: [*volume - volume_fraction, *compliance / most - 1.0],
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
