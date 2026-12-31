//! One update of the design, by the method that its goal and limits need.

use super::lightest::Largest;
use super::{Analysis, Optimization, State, asymptotes, criteria};
use crate::job::{Context, JobError, try_vec};
use crate::problem::Parameters;
use crate::vector::change;

impl Optimization {
    /// Material that is no longer strained would go as well where a part has come `apart`. So its displacement then is the
    /// goal until it holds together again.
    pub(super) fn update(
        &mut self,
        cx: &Context<'_>,
        number: usize,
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
        let (compliance, compliance_change) = &mut compliances[0];
        let State { design, asymptotes, .. } = &mut self.state;
        let scale = |values: &mut [f64], factor: f64| {
            change(cx.pool, [values], |_, [values]| {
                values.iter_mut().for_each(|x| *x *= factor);
            });
        };
        if let (Some(lightest), Some((Largest { value, .. }, value_change))) = (&self.lightest, largest) {
            let share = *value / lightest.most;
            scale(value_change, share);
            return asymptotes::Update {
                goal: if apart { value_change } else { volume_change },
                limited: [volume_change, value_change],
                excess: [*volume - volume_fraction, share - 1.0],
                zones: &self.zones,
                move_limit,
                iteration: number,
            }
            .apply(cx.pool, design, asymptotes);
        }
        if self.weight.is_some() && self.mechanism.is_none() {
            // More material may make a part that carries itself less stiff, which the optimality criteria cannot treat. The
            // second limit is none.
            let none = try_vec(0.0, design.len())?;
            return asymptotes::Update {
                goal: compliance_change,
                limited: [volume_change, &none],
                excess: [*volume - volume_fraction, -1.0],
                zones: &self.zones,
                move_limit,
                iteration: number,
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
        let most = mechanism.most_compliance / self.copies;
        // The update makes its goal small.
        scale(movement_change, -1.0);
        scale(compliance_change, 1.0 / most);
        asymptotes::Update {
            goal: movement_change,
            limited: [volume_change, compliance_change],
            excess: [*volume - volume_fraction, *compliance / most - 1.0],
            zones: &self.zones,
            move_limit,
            iteration: number,
        }
        .apply(cx.pool, design, asymptotes)
    }
}
