//! The best design of a run with a limit. Where struts are about as thin as the cells, single ones come and go until the end, and with them
//! the displacement or the stress. The last iteration may then be far off the limit by chance.

use super::lightest::{Lightest, Limit};
use super::vibration::value_of;
use super::{FORMED, Iteration, Optimization};
use crate::job::{JobError, try_collect};

/// The design that an iteration started with, with what it did
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub iteration: Iteration,
    /// As from [`Optimization::physical`]
    pub physical: Vec<f64>,
    /// Which contacts held in this iteration
    pub contact: Vec<bool>,
}

#[derive(Default)]
pub(super) struct Best {
    pub(super) kept: Option<Kept>,
    /// Whether it stands in for the design that the run has now
    is_shown: bool,
}

impl Lightest {
    fn is_met(&self, iteration: &Iteration) -> bool {
        self.limits(1).all(|limit| match limit {
            Limit::Displacement(most) => iteration.displacement.is_some_and(|value| value <= most),
            Limit::Stress(most) => iteration.stress.is_some_and(|value| value <= most),
            Limit::Swing(most) => iteration
                .finished_frequency
                .is_some_and(|value| value_of(value) <= most),
        })
    }
}

impl Optimization {
    /// From now on the run remembers the lightest design whose finished part meets all limits. One with
    /// a larger β replaces any with a smaller one: the less sharp a design is, the less its volume tells about that of the finished part.
    /// The run itself stays the same. `before` comes from [`Optimization::kept`] of the run that this one goes on from, with the same
    /// problem; if it does not meet the limits of this one, it is forgotten.
    pub fn keep_best(&mut self, before: Option<Kept>) -> Result<(), JobError> {
        let bad = |why: &str| Err(JobError::BadInput(why.into()));
        let Some(lightest) = &self.lightest else {
            return bad("only a run with a limited displacement, stress or frequency can keep its best design");
        };
        let contacts = self.search.as_ref().map_or(self.state.contact.len(), |s| s.holds.len());
        let fits = |kept: &Kept| {
            kept.physical.len() == self.on.nodes()
                // The filter of a free mesh goes a little below 0 and above 1.
                && kept.physical.iter().all(|x| x.is_finite())
                && kept.contact.len() == contacts
                && kept.iteration.number <= self.state.iterations
        };
        if !before.as_ref().is_none_or(fits) {
            return bad("the kept design does not fit this problem");
        }
        self.best = Some(Best {
            kept: before.filter(|kept| lightest.is_met(&kept.iteration)),
            is_shown: false,
        });
        Ok(())
    }

    /// The best design so far, which may be that of the last iteration
    pub fn kept(&self) -> Option<&Kept> {
        self.best.as_ref()?.kept.as_ref()
    }

    /// For the end of a run: until the next step [`Optimization::physical`], [`Optimization::contact`] and [`Optimization::solid`] are about
    /// the best design, if there is one. Returns its iteration unless that is the last one.
    pub fn show_kept(&mut self) -> Option<Iteration> {
        let best = self.best.as_mut()?;
        let iteration = best.kept.as_ref()?.iteration;
        // Also that of the last one: a run that was saved there and does no iteration has only the design after it.
        best.is_shown = true;
        (iteration.number != self.state.iterations).then_some(iteration)
    }

    pub(super) fn hide_kept(&mut self) {
        if let Some(best) = &mut self.best {
            best.is_shown = false;
        }
    }

    pub(super) fn shown(&self) -> Option<&Kept> {
        self.best.as_ref().filter(|best| best.is_shown)?.kept.as_ref()
    }

    /// At the end of an iteration, in which these contacts held
    pub(super) fn consider(&mut self, iteration: Iteration, contact: Vec<bool>) -> Result<(), JobError> {
        let (Some(best), Some(lightest)) = (&mut self.best, &self.lightest) else {
            return Ok(());
        };
        if iteration.beta < FORMED || !lightest.is_met(&iteration) {
            return Ok(());
        }
        let is_better = best.kept.as_ref().is_none_or(|kept| {
            let Iteration { beta, volume, .. } = kept.iteration;
            iteration.beta > beta || (iteration.beta == beta && iteration.volume <= volume)
        });
        if is_better {
            let physical = match best.kept.take() {
                Some(Kept { mut physical, .. }) => {
                    physical.copy_from_slice(&self.physical);
                    physical
                }
                None => try_collect(self.physical.iter().copied())?,
            };
            best.kept = Some(Kept {
                iteration,
                physical,
                contact,
            });
        }
        Ok(())
    }
}
