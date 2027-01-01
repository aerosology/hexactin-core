//! The best design of a run with a limit. Where struts are about as thin as the cells, single ones come and go until the end, and with them
//! the displacement or the stress. The last iteration may then be far off the limit by chance.

use super::lightest::Limit;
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
    kept: Option<Kept>,
    /// Whether it stands in for the design of the last iteration
    is_shown: bool,
}

impl Limit {
    fn is_met(self, iteration: &Iteration) -> bool {
        let value = match self {
            Self::Displacement(_) => iteration.displacement,
            Self::Stress(_) => iteration.stress,
        };
        value.is_some_and(|value| value <= self.most())
    }
}

impl Optimization {
    /// From now on the run remembers the lightest design whose finished part meets the limit of the displacement or the stress. One with
    /// a larger β replaces any with a smaller one: the less sharp a design is, the less its volume tells about that of the finished part.
    /// The run itself stays the same. `before` comes from [`Optimization::kept`] of the run that this one goes on from, with the same
    /// problem; if it does not meet the limit of this one, it is forgotten.
    pub fn keep_best(&mut self, before: Option<Kept>) -> Result<(), JobError> {
        let bad = |why: &str| Err(JobError::BadInput(why.into()));
        let Some(lightest) = &self.lightest else {
            return bad("only a run with a limited displacement or stress can keep its best design");
        };
        let contacts = self.search.as_ref().map_or(self.state.contact.len(), |s| s.holds.len());
        let fits = |kept: &Kept| {
            kept.physical.len() == self.on.nodes()
                && kept.physical.iter().all(|x| (0.0..=1.0).contains(x))
                && kept.contact.len() == contacts
                && kept.iteration.number <= self.state.iterations
        };
        if !before.as_ref().is_none_or(fits) {
            return bad("the kept design does not fit this problem");
        }
        self.best = Some(Best {
            kept: before.filter(|kept| lightest.limit.is_met(&kept.iteration)),
            is_shown: false,
        });
        Ok(())
    }

    /// The best design so far, which may be that of the last iteration
    pub fn kept(&self) -> Option<&Kept> {
        self.best.as_ref()?.kept.as_ref()
    }

    /// For the end of a run: until the next step [`Optimization::physical`], [`Optimization::contact`] and [`Optimization::solid`] are about
    /// the best design. Returns its iteration, or `None` if that is the last one or no design meets the limit.
    pub fn show_kept(&mut self) -> Option<Iteration> {
        let last = self.state.iterations;
        let best = self.best.as_mut()?;
        let iteration = best.kept.as_ref()?.iteration;
        best.is_shown = iteration.number != last;
        best.is_shown.then_some(iteration)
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
        if iteration.beta < FORMED || !lightest.limit.is_met(&iteration) {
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
