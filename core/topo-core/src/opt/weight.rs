//! What an acceleration does to the part, its own weight above all: a force on each node that follows the density.

use crate::discretization::Discretization;
use crate::job::{JobError, room_for, try_vec};
use crate::math::pow;
use crate::pool::Pool;
use crate::problem::Problem;
use crate::vector::change;
use std::borrow::Cow;

/// The share of its weight that a cell of this density has, and the derivative. A member with nothing to carry but itself
/// is strained by (its weight)² / (its stiffness ρᵖ). With the power p / 2 that does not grow while the member fades, so
/// the optimization can take it out; with the density itself it would grow without end.
fn weighing(density: f64, power: f64) -> (f64, f64) {
    if density <= 0.0 {
        return (0.0, 0.0);
    }
    let slope = if power == 1.5 {
        density.sqrt()
    } else {
        pow(density, power - 1.0)
    };
    (density * slope, power * slope)
}

pub struct Weight {
    force: [f64; 3],
    /// Of the density
    power: f64,
    /// Of the part around each node
    volumes: Vec<f64>,
    acting: Vec<f64>,
}

impl Weight {
    /// `None` without a body force.
    pub fn new(problem: &Problem, penalty: f64, on: &dyn Discretization) -> Result<Option<Self>, JobError> {
        if problem.body_force == [0.0; 3] {
            return Ok(None);
        }
        Ok(Some(Self {
            force: problem.body_force,
            power: f64::max(penalty / 2.0, 1.0),
            volumes: on.node_volumes()?,
            acting: try_vec(0.0, 3 * on.nodes())?,
        }))
    }

    /// `physical` has the density of each node.
    pub fn follow(&mut self, pool: &Pool, physical: &[f64]) {
        let Self {
            force,
            power,
            ref volumes,
            ..
        } = *self;
        change(pool, [self.acting.as_chunks_mut::<3>().0], |piece, [acting]| {
            for (node, acting) in piece.zip(acting) {
                let weighs = volumes[node] * weighing(physical[node], power).0;
                *acting = force.map(|f| f * weighs);
            }
        });
    }

    /// On the design that [`Weight::follow`] was called for, three values per node
    pub fn acting(&self) -> &[f64] {
        &self.acting
    }

    /// Adds `factor` times the derivative of the weight with respect to the physical density, times the displacement `u`.
    pub fn add_change(&self, pool: &Pool, factor: f64, physical: &[f64], u: &[f64], to: &mut [f64]) {
        let u = u.as_chunks::<3>().0;
        change(pool, [to], |piece, [to]| {
            for (node, to) in piece.zip(to) {
                let along: f64 = (0..3).map(|c| self.force[c] * u[node][c]).sum();
                *to += factor * self.volumes[node] * weighing(physical[node], self.power).1 * along;
            }
        });
    }

    /// Of the design with each of the `load`s
    pub fn on_design<'a>(weight: Option<&Self>, load: &'a [f64]) -> Result<Cow<'a, [f64]>, JobError> {
        with(load, weight.map(Self::acting))
    }

    /// On a finished part with these volumes around its nodes
    pub fn of_solid(&self, volumes: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut acting = room_for(3 * volumes.len())?;
        acting.extend(volumes.iter().flat_map(|volume| self.force.map(|f| f * volume)));
        Ok(acting)
    }
}

/// Three values per node each
pub fn with<'a>(load: &'a [f64], weight: Option<&[f64]>) -> Result<Cow<'a, [f64]>, JobError> {
    let Some(weight) = weight else {
        return Ok(Cow::Borrowed(load));
    };
    let mut both = room_for(load.len())?;
    both.extend(load.iter().zip(weight).map(|(a, b)| a + b));
    Ok(Cow::Owned(both))
}

#[cfg(test)]
mod tests {
    use super::weighing;

    #[test]
    fn a_member_that_carries_only_itself_is_not_strained_more_while_it_fades() {
        for penalty in [2.0, 2.5, 3.0, 4.0] {
            let strained = |rho: f64| weighing(rho, penalty / 2.0).0.powi(2) / rho.powf(penalty);
            for density in [0.9, 0.5, 0.1, 1e-3] {
                assert!(strained(density) < 1.0 + 1e-12, "{penalty} {density}");
            }
        }
    }
}
