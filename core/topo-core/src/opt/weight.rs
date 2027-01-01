//! What an acceleration does to the part, its own weight above all: a force on each node that follows the density.

use crate::discretization::Discretization;
use crate::job::{JobError, room_for, try_collect, try_vec};
use crate::math::pow;
use crate::pool::Pool;
use crate::problem::Problem;
use crate::symmetry::of_load;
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
    /// One for each load, or a single one for all
    forces: Vec<[f64; 3]>,
    /// Of the density
    power: f64,
    /// Of the part around each node
    volumes: Vec<f64>,
    /// How much of them weighs in the design
    weighing: Vec<f64>,
}

/// A force per volume and how much volume it acts on at each node
pub type Acting<'a> = ([f64; 3], &'a [f64]);

impl Weight {
    /// `None` without a body force.
    pub fn new(problem: &Problem, penalty: f64, on: &dyn Discretization) -> Result<Option<Self>, JobError> {
        if !problem.weighs() {
            return Ok(None);
        }
        Ok(Some(Self {
            forces: try_collect(problem.body_force.iter().copied())?,
            power: f64::max(penalty / 2.0, 1.0),
            volumes: on.node_volumes()?,
            weighing: try_vec(0.0, on.nodes())?,
        }))
    }

    /// `physical` has the density of each node.
    pub fn follow(&mut self, pool: &Pool, physical: &[f64]) {
        let (volumes, power) = (&self.volumes, self.power);
        change(pool, [&mut self.weighing], |piece, [to]| {
            for (node, to) in piece.zip(to) {
                *to = volumes[node] * weighing(physical[node], power).0;
            }
        });
    }

    /// Beside the load `number`, on the design that [`Weight::follow`] was called for
    pub fn acting(&self, number: usize) -> Acting<'_> {
        self.on(number, &self.weighing)
    }

    /// The same on a finished part with these volumes around its nodes
    pub fn on<'a>(&self, number: usize, volumes: &'a [f64]) -> Acting<'a> {
        (*of_load(&self.forces, number), volumes)
    }

    /// That of each load on a finished part, or a single one for all
    pub fn all_on<'a>(&self, volumes: &'a [f64]) -> impl Iterator<Item = Acting<'a>> {
        self.forces.iter().map(move |force| (*force, volumes))
    }

    /// Adds `factor` times the derivative of the weight beside the load `number` with respect to the physical density, times the
    /// displacement `u`.
    pub fn add_change(&self, pool: &Pool, number: usize, factor: f64, physical: &[f64], u: &[f64], to: &mut [f64]) {
        let force = *of_load(&self.forces, number);
        if force == [0.0; 3] {
            return;
        }
        let u = u.as_chunks::<3>().0;
        change(pool, [to], |piece, [to]| {
            for (node, to) in piece.zip(to) {
                let along: f64 = (0..3).map(|c| force[c] * u[node][c]).sum();
                *to += factor * self.volumes[node] * weighing(physical[node], self.power).1 * along;
            }
        });
    }
}

/// Three values per node
pub fn forces((force, volumes): Acting<'_>) -> impl Iterator<Item = f64> + Clone {
    volumes.iter().flat_map(move |volume| force.map(|f| f * volume))
}

/// The `load`, three values per node, with the weight beside it
pub fn with<'a>(load: &'a [f64], weight: Option<Acting<'_>>) -> Result<Cow<'a, [f64]>, JobError> {
    let Some(weight) = weight.filter(|(force, _)| *force != [0.0; 3]) else {
        return Ok(Cow::Borrowed(load));
    };
    let mut both = room_for(load.len())?;
    both.extend(load.iter().zip(forces(weight)).map(|(a, b)| a + b));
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
