//! The goal of a part that is as light as possible while no place in it moves farther than allowed.

use crate::job::{JobError, try_vec};
use crate::pool::Pool;
use crate::problem::{Parameters, Problem};
use crate::vector::{change, largest, sum};

/// Start vectors of its own equations, and what it knows of the loads.
pub struct Lightest {
    /// The displacement allowed
    pub most: f64,
    /// Whether the run has its [start](start).
    pub started: bool,
    /// Nodes with a load count as solid, as in the finished part.
    loaded: Vec<bool>,
    /// The displacement if [`Largest::pull`] were the load.
    pub adjoint: Vec<f64>,
    pub filtered: Vec<f64>,
}

/// The largest value has no derivative where it goes from one node to another. So the update takes the direction from a
/// power mean over the volume, which close to its end is nearly the largest value, and the size from the value itself.
pub struct Largest {
    /// Length of the displacement at the node that moves farthest
    pub value: f64,
    /// Derivative of ln (∫ ρ³ |u|¹⁶)^(1/16) with respect to the displacement
    pub pull: Vec<f64>,
}

/// The density of an even start is at least this.
const THINNEST: f64 = 0.1;

impl Lightest {
    /// `None` without a limit of the displacement.
    pub fn new(problem: &Problem, parameters: &Parameters, started: bool) -> Result<Option<Self>, JobError> {
        let Some(most) = parameters.most_displacement else {
            return Ok(None);
        };
        let bad = |why: &str| Err(JobError::BadInput(why.into()));
        if !problem.output.is_empty() {
            return bad("a mechanism has to move: its displacement cannot be limited");
        }
        if !problem.turning.is_empty() {
            return bad("the displacement cannot be limited with forces of uncertain direction");
        }
        if parameters.volume_fraction != 1.0 {
            return bad("a part as light as possible finds its volume itself: its volume fraction has to be 1");
        }
        let nodes = problem.fixed.len() / 3;
        if problem.load.len() > 3 * nodes {
            return bad("the displacement can be limited for one load only");
        }
        Ok(Some(Self {
            most,
            started,
            loaded: super::loaded(&problem.load),
            adjoint: try_vec(0.0, 3 * nodes)?,
            filtered: try_vec(0.0, nodes)?,
        }))
    }

    /// The largest displacement in the part
    pub fn farthest(&self, shares: &[f64], density: &[f64], u: &[f64]) -> f64 {
        let level = shown_from(density);
        let there = |node: usize| shares[node] > 0.0 && (self.loaded[node] || density[node] >= level);
        let u = u.as_chunks::<3>().0.iter().enumerate();
        largest(u.filter(|(node, _)| there(*node)).map(|(_, u)| square(*u))).sqrt()
    }

    /// Adds the derivative of the logarithm in [`Largest::pull`] with respect to the physical `density` at a fixed
    /// displacement `u` to `derivative`. `shares` are those of the volume.
    pub fn largest(
        &self,
        pool: &Pool,
        shares: &[f64],
        density: &[f64],
        u: &[f64],
        derivative: &mut [f64],
    ) -> Result<Largest, JobError> {
        let value = self.farthest(shares, density, u);
        let farthest = value * value;
        let u = u.as_chunks::<3>().0;
        let square = |node: usize| square(u[node]);
        let mut pull = try_vec(0.0, 3 * u.len())?;
        if !(farthest > 0.0 && farthest < f64::INFINITY) {
            let value = farthest.sqrt();
            return Ok(Largest { value, pull });
        }
        let weight = |node: usize| match self.loaded[node] {
            true => 1.0,
            false => density[node] * density[node] * density[node],
        };
        // (|u| / largest) to the power of 14
        let power = |node: usize| {
            let r = square(node) / farthest;
            r * (r * r) * (r * r) * (r * r)
        };
        let all = sum(pool, u.len(), |piece| {
            piece
                .map(|n| shares[n] * weight(n) * power(n) * square(n) / farthest)
                .sum()
        });
        let (pulls, _) = pull.as_chunks_mut::<3>();
        change(pool, [pulls], |piece, [pull]| {
            for (node, pull) in piece.zip(pull) {
                let factor = shares[node] * weight(node) * power(node) / (all * farthest);
                *pull = u[node].map(|x| factor * x);
            }
        });
        change(pool, [derivative], |piece, [derivative]| {
            for (node, to) in piece.zip(derivative).filter(|(node, _)| !self.loaded[*node]) {
                let slope = 3.0 * density[node] * density[node];
                *to += shares[node] * slope * power(node) * square(node) / (farthest * 16.0 * all);
            }
        });
        Ok(Largest { value, pull })
    }
}

/// As `shownFrom` in `interface/protocol.ts`
pub fn shown_from(density: &[f64]) -> f64 {
    0.5f64.min(0.5 * largest(density.iter().copied()))
}

fn square(u: [f64; 3]) -> f64 {
    u.iter().map(|x| x * x).sum()
}

/// The density at which an even part moves about as far as allowed, if the full one moves as far as `full`.
/// With a weight the full part need not be the stiffest, so it is no reason to refuse.
pub fn start(full: f64, most: f64, weighs: bool, parameters: &Parameters) -> Result<f64, JobError> {
    let share = full / most;
    if weighs && share > 1.0 {
        return Ok(1.0);
    }
    if share.is_nan() || share > 1.0 {
        return Err(JobError::BadInput(format!(
            "even the full part moves {:.3} times as far as allowed: allow more displacement, or add supports",
            share
        )));
    }
    let even = crate::math::pow(share, 1.0 / parameters.penalty);
    Ok(even.max(THINNEST))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discretization::Grid;
    use crate::job::{CancelWord, Context};
    use crate::opt::Optimization;
    use crate::problem::{Block, Condition, Material, Zone};

    /// Against differences of the mean as it is defined, beside a zone and on springs.
    #[test]
    fn the_derivatives_of_the_mean_hold() {
        let pool = Pool::new();
        let cancel = CancelWord::new();
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let grid = Grid {
            cells: [8, 4, 3],
            size: [0.5; 3],
            origin: [0.0; 3],
        };
        let block = |min, max| vec![Block { min, max }];
        let conditions = [
            Condition::Spring {
                blocks: block([0.0; 3], [0.0, 2.0, 1.5]),
                stiffness: [30.0; 3],
            },
            Condition::Load {
                blocks: block([4.0, 0.0, 0.0], [4.0, 1.0, 1.5]),
                traction: [0.2, -1.0, 0.0],
            },
            Condition::Zone {
                blocks: block([1.0, 0.5, 0.0], [2.0, 1.5, 1.5]),
                zone: Zone::Void,
            },
        ];
        let material = Material {
            young: 100.0,
            poisson: 0.25,
        };
        let mut problem = grid.problem(material, &conditions).unwrap();
        problem.body_force = [0.1, -0.3, 0.0];
        let parameters = Parameters {
            volume_fraction: 1.0,
            penalty: 2.5,
            epsilon: 1e-6,
            filter_radius: 0.5,
            move_limit: 0.02,
            beta_interval: 50,
            beta_max: 128.0,
            max_iterations: 10,
            tolerance: 1e-5,
            most_compliance: None,
            most_displacement: Some(1.0),
            conservatism: None,
            bending_modes: false,
        };
        let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        let start: Vec<f64> = (0..96).map(|i| 0.3 + 0.4 * (i * 31 % 17) as f64 / 16.0).collect();
        let direction: Vec<f64> = (0..96).map(|i| (i * 7919 % 101) as f64 / 101.0).collect();
        let mut at = |step: f64| {
            job.state.design = start.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
            let (_, change) = job.analyze(&cx, 4.0).unwrap().largest.unwrap();
            let mut mean = 0.0;
            for (node, u) in job.displacement.chunks(3).enumerate() {
                let loaded = job.load[3 * node..][..3].iter().any(|f| *f != 0.0);
                let weight = if loaded { 1.0 } else { job.physical[node].powi(3) };
                let size = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                mean += job.on.volume_shares()[node] * weight * size.powi(16);
            }
            (mean.ln() / 16.0, change)
        };
        let slope: f64 = at(0.0).1.iter().zip(&direction).map(|(a, b)| a * b).sum();
        let difference = (at(5e-4).0 - at(-5e-4).0) / 1e-3;
        assert!((slope / difference - 1.0).abs() < 1e-5, "{slope} {difference}");
    }
}
