//! The goal of a part that is as light as possible while no place in it moves farther, or has more stress, than allowed.

use super::weight::Weight;
use super::{APART, Carried, Optimization};
use crate::discretization::{Discretization, StressMean};
use crate::job::{Context, JobError, try_collect, try_vec};
use crate::pool::Pool;
use crate::problem::{Parameters, Problem, Zone};
use crate::vector::{change, largest, sum};

/// What may not be larger than a value anywhere in the part
#[derive(Clone, Copy)]
pub enum Limit {
    Displacement(f64),
    /// Of von Mises
    Stress(f64),
}

/// Start vectors of its own equations, and what it knows of the loads.
pub struct Lightest {
    pub limit: Limit,
    /// Whether the run has its [start](start).
    pub started: bool,
    /// Nodes with a load count as solid, as in the finished part.
    loaded: Vec<bool>,
    /// Nodes at which the stress does not count, and cells where it does; empty with a limit of the displacement
    spared: Vec<bool>,
    weights: Vec<f64>,
    /// The displacement if [`Largest::pull`] were the load.
    pub adjoint: Vec<f64>,
    pub filtered: Vec<f64>,
}

/// Less than this share of the highest value of its design tells nothing about a finished part: with a limited stress the
/// place of the highest one jumps, and the next iterations would take far too much material away.
const LEAST: f64 = 0.3;

/// So much of the way down, by its logarithm, [`State::finished`](super::State::finished) goes in one iteration.
const FALLS: f64 = 0.2;

/// Its factor while the finished part does not carry the load.
const RISES: f64 = 1.1;

/// The largest value has no derivative where it goes from one node to another. So the update takes the direction from a
/// power mean over the volume, which close to its end is nearly the largest value, and the size from the value itself.
pub struct Largest {
    /// Length of the displacement at the node that moves farthest, or the highest stress of the design
    pub value: f64,
    /// What [`State::finished`](super::State::finished) refers to: the same value, or the mean of the stress, as the place of
    /// the highest one jumps from one iteration to the next
    pub steady: f64,
    /// Derivative of the logarithm of the mean with respect to the displacement; for the displacement of
    /// (∫ ρ³ |u|¹⁶)^(1/16)
    pub pull: Vec<f64>,
}

/// How much of the stress counts close to supports and loads. With none of it the run could take the material there away.
const SPARED: f64 = 0.6;

/// The density of an even start is at least this.
const THINNEST: f64 = 0.1;

impl Limit {
    pub fn most(self) -> f64 {
        match self {
            Self::Displacement(most) | Self::Stress(most) => most,
        }
    }
}

impl Lightest {
    /// `None` without a limit of the displacement or the stress.
    pub fn new(
        problem: &Problem,
        parameters: &Parameters,
        on: &dyn Discretization,
        started: bool,
    ) -> Result<Option<Self>, JobError> {
        let bad = |why: &str| Err(JobError::BadInput(why.into()));
        let limit = match (parameters.most_displacement, parameters.most_stress) {
            (None, None) => return Ok(None),
            (Some(most), None) => Limit::Displacement(most),
            (None, Some(most)) => Limit::Stress(most),
            (Some(_), Some(_)) => return bad("either the displacement or the stress can be limited, not both"),
        };
        if !problem.output.is_empty() {
            return bad("a mechanism has to move: neither its displacement nor its stress can be limited");
        }
        if !problem.turning.is_empty() {
            return bad("neither displacement nor stress can be limited with forces of uncertain direction");
        }
        if parameters.volume_fraction != 1.0 {
            return bad("a part as light as possible finds its volume itself: its volume fraction has to be 1");
        }
        let nodes = problem.fixed.len() / 3;
        if problem.load.len() > 3 * nodes {
            return bad("displacement and stress can be limited for one load only");
        }
        let (mut spared, mut weights) = (vec![], vec![]);
        if let Limit::Stress(_) = limit {
            spared = try_vec(false, nodes)?;
            for (to, from) in spared.iter_mut().zip(&problem.spared) {
                *to = *from;
            }
            let counting = on.cells_beside(&spared)?;
            let less = SPARED * SPARED;
            weights = try_collect(counting.iter().map(|counts| if *counts { 1.0 } else { less }))?;
            // Cells beside the part are void as well.
            let mut counting = counting.iter().zip(&problem.zones);
            if !counting.any(|(counts, zone)| *counts && *zone != Zone::Void) {
                return bad("no place is left whose stress counts: spare less around supports and loads");
            }
        }
        Ok(Some(Self {
            limit,
            started,
            spared,
            weights,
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

    /// The highest stress in the part, from that of each node
    pub fn highest(&self, density: &[f64], stress: &[f64]) -> f64 {
        let level = shown_from(density);
        let there = |node: &usize| !self.spared[*node] && (self.loaded[*node] || density[*node] >= level);
        largest((0..stress.len()).filter(there).map(|node| stress[node]))
    }

    /// Adds the derivative of the logarithm in [`Largest::pull`] with respect to the physical density at a fixed
    /// displacement `u` to `derivative`.
    pub fn largest(
        &self,
        cx: &Context<'_>,
        on: &dyn Discretization,
        density: &[f64],
        u: &[f64],
        derivative: &mut [f64],
    ) -> Result<Largest, JobError> {
        if let Limit::Displacement(_) = self.limit {
            return self.movement(cx.pool, on.volume_shares(), density, u, derivative);
        }
        let mut pull = try_vec(0.0, u.len())?;
        let found = on.stress_mean(cx, &self.weights, u, &mut pull, derivative)?;
        let StressMean {
            largest: value,
            mean: steady,
        } = found.unwrap_or(StressMean {
            largest: 0.0,
            mean: 0.0,
        });
        Ok(Largest { value, steady, pull })
    }

    /// Adds the derivative of the logarithm in [`Largest::pull`] with respect to the physical `density` at a fixed
    /// displacement `u` to `derivative`. `shares` are those of the volume.
    fn movement(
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
            return Ok(Largest {
                value,
                steady: value,
                pull,
            });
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
        Ok(Largest {
            value,
            steady: value,
            pull,
        })
    }
}

/// As `shownFrom` in `interface/protocol.ts`
pub fn shown_from(density: &[f64]) -> f64 {
    0.5f64.min(0.5 * largest(density.iter().copied()))
}

impl Optimization {
    /// Solves for the full part, which the design is until then, and gives the free cells the even density the run starts with.
    pub(super) fn start_light(&mut self, cx: &Context<'_>) -> Result<(), JobError> {
        self.find_physical(cx, self.state.beta)?;
        self.on.set_contact(&self.state.contact);
        self.on.set_density(cx, &self.physical)?;
        let load = Weight::on_design(self.weight.as_ref(), &self.load)?;
        self.on.solve(cx, &load, &mut self.displacement)?;
        let Some(lightest) = &mut self.lightest else {
            return Ok(());
        };
        let mut unused = try_vec(0.0, self.physical.len())?;
        let full = lightest.largest(cx, &*self.on, &self.physical, &self.displacement, &mut unused)?;
        let even = start(full.value, lightest.limit, self.weight.is_some(), &self.parameters)?;
        for (x, zone) in self.state.design.iter_mut().zip(&self.zones) {
            *x = if *zone == Zone::Free { even } else { *x };
        }
        lightest.started = true;
        Ok(())
    }

    /// The next [`State::finished`](super::State::finished), and how far the finished part moves, or its highest stress, where
    /// its design has `design`. A thin strut may be there in one iteration and be cut in the next. So the factor rises at once
    /// but falls slowly, or the part would lose and gain the strut for ever.
    pub(super) fn follow_finished(
        &mut self,
        cx: &Context<'_>,
        design: &Largest,
    ) -> Result<(f64, Option<f64>), JobError> {
        let before = self.state.finished;
        let level = shown_from(&self.physical);
        let Carried {
            density,
            displacement: u,
            ..
        } = match self.carry(cx, level, 0) {
            // Struts too thin to be part of it: more material until it carries the load
            Ok(None) | Err(JobError::NotConverged { .. }) => return Ok((RISES * before, None)),
            Ok(Some(carried)) => carried,
            Err(e) => return Err(e),
        };
        let Some(lightest) = &self.lightest else {
            return Ok((before, None));
        };
        let (has, least) = match lightest.limit {
            Limit::Displacement(_) => (lightest.farthest(self.on.volume_shares(), &density, &u), 0.0),
            Limit::Stress(_) => {
                let mut stress = try_vec(0.0, density.len())?;
                self.on.von_mises(cx, &u, &mut stress)?;
                (lightest.highest(&density, &stress), LEAST)
            }
        };
        if design.value == 0.0 {
            return Ok((before, Some(has)));
        }
        let now = (has / design.value).max(least).min(APART) * (design.value / design.steady);
        let falls = before * crate::math::pow(now / before, FALLS);
        Ok((if now > before { now } else { falls }, Some(has)))
    }
}

fn square(u: [f64; 3]) -> f64 {
    u.iter().map(|x| x * x).sum()
}

/// The density at which an even part moves about as far as allowed, if the full one moves as far as `full`.
/// With a weight the full part need not be the stiffest, so it is no reason to refuse.
/// The stress of an even part, as a [mean](crate::discretization::StressMean) counts it, falls less with its density. Without
/// some of its material a part may have less stress, as at an inner corner, so there is no reason to refuse either.
pub fn start(full: f64, limit: Limit, weighs: bool, parameters: &Parameters) -> Result<f64, JobError> {
    let most = match limit {
        Limit::Displacement(most) => most,
        Limit::Stress(most) => {
            let even = crate::math::pow(full / most, 1.0 / (parameters.penalty - 0.5));
            return Ok(even.clamp(THINNEST, 1.0));
        }
    };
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
    use crate::discretization::{CellKind, Grid, Mesh, number, place};
    use crate::job::CancelWord;
    use crate::problem::{Block, Condition, Material};

    /// Against differences of the mean, of the displacement as it is defined, beside a zone and on springs.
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
            most_stress: None,
            conservatism: None,
            bending_modes: false,
        };
        let stressed = Parameters {
            most_displacement: None,
            most_stress: Some(1.0),
            ..parameters
        };
        // A quarter of some cells, and nothing of the last one, is missing.
        let mut inside = vec![[1.0f32; 8]; 96];
        inside[95] = [0.0; 8];
        for (cell, shares) in inside.iter_mut().enumerate().skip(60).step_by(7) {
            shares[cell % 8] = 0.0;
            shares[(cell + 3) % 8] = 0.6;
        }
        let point = |node| place([9, 5, 4], node).map(|i| 0.5 * i as f64);
        let corners = |cell| {
            let [i, j, k] = place(grid.cells, cell);
            let base = [[0, 0], [1, 0], [1, 1], [0, 1]];
            [0, 1].map(|up| base.map(|[x, y]| number([9, 5, 4], [i + x, j + y, k + up]) as u32))
        };
        let mesh = Mesh {
            points: (0..180).map(point).collect(),
            kinds: vec![CellKind::Hexahedron; 96],
            nodes: (0..96).flat_map(corners).flatten().collect(),
        };
        let jobs = [
            Optimization::on_grid(&grid, problem.clone(), parameters, None),
            Optimization::on_grid(&grid, problem.clone(), stressed, None),
            Optimization::on_cut_grid(&grid, &inside, problem.clone(), stressed, None),
            Optimization::on_mesh(&mesh, problem, stressed, None),
        ];
        let start: Vec<f64> = (0..96).map(|i| 0.3 + 0.4 * (i * 31 % 17) as f64 / 16.0).collect();
        let direction: Vec<f64> = (0..96).map(|i| (i * 7919 % 101) as f64 / 101.0).collect();
        let at = |job: &mut Optimization, step: f64| {
            job.state.design = start.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
            let (found, change) = job.analyze(&cx, 4.0).unwrap().largest.unwrap();
            if job.parameters.most_stress.is_some() {
                assert!(found.steady < found.value);
                return (found.steady.ln(), change);
            }
            let mut mean = 0.0;
            for (node, u) in job.displacement.chunks(3).enumerate() {
                let loaded = job.load[3 * node..][..3].iter().any(|f| *f != 0.0);
                let weight = if loaded { 1.0 } else { job.physical[node].powi(3) };
                let size = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                mean += job.on.volume_shares()[node] * weight * size.powi(16);
            }
            (mean.ln() / 16.0, change)
        };
        for mut job in jobs.map(Result::unwrap) {
            let slope: f64 = at(&mut job, 0.0).1.iter().zip(&direction).map(|(a, b)| a * b).sum();
            let difference = (at(&mut job, 5e-4).0 - at(&mut job, -5e-4).0) / 1e-3;
            // The solver is less exact for the stress.
            let close = job.parameters.most_stress.map_or(1e-5, |_| 2e-5);
            assert!((slope / difference - 1.0).abs() < close, "{slope} {difference}");
        }
    }
}
