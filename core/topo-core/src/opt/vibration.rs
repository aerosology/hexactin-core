//! How fast a design swings, as one value that an update can make small, and how fast its finished part does.
//!
//! Written from publications:
//! - the derivative of a natural frequency: R. T. Haftka, Z. Gürdal, "Elements of Structural Optimization", 3rd ed., Kluwer 1992 (section 7.3)
//! - less mass than stiffness where the density is low, or places that are nearly empty would swing by themselves: J. Du, N. Olhoff,
//!   "Topological design of freely vibrating continuum structures for maximum values of simple and multiple eigenfrequencies and frequency
//!   gaps", Struct. Multidiscip. Optim. 34 (2007), 91-110 (section 2.2)
//! - one value for several frequencies, which may be equal and change their order: the power mean, as for stresses in P. Duysinx, O. Sigmund,
//!   "New developments in handling stress constraints in optimal material distribution", AIAA-98-4906 (1998). A sum over equal ones
//!   does not depend on which of their movements stand for them, so it has a derivative where a single one has none.

use super::analysis::multiply;
use super::differentiate::Evaluated;
use super::lightest::Largest;
use super::{Optimization, Rough, loaded_by_any};
use crate::discretization::Discretization;
use crate::eigen::{Found, Known, Part, Search, smooth_of_all_kinds};
use crate::job::{Context, JobError, room_for, try_collect, try_vec};
use crate::masses::{Component, Masses};
use crate::pool::Pool;
use crate::problem::Swinging;
use crate::vector::change;

/// So many of the slowest count.
const COUNTED: usize = 4;
/// Of a movement, for the value and the derivative: they are off by about the square and by this. More where one counts less.
const EXACT: f64 = 0.001;
/// So often, in iterations, movements without symmetry are looked at beside those of the design before. From one design to the next hardly any
/// other comes to the front. The search for a finished part always looks at them.
const AFRESH: usize = 3;
/// Below this density the mass falls faster than the stiffness.
const FAINT: f64 = 0.1;
const NONE: u32 = u32::MAX;

/// What a value counts in the mean, by its share of the largest: to the power of 8. The higher, the closer the mean is to the largest, and the
/// less the others have a say.
fn power(share: f64) -> f64 {
    let fourth = share * share * share * share;
    fourth * fourth
}

fn root(x: f64) -> f64 {
    x.sqrt().sqrt().sqrt()
}

/// Mass of a place with the density `rho`, as a share of the solid one, and its derivative: the density itself, and below [`FAINT`] a
/// polynomial that goes on from it smoothly.
fn mass_at(rho: f64) -> [f64; 2] {
    if rho >= FAINT {
        return [rho, 1.0];
    }
    let x = rho.max(0.0) / FAINT;
    let fifth = x * x * x * x * x;
    [FAINT * fifth * x * (6.0 - 5.0 * x), fifth * (36.0 - 35.0 * x)]
}

/// The masses, and the movements found last to begin the next search with. All vectors are for the nodes of the part only.
pub struct Vibration {
    density: f64,
    /// By the numbers of the nodes of the part
    carried: Vec<Component>,
    /// The number of each node of the part among all
    at: Vec<u32>,
    /// For each of all its number in the part, or [`NONE`]
    own: Vec<u32>,
    places: Vec<[f64; 3]>,
    /// Mass of the full material around each node
    full: Vec<f64>,
    shapes: Vec<Vec<f64>>,
    /// Start vector for the filter of the derivative
    filtered: Vec<f64>,
}

/// Of a design
pub struct Swung {
    /// 1 / ω² of the slowest vibration
    pub slowest: f64,
    /// A mean of the slowest ones that is at least as large
    pub level: f64,
    /// Of the level, with respect to the density of each cell
    pub change: Vec<f64>,
}

impl Swung {
    /// As a value that is limited, with the derivative of the logarithm of the level
    pub fn limited(self, pool: &Pool) -> (Largest, Vec<f64>) {
        let Self {
            slowest,
            level,
            change: mut derivative,
        } = self;
        change(pool, [&mut derivative], |_, [to]| {
            to.iter_mut().for_each(|x| *x /= level)
        });
        let value = Largest {
            value: slowest,
            steady: level,
        };
        (value, derivative)
    }
}

/// A part whose stiffness the solver has
struct Held<'a> {
    on: &'a mut dyn Discretization,
    at: &'a [u32],
    own: &'a [u32],
    masses: Masses,
    /// Force, displacement and what is left, for all nodes
    whole: [Vec<f64>; 3],
}

/// Three values for each node of the part, from those of all
fn of_part(cx: &Context<'_>, at: &[u32], all: &[f64]) -> Result<Vec<f64>, JobError> {
    let mut own = try_vec(0.0, 3 * at.len())?;
    let all = all.as_chunks::<3>().0;
    change(cx.pool, [own.as_chunks_mut::<3>().0], |piece, [to]| {
        to.iter_mut()
            .zip(&at[piece])
            .for_each(|(to, node)| *to = all[*node as usize]);
    });
    Ok(own)
}

/// The same for all from those of the part; 0 for the others
fn of_all(cx: &Context<'_>, own: &[u32], part: &[f64], all: &mut [f64]) {
    let part = part.as_chunks::<3>().0;
    change(cx.pool, [all.as_chunks_mut::<3>().0], |piece, [to]| {
        for (to, node) in to.iter_mut().zip(&own[piece]) {
            *to = if *node == NONE { [0.0; 3] } else { part[*node as usize] };
        }
    });
}

impl Part for Held<'_> {
    fn displace(&mut self, cx: &Context<'_>, _: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        let [whole, u, left] = &mut self.whole;
        of_all(cx, self.own, force, whole);
        self.on.solve_roughly(cx, tolerance, whole, u, left)?;
        Ok(Rough {
            displacement: of_part(cx, self.at, u)?,
            left: of_part(cx, self.at, left)?,
        })
    }

    fn forces(&self, cx: &Context<'_>, _: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        self.masses.on(cx.pool, u)
    }
}

impl Vibration {
    /// `places` of all nodes
    pub fn new(swinging: &Swinging, places: &[[f64; 3]], on: &dyn Discretization) -> Result<Self, JobError> {
        let shares = on.volume_shares();
        let nodes = shares.iter().filter(|share| **share > 0.0).count();
        let (mut at, mut own) = (room_for(nodes)?, try_vec(NONE, shares.len())?);
        for (node, _) in shares.iter().enumerate().filter(|(_, share)| **share > 0.0) {
            own[node] = at.len() as u32;
            at.push(node as u32);
        }
        let of_part = |one: &Component| {
            let shares = one.shares.iter().map(|(node, share)| (own[*node as usize], *share));
            let shares: Vec<_> = shares.filter(|(node, share)| *node != NONE && *share > 0.0).collect();
            if shares.is_empty() {
                return Err(JobError::BadInput("a mass is not joined to the part".into()));
            }
            Ok(Component { shares, ..one.clone() })
        };
        let volumes = on.node_volumes()?;
        Ok(Self {
            density: swinging.density,
            carried: swinging.carried.iter().map(of_part).collect::<Result<_, _>>()?,
            places: try_collect(at.iter().map(|node| places[*node as usize]))?,
            full: try_collect(at.iter().map(|node| swinging.density * volumes[*node as usize]))?,
            at,
            own,
            shapes: vec![],
            filtered: try_vec(0.0, shares.len())?,
        })
    }

    fn held<'a>(&'a self, on: &'a mut dyn Discretization, masses: Masses) -> Result<Held<'a>, JobError> {
        let size = 3 * self.own.len();
        Ok(Held {
            on,
            at: &self.at,
            own: &self.own,
            masses,
            whole: [try_vec(0.0, size)?, try_vec(0.0, size)?, try_vec(0.0, size)?],
        })
    }

    /// The movements found last, in the part that is `held` now
    fn last(&self, cx: &Context<'_>, held: &mut Held<'_>) -> Result<Vec<Known>, JobError> {
        let of = |shape: &Vec<f64>| {
            let [whole, force, _] = &mut held.whole;
            of_all(cx, self.own.as_slice(), shape, whole);
            held.on.multiply(cx, whole, force);
            Ok(Known {
                kind: 0,
                movement: try_collect(shape.iter().copied())?,
                held: of_part(cx, &self.at, force)?,
            })
        };
        self.shapes.iter().map(of).collect()
    }

    /// Of the design with these `physical` densities, whose stiffness `on` has; `slope` is their derivative with respect to the filtered ones.
    pub fn of_design(
        &mut self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        [physical, slope]: [&[f64]; 2],
        number: usize,
    ) -> Result<Swung, JobError> {
        let at = |node: u32| mass_at(physical[node as usize]);
        let own = self.at.iter().zip(&self.full).map(|(node, full)| full * at(*node)[0]);
        let masses = Masses::new(try_collect(own)?, &self.places, &self.carried)?;
        let mut held = self.held(&mut *on, masses)?;
        let others = match self.shapes.is_empty() || number.is_multiple_of(AFRESH) {
            true => smooth_of_all_kinds(&self.places, 1)?,
            false => vec![],
        };
        let known = self.last(cx, &mut held)?;
        let search = Search::new(cx, &held, (COUNTED, 0.0), known, &others)?;
        drop(others);
        let found = found(cx, search.rough(EXACT, power), &mut held)?;
        let [mut u, ..] = held.whole;
        let Some(slowest) = found.first().map(|one| one.value) else {
            return Err(JobError::BadInput("the design has no natural frequency".into()));
        };
        // Each value μ = u · M u belongs to a movement with u · K u = 1, so that it changes by u · (dM - μ dK) u.
        let all: f64 = found.iter().map(|one| power(one.value / slowest)).sum();
        let counts: Vec<f64> = found
            .iter()
            .map(|one| power(one.value / slowest) / (one.value / slowest) * root(all) / all)
            .collect();
        let mut by_density = try_vec(0.0, self.own.len())?;
        change(cx.pool, [&mut by_density], |piece, [to]| {
            for (to, (physical, own)) in to.iter_mut().zip(physical[piece.clone()].iter().zip(&self.own[piece])) {
                if *own == NONE {
                    continue;
                }
                let own = *own as usize;
                let swings = found.iter().zip(&counts).map(|(one, counts)| {
                    let u = &one.shape[3 * own..][..3];
                    counts * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
                });
                *to = self.full[own] * mass_at(*physical)[1] * swings.sum::<f64>();
            }
        });
        for (one, counts) in found.iter().zip(&counts) {
            of_all(cx, &self.own, &one.shape, &mut u);
            on.add_energy(cx, -counts * one.value, &u, &u, &mut by_density)?;
        }
        self.shapes = found.into_iter().map(|one| one.shape).collect();
        let mut back = try_vec(0.0, self.own.len())?;
        multiply(cx, &by_density, slope, &mut back);
        let mut change = try_vec(0.0, on.cells())?;
        on.filter_transposed(cx, &back, &mut self.filtered, &mut change)?;
        Ok(Swung {
            slowest,
            level: slowest * root(all),
            change,
        })
    }

    /// 1 / ω² of a finished part whose stiffness `on` has, with so much material around each node. `None` where a mass is not joined to it, or the
    /// solver cannot tell.
    fn of_finished(
        &self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        volumes: &[f64],
    ) -> Result<Option<f64>, JobError> {
        let volume = |own: u32| volumes[self.at[own as usize] as usize];
        let mut carried = room_for(self.carried.len())?;
        for one in &self.carried {
            let shares = one.shares.iter().copied().filter(|(node, _)| volume(*node) > 0.0);
            let shares: Vec<_> = shares.collect();
            if shares.is_empty() {
                return Ok(None);
            }
            carried.push(Component { shares, ..one.clone() });
        }
        let own = self.at.iter().map(|node| self.density * volumes[*node as usize]);
        let masses = Masses::new(try_collect(own)?, &self.places, &carried)?;
        let mut held = self.held(on, masses)?;
        let others = smooth_of_all_kinds(&self.places, 1)?;
        let known = self.last(cx, &mut held)?;
        let search = Search::new(cx, &held, (1, 0.0), known, &others)?;
        match found(cx, search.rough(EXACT, power), &mut held) {
            Err(JobError::NotConverged { .. }) => Ok(None),
            found => Ok(found?.first().map(|one| one.value)),
        }
    }

    /// Notes the nodes that carry a mass.
    fn mark(&self, to: &mut [bool]) {
        let all = self.carried.iter().flat_map(|one| &one.shares);
        all.for_each(|(node, _)| to[self.at[*node as usize] as usize] = true);
    }
}

fn found(cx: &Context<'_>, mut search: Search, held: &mut Held<'_>) -> Result<Vec<Found>, JobError> {
    loop {
        if let Some(found) = search.step(cx, held)? {
            return Ok(found);
        }
    }
}

pub fn frequency_of(value: f64) -> f64 {
    0.5 / (std::f64::consts::PI * value.sqrt())
}

/// 1 / ω²
pub fn value_of(frequency: f64) -> f64 {
    let turned = 2.0 * std::f64::consts::PI * frequency;
    1.0 / (turned * turned)
}

impl Optimization {
    /// The slowest natural frequency of the [solid](Optimization::solid) part, with the contacts under the first load. `None` where a mass is no
    /// longer joined to a support, and without [masses](crate::problem::Problem::swinging).
    pub fn finished_frequency(&mut self, cx: &Context<'_>, level: f64) -> Result<Option<f64>, JobError> {
        Ok(self.slowest_of_finished(cx, level)?.map(frequency_of))
    }

    /// 1 / ω² of the slowest vibration of the part that is solid from `level` on, with the contacts under the first load. `None` where a mass is no
    /// longer joined to a support, or nothing of the part is left that carries anything.
    pub(super) fn slowest_of_finished(&mut self, cx: &Context<'_>, level: f64) -> Result<Option<f64>, JobError> {
        let Some(vibration) = self.vibration.take() else {
            return Ok(None);
        };
        let value = self.swing_finished(cx, &vibration, level);
        self.vibration = Some(vibration);
        value
    }

    fn swing_finished(&mut self, cx: &Context<'_>, vibration: &Vibration, level: f64) -> Result<Option<f64>, JobError> {
        self.placed = None;
        if self.evaluated != Evaluated::None {
            self.evaluated = Evaluated::Design { load: None };
        }
        let mut density = try_collect(self.physical().iter().copied())?;
        // What carries nothing may swing as it likes.
        let mut carries = loaded_by_any(&self.load, self.on.nodes())?;
        vibration.mark(&mut carries);
        if !carries.contains(&true) {
            carries.copy_from_slice(&self.solid);
        }
        if !carries.contains(&true) {
            carries.fill(true);
        }
        let around = self.on.around_bodies(&density, level, &|node| carries[node])?;
        for (rho, _) in density.iter_mut().zip(&around).filter(|(_, around)| !**around) {
            *rho = 0.0;
        }
        let mut acts = try_vec(0.0, 3 * density.len())?;
        let (acts_on, _) = acts.as_chunks_mut::<3>();
        acts_on
            .iter_mut()
            .zip(&carries)
            .filter(|(_, carries)| **carries)
            .for_each(|(to, _)| *to = [1.0; 3]);
        let volumes = self.on.solid_volumes(&density, level, &acts)?.of_nodes;
        if !volumes.iter().any(|volume| *volume > 0.0) {
            return Ok(None);
        }
        self.on.set_load(0);
        let contact = self.contact(0).to_vec();
        self.on.set_contact(&contact);
        self.on.set_solid(cx, &density, level)?;
        vibration.of_finished(cx, &mut *self.on, &volumes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discretization::Grid;
    use crate::job::CancelWord;
    use crate::problem::{Block, Condition, Material, Parameters};

    /// A rod whose movements so far are the vibrations along it: bending it, which is slower, has nothing in common with them.
    #[test]
    fn a_vibration_of_another_kind_is_found_within_a_few_iterations() {
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let grid = Grid {
            cells: [12, 2, 2],
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let material = Material {
            young: 1.0,
            poisson: 0.0,
        };
        let held = Condition::Fixed {
            blocks: vec![Block {
                min: [0.0; 3],
                max: [0.0, 2.0, 2.0],
            }],
            components: [true; 3],
        };
        let mut problem = grid.problem(material, &[held]).unwrap();
        problem.swinging = Some(Swinging {
            density: 1.0,
            carried: vec![],
        });
        let parameters = Parameters {
            volume_fraction: 1.0,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: 1.5,
            move_limit: 0.05,
            beta_interval: 10,
            beta_max: 32.0,
            max_iterations: 10,
            tolerance: 1e-5,
            max_compliance: None,
            max_displacement: None,
            max_stress: None,
            least_frequency: None,
            conservatism: None,
            bending_modes: false,
            solver_tolerance: None,
        };
        let mut job = Optimization::on_grid(&grid, problem, parameters, None).unwrap();
        job.find_physical(&cx, 1.0).unwrap();
        job.on.set_load(0);
        job.on.set_density(&cx, &job.physical).unwrap();
        let mut vibration = job.vibration.take().unwrap();
        let [known, found] = [1, AFRESH].map(|number| {
            let along = |j: usize, x: f64| ((j as f64 + 0.5) * std::f64::consts::PI * x / 12.0).sin();
            let of = |j: usize| vibration.places.iter().flat_map(move |p| [along(j, p[0]), 0.0, 0.0]);
            vibration.shapes = (0..COUNTED).map(|j| of(j).collect()).collect();
            let design = vibration.of_design(&cx, &mut *job.on, [&job.physical, &job.slope], number);
            design.unwrap().slowest
        });
        assert!(found > 10.0 * known, "{known} {found}");
    }
}
