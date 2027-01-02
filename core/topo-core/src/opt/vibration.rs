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
//!
//! Of a symmetric part only a share is computed. It also swings in ways that are not symmetric, but each of them can be taken apart into
//! movements that every plane either keeps or reverses. So the share is looked at once for each combination, and the slowest of all count.
//! All energies are those of the share, so they and the derivatives of 1 / ω² are related to those of the whole as they are for a load.

use super::analysis::multiply;
use super::differentiate::Evaluated;
use super::lightest::Largest;
use super::{Optimization, Rough, loaded_by_any};
use crate::discretization::Discretization;
use crate::eigen::{Found, Part, Search, Start, smooth_of_all_kinds};
use crate::job::{Context, JobError, room_for, try_collect, try_vec};
use crate::masses::{Component, Masses};
use crate::pool::Pool;
use crate::problem::Swinging;
use crate::symmetry::{Mirrored, Turn};
use crate::vector::change;

/// So many of the slowest count.
const COUNTED: usize = 4;
/// Of a movement, for the value and the derivative: they are off by about the square and by this. More where one counts less.
const EXACT: f64 = 0.03;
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
    carried: Vec<Component>,
    bearers: Bearers,
    /// The [kinds](Part::kinds) of movements: what becomes of each beyond the ends of a share
    kinds: Vec<Mirrored>,
    /// Number of the first of them for [`Discretization::set_load`]; the others follow.
    first: usize,
    /// The number of each node of the part among all
    at: Vec<u32>,
    /// For each of all its number in the part, or [`NONE`]
    own: Vec<u32>,
    places: Vec<[f64; 3]>,
    /// Mass of the full material around each node
    full: Vec<f64>,
    shapes: Vec<Start>,
    /// Start vector for the filter of the derivative
    filtered: Vec<f64>,
}

/// The nodes that the masses are on, of the whole part also where only a share is computed. The masses have numbers of their own for them.
#[derive(Default)]
struct Bearers {
    /// The number in the part of the one that stands for it, and what lays that there
    nodes: Vec<(u32, Turn)>,
    places: Vec<[f64; 3]>,
}

impl Bearers {
    /// Takes the nodes of these masses in. `find` gives for each number the one in the part, if it has any, what lays that there, and where
    /// that is.
    fn take(
        &mut self,
        carried: &[Component],
        find: impl Fn(u32) -> Option<(u32, Turn, [f64; 3])>,
    ) -> Result<Vec<Component>, JobError> {
        let mut all = room_for(carried.len())?;
        for one in carried {
            let mut shares = room_for(one.shares.len())?;
            for (node, share) in one.shares.iter().filter(|(_, share)| *share > 0.0) {
                if let Some((own, turn, place)) = find(*node) {
                    shares.push((self.nodes.len() as u32, *share));
                    self.nodes.push((own, turn));
                    self.places.push(place);
                }
            }
            if shares.is_empty() {
                return Err(JobError::BadInput("a mass is not joined to the part".into()));
            }
            all.push(Component { shares, ..one.clone() });
        }
        Ok(all)
    }

    /// Adds to the forces on a share what these masses do in a movement of this kind.
    fn add(
        &self,
        cx: &Context<'_>,
        masses: &Masses,
        kind: &Mirrored,
        u: &[f64],
        to: &mut [f64],
    ) -> Result<(), JobError> {
        let (u, to) = (u.as_chunks::<3>().0, to.as_chunks_mut::<3>().0);
        let whole = self.nodes.iter().map(|(node, turn)| {
            let image = turn.vector(u[*node as usize]);
            turn.under(kind).of(image)
        });
        let forces = masses.on(cx.pool, try_collect(whole)?.as_flattened())?;
        let copies = 1 << kind.iter().flatten().count();
        for ((node, turn), force) in self.nodes.iter().zip(forces.as_chunks::<3>().0) {
            let back = turn.under(kind).of(turn.back().vector(*force));
            let to = &mut to[*node as usize];
            (0..3).for_each(|c| to[c] += back[c] / f64::from(copies));
        }
        Ok(())
    }
}

/// Puts the kinds of movements behind the entries for `loads` loads, or for all of them.
pub fn add_kinds<T: Clone>(by_load: &mut Vec<T>, loads: usize, kinds: impl Iterator<Item = T>) {
    if let [for_all] = &by_load[..] {
        *by_load = vec![for_all.clone(); loads];
    }
    by_load.extend(kinds);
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

/// What the solver has the stiffness of
#[derive(Clone, Copy)]
enum Stands<'a> {
    Design(&'a [f64]),
    /// Solid from this level on
    Finished(&'a [f64], f64),
}

struct Held<'a> {
    on: &'a mut dyn Discretization,
    stands: Stands<'a>,
    part: &'a Vibration,
    own: Masses,
    carried: Masses,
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
    fn kinds(&self) -> usize {
        self.part.kinds.len()
    }

    fn displace(&mut self, cx: &Context<'_>, kind: usize, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
        if self.on.set_load(self.part.first + kind) {
            match self.stands {
                Stands::Design(density) => self.on.set_density(cx, density)?,
                Stands::Finished(density, level) => self.on.set_solid(cx, density, level)?,
            }
        }
        let [whole, u, left] = &mut self.whole;
        of_all(cx, &self.part.own, force, whole);
        self.on.solve_roughly(cx, tolerance, whole, u, left)?;
        Ok(Rough {
            displacement: of_part(cx, &self.part.at, u)?,
            left: of_part(cx, &self.part.at, left)?,
        })
    }

    fn forces(&self, cx: &Context<'_>, kind: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut forces = self.own.on(cx.pool, u)?;
        let Vibration { bearers, kinds, .. } = self.part;
        bearers.add(cx, &self.carried, &kinds[kind], u, &mut forces)?;
        Ok(forces)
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
        let mut bearers = Bearers::default();
        let itself = |node: u32| {
            let known = Some(own[node as usize]).filter(|own| *own != NONE);
            known.map(|own| (own, Turn::SAME, places[node as usize]))
        };
        let carried = bearers.take(&swinging.carried, itself)?;
        let volumes = on.node_volumes()?;
        Ok(Self {
            density: swinging.density,
            carried,
            bearers,
            kinds: vec![[None; 3]],
            first: 0,
            places: try_collect(at.iter().map(|node| places[*node as usize]))?,
            full: try_collect(at.iter().map(|node| swinging.density * volumes[*node as usize]))?,
            at,
            own,
            shapes: vec![],
            filtered: try_vec(0.0, shares.len())?,
        })
    }

    /// The part is a share of the whole, in which the masses are `carried`, with other numbers for the nodes: `find` gives the one in the
    /// share, what lays that there, and where that is. They have to fall onto themselves as the part does. The `kinds` have the numbers from
    /// `first` on for [`Discretization::set_load`].
    pub fn on_share(
        &mut self,
        carried: &[Component],
        find: impl Fn(u32) -> (u32, Turn, [f64; 3]),
        kinds: Vec<Mirrored>,
        first: usize,
    ) -> Result<(), JobError> {
        let mut bearers = Bearers::default();
        let in_part = |node: u32| {
            let (node, turn, place) = find(node);
            let own = self.own.get(node as usize).filter(|own| **own != NONE);
            own.map(|own| (*own, turn, place))
        };
        self.carried = bearers.take(carried, in_part)?;
        (self.bearers, self.kinds, self.first) = (bearers, kinds, first);
        Ok(())
    }

    /// `own`: mass of the material at each node
    fn held<'a>(
        &'a self,
        on: &'a mut dyn Discretization,
        stands: Stands<'a>,
        own: Vec<f64>,
        carried: &[Component],
    ) -> Result<Held<'a>, JobError> {
        let size = 3 * self.own.len();
        Ok(Held {
            on,
            stands,
            part: self,
            own: Masses::new(own, &[], &[])?,
            carried: Masses::new(vec![], &self.bearers.places, carried)?,
            whole: [try_vec(0.0, size)?, try_vec(0.0, size)?, try_vec(0.0, size)?],
        })
    }

    /// The movements found last
    fn last(&self) -> Result<Vec<Start>, JobError> {
        let copies = self
            .shapes
            .iter()
            .map(|(kind, shape)| Ok((*kind, try_collect(shape.iter().copied())?)));
        copies.collect()
    }

    /// Of the design with these `physical` densities, whose stiffness `on` has under the first load; `slope` is their
    /// derivative with respect to the filtered ones. Of several kinds of movements `on` then has any.
    pub fn of_design(
        &mut self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        [physical, slope]: [&[f64]; 2],
        number: usize,
    ) -> Result<Swung, JobError> {
        let at = |node: u32| mass_at(physical[node as usize]);
        let own = self.at.iter().zip(&self.full).map(|(node, full)| full * at(*node)[0]);
        let stands = Stands::Design(physical);
        let mut held = self.held(&mut *on, stands, try_collect(own)?, &self.carried)?;
        let mut from = self.last()?;
        if from.is_empty() || number.is_multiple_of(AFRESH) {
            from.extend(smooth_of_all_kinds(&self.places, self.kinds.len())?);
        }
        let search = Search::only_from(cx, &held, COUNTED, 0.0, &from)?;
        drop(from);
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
        self.shapes = found.into_iter().map(|one| (one.kind, one.shape)).collect();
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

    /// 1 / ω² of a finished part that `stands`, whose stiffness `on` has under the first load, with so much material around each node. `None` where a mass is not joined to it, or the
    /// solver cannot tell.
    fn of_finished(
        &self,
        cx: &Context<'_>,
        on: &mut dyn Discretization,
        stands: Stands<'_>,
        volumes: &[f64],
    ) -> Result<Option<f64>, JobError> {
        let volume = |bearer: u32| {
            let (own, _) = self.bearers.nodes[bearer as usize];
            volumes[self.at[own as usize] as usize]
        };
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
        let mut held = self.held(on, stands, try_collect(own)?, &carried)?;
        let search = Search::new(cx, &held, &self.places, 1, 0.0, self.last()?)?;
        match found(cx, search.rough(EXACT, power), &mut held) {
            Err(JobError::NotConverged { .. }) => Ok(None),
            found => Ok(found?.first().map(|one| one.value)),
        }
    }

    /// Notes the nodes that carry a mass.
    fn mark(&self, to: &mut [bool]) {
        let all = self.bearers.nodes.iter();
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
        let stands = Stands::Finished(&density, level);
        vibration.of_finished(cx, &mut *self.on, stands, &volumes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discretization::Grid;
    use crate::job::CancelWord;
    use crate::problem::{Block, Condition, Material, Parameters};

    /// A rod whose movements so far are along it alone: bending it, which is slower, has nothing in common with them.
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
            poisson: 0.3,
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
            vibration.shapes = vec![(0, vibration.places.iter().flat_map(|x| [x[0], 0.0, 0.0]).collect())];
            let design = vibration.of_design(&cx, &mut *job.on, [&job.physical, &job.slope], number);
            design.unwrap().slowest
        });
        assert!(found > 10.0 * known, "{known} {found}");
    }
}
