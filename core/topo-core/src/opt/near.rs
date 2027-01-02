//! Computes only near the material of a design. The cells farther away are left out as if they did not belong to the part, but the volume
//! stays that of the whole part. So a few of many small cells are enough where an earlier design has shown what goes where.

use super::asymptotes::{KEPT_ARRAYS, START};
use super::{Kept, Optimization, State};
use crate::accelerator::Accelerator;
use crate::bodies::Bodies;
use crate::discretization::Grid;
use crate::grid::{corners, shares_of_cells};
use crate::job::{JobError, try_vec};
use crate::problem::{Parameters, Problem, Zone};
use crate::symmetry::Symmetry;

/// Which cells of a part are computed, see [`Optimization::near_material`]
pub enum Near {
    /// Those up to `reach` away from the material. `physical` is the density of every node that is computed. All of them as long as the
    /// material alone does not join every load with a support: then the design does not show yet what goes where. But if the state
    /// `goes_on` from such a run, only those computed before as well, as a strut may turn thin for a while.
    Material {
        physical: Vec<f32>,
        reach: f64,
        goes_on: bool,
    },
    /// Those with a design, for a [`State`] of such a run: everywhere else it is exactly 0. Without a state all.
    Design,
}

/// A cell with more than this density counts as material: less than half, as a strut that is still forming must not be left out.
const MATERIAL: f32 = 0.3;
/// The design of a cell that is taken in anew. The optimality criteria multiply it, so 0 would never grow.
const FIRST: f64 = 1e-3;
/// The design of a computed cell never falls below this, so that it differs from one that is left out.
pub(super) const LEAST: f64 = 1e-12;

/// What is left of an [`Optimization`] for another one that goes on from it
pub type Remains = (State, Option<Kept>, Option<Box<dyn Accelerator>>);

/// How far the design before an update that begins anew seems to have been from the design. Without a difference the method of moving
/// asymptotes would take the cell for one at rest, and with more it would take the step for a direction.
const APART: f64 = 1e-5;

impl State {
    /// For a design that is to change once more as much as at the start: with a β of at most this, and with new asymptotes.
    pub fn begin_again(&mut self, beta: f64) -> Result<(), JobError> {
        self.beta = self.beta.min(beta);
        if !self.asymptotes.is_empty() {
            // Without the derivatives at the design before
            let count = self.design.len();
            self.asymptotes = try_vec(0.0, KEPT_ARRAYS * count)?;
            for cell in 0..count {
                forget(&mut self.asymptotes, count, cell, self.design[cell]);
            }
        }
        Ok(())
    }
}

impl Optimization {
    /// [`Optimization::on_symmetric_grid`] that computes only the cells `near` the material. The volume fraction and the volume of an
    /// iteration still refer to the whole part. Everywhere else the design is exactly 0, and a computed cell never gets there, so a run can go
    /// on from its state with [`Near::Design`].
    pub fn near_material(
        grid: &Grid,
        inside: Vec<[f32; 8]>,
        problem: Problem,
        symmetry: &Symmetry,
        parameters: Parameters,
        from: Option<State>,
        near: Near,
    ) -> Result<Self, JobError> {
        Self::on_share_of_grid(grid, Some(inside), problem, symmetry, parameters, from, Some(near))
    }

    /// Frees everything but what another one needs to go on from this one.
    pub fn into_state(mut self) -> Remains {
        let accelerator = self.release();
        (self.state, self.best.and_then(|best| best.kept), accelerator)
    }
}

/// Empties the cells of the part that are not computed in `inside`. Returns which are, and the volume of the whole part in cells.
pub(super) fn leave_out(
    near: Near,
    grid: &Grid,
    inside: &mut [[f32; 8]],
    problem: &Problem,
    orbits: &[u32],
    from: Option<&mut State>,
) -> Result<(Vec<bool>, f64), JobError> {
    let count = grid.cell_count();
    let part = shares_of_cells(inside)?;
    if from.as_ref().is_some_and(|state| state.design.len() != count) {
        return Err(JobError::BadInput("the saved design does not fit this problem".into()));
    }
    let mut computed = try_vec(true, count)?;
    match (near, from) {
        (Near::Design, None) => {}
        (Near::Design, Some(state)) => {
            computed
                .iter_mut()
                .zip(&state.design)
                .for_each(|(to, x)| *to = *x > 0.0);
        }
        (
            Near::Material {
                physical,
                reach,
                goes_on,
            },
            from,
        ) => {
            if physical.len() != grid.node_count() || !(reach.is_finite() && reach > 0.0) {
                return Err(JobError::BadInput(
                    "what is near the material needs a density for each node and a distance above 0".into(),
                ));
            }
            let loaded = loaded(problem, grid.node_count())?;
            computed = needed(grid, &part, problem, &physical, &loaded)?;
            let mut is_held = hold(&computed, grid, problem, Some(&loaded))?;
            let before = from.as_ref().filter(|_| goes_on).map(|state| &state.design);
            if is_held || before.is_some() {
                grow(&mut computed, grid, reach)?;
                // Weight acts on what hangs on nothing as well.
                is_held = is_held && (!problem.weighs() || hold(&computed, grid, problem, None)?);
            }
            match before {
                _ if is_held => {}
                Some(before) => computed.iter_mut().zip(before).for_each(|(to, x)| *to |= *x > 0.0),
                None => computed.fill(true),
            }
            // The designs of cells that must be equal are so but for rounding.
            for (cell, first) in orbits.iter().enumerate() {
                computed[*first as usize] |= computed[cell];
            }
            for (cell, first) in orbits.iter().enumerate() {
                computed[cell] = computed[*first as usize];
            }
            if let Some(state) = from {
                begin(state, &computed);
            }
        }
    }
    for ((computed, eighths), share) in computed.iter_mut().zip(inside).zip(&part) {
        *computed &= *share > 0.0;
        if !*computed {
            *eighths = [0.0; 8];
        }
    }
    Ok((computed, part.iter().sum()))
}

/// The nodes on which a load acts, and those that carry a mass
fn loaded(problem: &Problem, nodes: usize) -> Result<Vec<bool>, JobError> {
    let mut loaded = try_vec(false, nodes)?;
    for forces in problem.load.chunks_exact(3 * nodes).chain([&problem.output[..]]) {
        for (loaded, force) in loaded.iter_mut().zip(forces.as_chunks::<3>().0) {
            *loaded |= *force != [0.0; 3];
        }
    }
    for turning in &problem.turning {
        for (loaded, share) in loaded.iter_mut().zip(&turning.spread) {
            *loaded |= *share != 0.0;
        }
    }
    let carried = problem.swinging.iter().flat_map(|swinging| &swinging.carried);
    for (node, share) in carried.flat_map(|one| &one.shares) {
        loaded[*node as usize] |= *share > 0.0;
    }
    Ok(loaded)
}

/// The cells of the part with material, and those that have to be computed wherever the material is: in solid zones, and where a load or a
/// contact acts.
fn needed(
    grid: &Grid,
    part: &[f64],
    problem: &Problem,
    physical: &[f32],
    loaded: &[bool],
) -> Result<Vec<bool>, JobError> {
    let mut needed = try_vec(false, part.len())?;
    for (cell, needed) in needed.iter_mut().enumerate().filter(|(cell, _)| part[*cell] > 0.0) {
        let nodes = corners(grid.cells, cell);
        *needed = problem.zones[cell] == Zone::Solid
            || nodes.iter().map(|node| physical[*node]).sum::<f32>() > 8.0 * MATERIAL
            || nodes.iter().any(|node| loaded[*node]);
    }
    for contact in &problem.contacts {
        needed[contact.spring.cell] = true;
    }
    Ok(needed)
}

/// Whether what hangs together of these `cells` is held along every axis along which the part is, each piece with a `loaded` node, or each of
/// all. A plane at which the grid is mirrored does not count.
fn hold(cells: &[bool], grid: &Grid, problem: &Problem, loaded: Option<&[bool]>) -> Result<bool, JobError> {
    let mut bodies = Bodies::new(grid.node_count())?;
    let marked = || (0..cells.len()).filter(|cell| cells[*cell]);
    for cell in marked() {
        let [first, others @ ..] = corners(grid.cells, cell);
        others.into_iter().for_each(|other| bodies.join(first, other));
    }
    let mut held = try_vec([false; 3], grid.node_count())?;
    for (i, fixed) in problem.fixed.iter().enumerate() {
        held[i / 3][i % 3] = *fixed || problem.springs.get(i).is_some_and(|spring| *spring > 0.0);
    }
    let contacts = problem.contacts.iter().map(|contact| &contact.spring);
    for spring in problem.face_springs.iter().chain(contacts) {
        for node in corners(grid.cells, spring.cell) {
            (0..3).for_each(|c| held[node][c] |= spring.stiffness[c] > 0.0);
        }
    }
    let join = |a: [bool; 3], b: [bool; 3]| std::array::from_fn(|c| a[c] || b[c]);
    let all = held.iter().copied().fold([false; 3], join);
    let mut of_body = try_vec(([false; 3], false), held.len())?;
    for node in marked().flat_map(|cell| corners(grid.cells, cell)) {
        let (along, counts) = &mut of_body[bodies.root(node)];
        *along = join(*along, held[node]);
        *counts |= loaded.is_none_or(|loaded| loaded[node]);
    }
    Ok(of_body.iter().all(|(along, counts)| !counts || *along == all))
}

/// The square of the reach by itself, with a margin for rounding: the unit must not decide.
const FAR: f32 = 1.0 + 1e-5;

/// Adds all cells up to `reach` away from one that is marked, from middle to middle.
fn grow(marked: &mut [bool], grid: &Grid, reach: f64) -> Result<(), JobError> {
    // Squared distances by the reach, along one axis after the other
    let mut distance = try_vec(f32::INFINITY, marked.len())?;
    for (distance, _) in distance.iter_mut().zip(&*marked).filter(|(_, marked)| **marked) {
        *distance = 0.0;
    }
    let mut stride = 1;
    for d in 0..3 {
        let (count, by_reach) = (grid.cells[d], grid.size[d] / reach);
        // One more than the quotient says, as its rounding must not decide: what is too far fails below.
        let most = ((1.0 / by_reach) as usize).saturating_add(1).min(count - 1);
        let mut line = try_vec(0.0, count)?;
        for first in (0..marked.len()).filter(|cell| cell / stride % count == 0) {
            for (i, x) in line.iter_mut().enumerate() {
                *x = distance[first + i * stride];
            }
            if line.iter().all(|x| *x > FAR) {
                continue;
            }
            for i in 0..count {
                let near = i.saturating_sub(most)..(i + most + 1).min(count);
                distance[first + i * stride] = near
                    .map(|n| {
                        let along = n.abs_diff(i) as f64 * by_reach;
                        line[n] + (along * along) as f32
                    })
                    .fold(f32::INFINITY, f32::min);
            }
        }
        stride *= count;
    }
    for (marked, distance) in marked.iter_mut().zip(distance) {
        *marked = distance <= FAR;
    }
    Ok(())
}

/// What is hardly more than void begins anew.
fn begin(state: &mut State, computed: &[bool]) {
    let State { design, asymptotes, .. } = state;
    let count = design.len();
    for (cell, x) in design.iter_mut().enumerate() {
        if *x < FIRST && computed[cell] {
            *x = FIRST;
            if !asymptotes.is_empty() {
                forget(asymptotes, count, cell, FIRST);
            }
        }
    }
}

/// What the method of moving asymptotes keeps for this cell, as if its design `x` had no past
fn forget(asymptotes: &mut [f64], count: usize, cell: usize, x: f64) {
    for (array, values) in asymptotes.chunks_exact_mut(count).enumerate() {
        values[cell] = match array {
            0 | 1 => x + APART,
            2 => x - START,
            3 => x + START,
            // Of a goal at the design before. With so steep a fall there, no approximation through both has a minimum, so none is used.
            _ => f64::MIN,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::masses::Component;
    use crate::problem::{Material, Swinging};

    #[test]
    fn what_carries_a_mass_is_needed() {
        let material = Material {
            young: 1.0,
            poisson: 0.3,
        };
        let mut problem = Problem::new(material, 1, 8).unwrap();
        let shares = vec![(2, 1.0), (5, 0.0), (7, 0.5)];
        let device = Component {
            mass: 1.0,
            at: [0.0; 3],
            shares,
        };
        problem.swinging = Some(Swinging {
            density: 1.0,
            carried: vec![device],
        });
        let known = [2, 7];
        let loaded = loaded(&problem, 8).unwrap();
        assert!((0..8).all(|node| loaded[node] == known.contains(&node)), "{loaded:?}");
    }

    #[test]
    fn what_is_near_lies_within_the_reach_in_every_unit() {
        for unit in [1e-3, 1.0, 25.4, 1e3] {
            let grid = Grid {
                cells: [9, 8, 7],
                size: [0.5 * unit, unit, 0.3 * unit],
                origin: [0.0; 3],
            };
            let from = [2, 3, 5];
            for reach in [0.2, 3.0 * 0.3, 0.9, 1.0, 2.1, 3.0] {
                let mut marked = vec![false; grid.cell_count()];
                marked[2 + 9 * (3 + 8 * 5)] = true;
                grow(&mut marked, &grid, reach * unit).unwrap();
                for (cell, marked) in marked.iter().enumerate() {
                    let at = crate::discretization::place(grid.cells, cell);
                    let away = |d: usize| at[d].abs_diff(from[d]) as f64 * grid.size[d] / unit;
                    let distance = (away(0).powi(2) + away(1).powi(2) + away(2).powi(2)).sqrt();
                    assert_eq!(*marked, distance <= reach * (1.0 + 1e-6), "{at:?} {reach}");
                }
            }
        }
    }
}
