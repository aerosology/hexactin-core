//! What each condition does to the finished part: how far a load moves its faces, and how a support holds the part there.

use super::shape::Shape;
use super::{Checked, lever};
use crate::memory::{make_room, push, room_for};
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, length, scale, sub};
use std::collections::BTreeMap;
use topo_core::discretization::{Grid, LOOSE, number, place};
use topo_core::faces::pull_on_solid;
use topo_core::job::{JobError, try_vec};
use topo_core::mesh::Folded;
use topo_core::problem::{FaceSpring, PAIRS, Problem};
use topo_core::symmetry::{Symmetry, Turn};

/// Two distances are the same up to this factor.
const AS_CLOSE: f64 = 1.0 + 1e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effect {
    /// Of a zone or a body force
    None,
    /// The mean displacement of its faces, and all that pulls at them; of an output `force` is its direction, and 0 for a
    /// force that does not belong to this load.
    Moved {
        center: Vec3,
        displacement: Vec3,
        force: Vec3,
    },
    /// What it does to the part, with the moment about the center of its faces. All forces on a part add up to 0.
    Holds { center: Vec3, force: Vec3, moment: Vec3 },
}

/// Of all conditions of a part, in the numbering of its whole grid or mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Acts {
    all: Vec<Act>,
    springs: Vec<Spring>,
    young: f64,
    /// As in [`Acts::split`]
    together: Vec<Vec<usize>>,
    /// Why a load that has one of the body forces is to be refused, where all together add up to none
    sagging: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct Act {
    center: Vec3,
    on: On,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum On {
    Nothing,
    /// By node, the share in the mean over the faces; `force` is the whole one.
    Load {
        weights: Vec<(u32, f64)>,
        force: [f64; 3],
        /// Of a force beside the faces what its moment adds for each of the weights, else empty.
        turning: Vec<Vec3>,
    },
    /// A body force
    Weight([f64; 3]),
    /// [`Spring`]s with the number of the condition
    Faces,
    /// Each node once, with its place and the components it is held in
    Fixed(Vec<(u32, Vec3, [bool; 3])>),
    /// By node, with the stiffness along x, y and z
    Nodes(Vec<(u32, Vec3, [f64; 3])>),
}

#[derive(Clone, Debug, PartialEq)]
struct Spring {
    condition: u32,
    spring: FaceSpring,
    /// Of a [`Contact`](topo_core::problem::Contact)
    push: Option<Vec3>,
    /// Of the corners of the cell; any node stands for those that it lacks.
    nodes: [u32; 8],
    places: [Vec3; 8],
    /// As [`pull_on_solid`] takes it
    edge: f64,
}

/// The solved part, whichever share of it was computed.
pub(crate) trait Solved {
    /// Per node of the whole
    fn density(&self, node: usize) -> f64;
    fn displacement(&self, node: usize) -> Vec3;
    /// As from [`Solid::answer`](topo_core::opt::Solid::answer), of all cells around the node
    fn answer(&self, node: usize) -> Vec3;
    /// The computed cell that stands for one of the whole, and whether it is that itself.
    fn cell(&self, cell: usize) -> (usize, bool);
}

impl Acts {
    pub(super) fn new(young: f64, conditions: &[Checked<'_>], shape: &Shape) -> Self {
        let act = |one| Act {
            center: center(one, shape),
            on: On::Nothing,
        };
        Self {
            all: conditions.iter().map(act).collect(),
            springs: vec![],
            young,
            together: vec![],
            sagging: None,
        }
    }

    pub(super) fn set(&mut self, condition: usize, on: On) {
        self.all[condition].on = on;
    }

    /// Adds the body force of this condition, which acts with all forces until [`Acts::split`].
    pub(super) fn weigh(&mut self, condition: usize, problem: &mut Problem, force: [f64; 3]) {
        if force != [0.0; 3] {
            self.set(condition, On::Weight(force));
            let before = problem.body_force.first().copied().unwrap_or_default();
            problem.body_force = vec![add(before, force)];
        }
    }

    /// Whether there is a body force, also where several add up to none: loads may have them one by one.
    pub(super) fn weighs(&self) -> bool {
        self.all.iter().any(|act| matches!(act.on, On::Weight(_)))
    }

    /// Nothing holds a body of the part. Without a body force in the end that does not matter.
    pub(super) fn refuse_loose(&mut self, problem: &Problem, message: String) -> Result<(), JobError> {
        if problem.weighs() {
            return bad(message);
        }
        self.sagging = Some(message);
        Ok(())
    }

    /// Those that a condition has added to the problem, which had so many springs on faces and contacts `before`. `cell`
    /// gives nodes, places and edge as in [`Spring`].
    pub(super) fn add_new_springs(
        &mut self,
        condition: usize,
        problem: &Problem,
        before: (usize, usize),
        cell: impl Fn(usize) -> ([u32; 8], [Vec3; 8], f64),
    ) -> Result<(), JobError> {
        let (springs, contacts) = (&problem.face_springs[before.0..], &problem.contacts[before.1..]);
        if springs.len() + contacts.len() > 0 {
            self.set(condition, On::Faces);
        }
        make_room(&mut self.springs, springs.len() + contacts.len())?;
        let contacts = contacts.iter().map(|c| (c.spring, Some(c.push)));
        let all = springs.iter().map(|s| (*s, None)).chain(contacts);
        self.springs.extend(all.map(|(spring, push)| {
            let (nodes, places, edge) = cell(spring.cell);
            Spring {
                condition: condition as u32,
                spring,
                push,
                nodes,
                places,
                edge,
            }
        }));
        Ok(())
    }

    /// Makes several loads of the forces of `problem`, each of those that act `together`, by the numbers of their
    /// conditions from 0. A force may be in several. A body force in none acts with every load. Without any load all forces act
    /// together, as they do before this. `weights` and `worst` are those of [`Problem`].
    pub(crate) fn split(
        &mut self,
        problem: &mut Problem,
        together: &[Vec<usize>],
        weights: &[f64],
        worst: bool,
    ) -> Result<(), JobError> {
        problem.weights = weights.to_vec();
        problem.worst = worst;
        if together.is_empty() {
            return Ok(());
        }
        // Its outputs are kept like forces.
        if !problem.output.is_empty() {
            return bad("a mechanism can have one load only");
        }
        let on = |n: &usize| self.all.get(*n).map(|act| &act.on);
        let is_force = |n: &usize| matches!(on(n), Some(On::Load { .. }));
        let is_weight = |n: &usize| matches!(on(n), Some(On::Weight(_)));
        refuse_loads(self.all.len(), |n| is_force(&n), |n| is_weight(&n), together)?;
        let size = problem.load.len();
        let mut all = try_vec(0.0, size * together.len())?;
        for (load, to) in together.iter().zip(all.chunks_exact_mut(size)) {
            for (_, act) in self.all.iter().enumerate().filter(|(n, _)| load.contains(n)) {
                act.on.add_to(to);
            }
        }
        problem.load = all;
        let is_named = |n: &usize| together.iter().any(|load| load.contains(n));
        if (0..self.all.len()).any(|n| is_weight(&n) && is_named(&n)) {
            if let Some(message) = self.sagging.take() {
                return bad(message);
            }
            let of = |load: &Vec<usize>| {
                let acts = self.all.iter().enumerate();
                acts.filter(|(n, _)| load.contains(n) || !is_named(n))
                    .fold([0.0; 3], |sum, (_, act)| match act.on {
                        On::Weight(force) => add(sum, force),
                        _ => sum,
                    })
            };
            problem.body_force = together.iter().map(of).collect();
        }
        self.together = together.to_vec();
        Ok(())
    }

    /// Forgets the loads after the first `count`.
    pub(super) fn keep_loads(&mut self, count: usize) {
        self.together.truncate(count);
    }

    /// Lets go what the nodes of a single layer of cells hold instead.
    pub(super) fn free_along_z(&mut self) {
        self.springs.iter_mut().for_each(|s| s.spring.stiffness[2] = 0.0);
    }

    /// The springs beyond the planes that end the computed share of the grid become images of the computed ones, as the
    /// solver sees them. Two halves of a surface are not triangulated alike.
    pub(crate) fn mirrored(mut self, grid: &Grid, symmetry: &Symmetry) -> Result<Self, JobError> {
        let computed = symmetry.computed(grid.cells);
        for axis in (0..3).filter(|d| computed[*d] < grid.cells[*d]) {
            let mut beyond: BTreeMap<usize, Vec<Spring>> = BTreeMap::new();
            let mut own = room_for(self.springs.len())?;
            for spring in self.springs {
                if place(grid.cells, spring.spring.cell)[axis] < computed[axis] {
                    own.push(spring);
                } else {
                    beyond.entry(spring.spring.cell).or_default().push(spring);
                }
            }
            let known: Vec<_> = beyond.iter().map(|(cell, all)| (*cell, all[0].condition)).collect();
            let mut images = room_for(own.len())?;
            for spring in &own {
                let mut image = spring.mirrored(grid, axis);
                image.condition = match beyond.get_mut(&image.spring.cell).filter(|there| !there.is_empty()) {
                    Some(there) => there.swap_remove(image.most_alike(there)).condition,
                    None => nearest(grid.cells, image.spring.cell, &known).unwrap_or(image.condition),
                };
                images.push(image);
            }
            make_room(&mut own, images.len())?;
            own.extend(images);
            self.springs = own;
        }
        Ok(self)
    }

    /// Nodes that are `fixed` now and were not `before`, as an image of theirs is: the closest support has them, or all that
    /// are as close.
    pub(super) fn hold_more(&mut self, before: &[bool], fixed: &[bool], points: &[Vec3]) -> Result<(), JobError> {
        let mut found: Vec<(usize, usize)> = vec![];
        for i in (0..fixed.len()).filter(|i| fixed[*i] && !before[*i]) {
            let at = points[i / 3];
            let off = |act: &Act| match &act.on {
                On::Fixed(nodes) => {
                    let held = nodes.iter().filter(|(_, _, held)| held[i % 3]);
                    held.map(|(_, place, _)| length(sub(*place, at)))
                        .fold(f64::INFINITY, f64::min)
                }
                _ => f64::INFINITY,
            };
            let mut all = room_for(self.all.len())?;
            all.extend(self.all.iter().map(off));
            let least = all.iter().copied().fold(f64::INFINITY, f64::min);
            for (n, _) in all.iter().enumerate().filter(|(_, off)| **off <= least * AS_CLOSE) {
                push(&mut found, (n, i))?;
            }
        }
        for (n, i) in found {
            let On::Fixed(nodes) = &mut self.all[n].on else {
                continue;
            };
            let node = (i / 3) as u32;
            let own = nodes.iter().position(|(own, ..)| *own == node).unwrap_or(nodes.len());
            if own == nodes.len() {
                push(nodes, (node, points[i / 3], [false; 3]))?;
            }
            nodes[own].2[i % 3] = true;
        }
        Ok(())
    }

    /// The same for a mesh of which a share is computed. Where a spring hardly gives, the wrong triangles would answer with
    /// large forces. `cell` as in [`Acts::add_new_springs`].
    pub(super) fn unfolded(
        mut self,
        folded: &Folded,
        cell: impl Fn(usize) -> ([u32; 8], [Vec3; 8], f64),
    ) -> Result<Self, JobError> {
        let mut own: BTreeMap<usize, Vec<Spring>> = BTreeMap::new();
        let mut there: BTreeMap<usize, Vec<Spring>> = BTreeMap::new();
        let mut all = room_for(self.springs.len())?;
        for spring in self.springs {
            let number = spring.spring.cell;
            if folded.computed_cell(number).1 {
                own.entry(number).or_default().push(spring.clone());
                all.push(spring);
            } else {
                there.entry(number).or_default().push(spring);
            }
        }
        let known: Vec<_> = there.values().map(|all| (all[0].places[0], all[0].condition)).collect();
        for (number, from, turn) in folded.beyond() {
            let Some(own) = own.get(&from) else {
                continue;
            };
            let there = there.entry(number).or_default();
            make_room(&mut all, own.len())?;
            for spring in own {
                let mut image = spring.unfolded(folded, turn, number, cell(number));
                image.condition = if there.is_empty() {
                    let off = |place: &Vec3| length(sub(*place, image.places[0]));
                    let nearest = known.iter().min_by(|a, b| off(&a.0).total_cmp(&off(&b.0)));
                    nearest.map_or(image.condition, |(_, condition)| *condition)
                } else {
                    there.swap_remove(image.most_alike(there)).condition
                };
                all.push(image);
            }
        }
        self.springs = all;
        Ok(self)
    }

    /// `level` as in [`Optimization::solid`](topo_core::opt::Optimization::solid); `contact` says which of the computed
    /// contacts hold. Forces that do not belong to this `load` are 0.
    pub(crate) fn effects(
        &self,
        on: &impl Solved,
        level: f64,
        contact: &[bool],
        load: usize,
    ) -> Result<Vec<Effect>, JobError> {
        let acts = |n: &usize| self.together.get(load).is_none_or(|load| load.contains(n));
        let holds = self.holding(on, contact)?;
        let mut sums = vec![([0.0; 3], [0.0; 3]); self.all.len()];
        let mut pull = |condition: usize, place: Vec3, force: Vec3| {
            let (sum, moment) = &mut sums[condition];
            *sum = add(*sum, force);
            *moment = add(*moment, cross(sub(place, self.all[condition].center), force));
        };
        // What the fixed nodes have to hold: what the material answers there less all else that acts on them, shared by the
        // conditions that hold the same component.
        let mut fixed: BTreeMap<u32, ([f64; 3], [f64; 3])> = BTreeMap::new();
        for act in &self.all {
            if let On::Fixed(nodes) = &act.on {
                for (node, _, held) in nodes {
                    let (_, count) = fixed
                        .entry(*node)
                        .or_insert_with(|| (on.answer(*node as usize), [0.0; 3]));
                    (0..3).filter(|c| held[*c]).for_each(|c| count[c] += 1.0);
                }
            }
        }
        for (_, act) in self.all.iter().enumerate().filter(|(n, _)| acts(n)) {
            for (node, force) in act.on.forces() {
                if let Some((left, _)) = fixed.get_mut(&node) {
                    *left = sub(*left, force);
                }
            }
        }
        for (spring, holds) in self.springs.iter().zip(holds) {
            let nodes = spring.nodes.map(|n| n as usize);
            let (density, u) = (nodes.map(|n| on.density(n)), nodes.map(|n| on.displacement(n)));
            let forces = pull_on_solid(&spring.spring, self.young, spring.edge, level, density, u);
            let holds = holds.unwrap_or_else(|| {
                let sum = forces.iter().fold([0.0; 3], |sum, f| add(sum, *f));
                // The part pushes along `push` where the contact answers the other way.
                spring
                    .push
                    .is_none_or(|push| (0..3).map(|c| push[c] * sum[c]).sum::<f64>() < 0.0)
            });
            for ((node, place), force) in spring.nodes.iter().zip(spring.places).zip(forces) {
                let force = scale(force, if holds { 1.0 } else { LOOSE });
                pull(spring.condition as usize, place, force);
                if let Some((left, _)) = fixed.get_mut(node) {
                    *left = sub(*left, force);
                }
            }
        }
        for (condition, act) in self.all.iter().enumerate() {
            match &act.on {
                On::Fixed(nodes) => {
                    for (node, place, held) in nodes {
                        let (left, count) = fixed[node];
                        let share = |c: usize| if held[c] { left[c] / count[c] } else { 0.0 };
                        pull(condition, *place, [share(0), share(1), share(2)]);
                    }
                }
                On::Nodes(springs) => {
                    for (node, place, stiffness) in springs {
                        let u = on.displacement(*node as usize);
                        pull(condition, *place, [0, 1, 2].map(|c| -stiffness[c] * u[c]));
                    }
                }
                On::Nothing | On::Load { .. } | On::Weight(_) | On::Faces => {}
            }
        }
        let of = |(n, act): (usize, &Act)| {
            let (force, moment) = sums[n];
            let center = act.center;
            match &act.on {
                On::Nothing | On::Weight(_) => Effect::None,
                On::Load { weights, force, .. } => {
                    let mean = weights.iter().fold([0.0; 3], |sum, (node, weight)| {
                        add(sum, scale(on.displacement(*node as usize), *weight))
                    });
                    Effect::Moved {
                        center,
                        displacement: mean,
                        force: if acts(&n) { *force } else { [0.0; 3] },
                    }
                }
                On::Faces | On::Fixed(_) | On::Nodes(_) => Effect::Holds { center, force, moment },
            }
        };
        Ok(self.all.iter().enumerate().map(of).collect())
    }

    /// For each spring whether it holds; `None` where only its force can tell. A contact beyond a plane does what the one
    /// in the computed cell does that comes at the same turn there.
    fn holding(&self, on: &impl Solved, contact: &[bool]) -> Result<Vec<Option<bool>>, JobError> {
        let mut turns: BTreeMap<usize, usize> = BTreeMap::new();
        let mut computed: BTreeMap<(usize, usize), bool> = BTreeMap::new();
        let mut contact = contact.iter();
        let mut places = room_for(self.springs.len())?;
        for Spring { spring, push, .. } in &self.springs {
            if push.is_none() {
                places.push(None);
                continue;
            }
            let turn = turns.entry(spring.cell).or_insert(0);
            *turn += 1;
            let (cell, is_computed) = on.cell(spring.cell);
            if is_computed && let Some(holds) = contact.next() {
                computed.insert((cell, *turn), *holds);
            }
            places.push(Some((cell, *turn)));
        }
        let mut all = room_for(places.len())?;
        all.extend(
            places
                .iter()
                .map(|place| place.map_or(Some(true), |place| computed.get(&place).copied())),
        );
        Ok(all)
    }
}

/// Refuses loads, each the numbers of the conditions that act together, that leave out a force or name what is none.
pub(crate) fn refuse_loads(
    conditions: usize,
    is_force: impl Fn(usize) -> bool,
    is_weight: impl Fn(usize) -> bool,
    together: &[Vec<usize>],
) -> Result<(), JobError> {
    for (n, load) in together.iter().enumerate() {
        if let Some(other) = load.iter().find(|n| !is_force(**n) && !is_weight(**n)) {
            return bad(format!(
                "load {}: condition {} is no force, or one of zero",
                n + 1,
                other + 1
            ));
        }
    }
    let mut forces = (0..conditions).filter(|n| is_force(*n));
    match forces.find(|n| !together.is_empty() && !together.iter().any(|load| load.contains(n))) {
        Some(idle) => bad(format!("condition {} (force) belongs to no load", idle + 1)),
        None => Ok(()),
    }
}

impl Spring {
    fn mirrored(&self, grid: &Grid, axis: usize) -> Self {
        let mut at = place(grid.cells, self.spring.cell);
        at[axis] = grid.cells[axis] - 1 - at[axis];
        let cell = number(grid.cells, at);
        let matrix = self.spring.matrix();
        let (nodes, places, edge) = corners_of(grid, cell);
        Self {
            condition: self.condition,
            spring: FaceSpring {
                cell,
                shape: PAIRS.map(|(i, j)| matrix[i ^ (1 << axis)][j ^ (1 << axis)]),
                ..self.spring
            },
            push: self.push.map(|push| Turn::mirror(axis).vector(push)),
            nodes,
            places,
            edge,
        }
    }

    /// In the cell with this number, whose corners may come in another order.
    fn unfolded(
        &self,
        folded: &Folded,
        turn: Turn,
        number: usize,
        (nodes, places, edge): ([u32; 8], [Vec3; 8], f64),
    ) -> Self {
        // Nodes that stand for missing corners come last, and their part of the matrix is 0.
        let mut left: Vec<usize> = (0..8).collect();
        let from = nodes.map(|node| {
            let is_image = |i: &usize| folded.computed_node(self.nodes[*i]) == folded.computed_node(node);
            left.remove(left.iter().position(is_image).unwrap_or(0))
        });
        let matrix = self.spring.matrix();
        Self {
            condition: self.condition,
            spring: FaceSpring {
                cell: number,
                shape: PAIRS.map(|(i, j)| matrix[from[i]][from[j]]),
                stiffness: turn.along_axes(self.spring.stiffness),
            },
            push: self.push.map(|push| turn.vector(push)),
            nodes,
            places,
            edge,
        }
    }

    fn most_alike(&self, others: &[Self]) -> usize {
        let unlike = |other: &Self| {
            let shapes = self.spring.shape.iter().zip(other.spring.shape);
            let differs =
                self.spring.stiffness != other.spring.stiffness || self.push.is_some() != other.push.is_some();
            (differs, shapes.map(|(a, b)| (a - b).abs()).sum::<f64>())
        };
        let each = others.iter().map(unlike).enumerate();
        each.min_by(|(_, a), (_, b)| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))
            .map_or(0, |(n, _)| n)
    }
}

/// The condition in the cell that is closest to this one
fn nearest(cells: [usize; 3], cell: usize, known: &[(usize, u32)]) -> Option<u32> {
    let at = place(cells, cell);
    let far = |other: usize| {
        let there = place(cells, other);
        (0..3).map(|d| at[d].abs_diff(there[d]).pow(2)).sum::<usize>()
    };
    known
        .iter()
        .min_by_key(|(other, _)| far(*other))
        .map(|(_, condition)| *condition)
}

/// The nodes and places of the corners of a cell, and its longest edge
pub(super) fn corners_of(grid: &Grid, cell: usize) -> ([u32; 8], [Vec3; 8], f64) {
    let at = place(grid.cells, cell);
    let corner = |c: usize| [0, 1, 2].map(|d| at[d] + (c >> d & 1));
    (
        std::array::from_fn(|c| number(grid.cells.map(|n| n + 1), corner(c)) as u32),
        std::array::from_fn(|c| {
            let corner = corner(c);
            [0, 1, 2].map(|d| grid.origin[d] + grid.size[d] * corner[d] as f64)
        }),
        grid.size.iter().fold(0.0, |most: f64, h| most.max(*h)),
    )
}

/// The center of the faces that a condition acts on
pub(super) fn center(one: &Checked<'_>, shape: &Shape) -> Vec3 {
    let (mut sum, mut all) = ([0.0; 3], 0.0);
    for [a, b, c] in one.corners(shape) {
        let twice = length(cross(sub(b, a), sub(c, a)));
        sum = add(sum, scale(add(add(a, b), c), twice / 3.0));
        all += twice;
    }
    scale(sum, 1.0 / all)
}

/// For what `value` puts on the nodes with these weights
pub(super) fn load(mut weights: Vec<(u32, f64)>, value: [f64; 3]) -> On {
    weights.sort_by_key(|w| w.0);
    weights.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 += next.1;
        }
        same
    });
    let all: f64 = weights.iter().map(|w| w.1).sum();
    weights.iter_mut().for_each(|w| w.1 /= all);
    On::Load {
        weights,
        force: scale(value, all),
        turning: vec![],
    }
}

impl On {
    /// Of a load, whose place is beside its faces: with the moment as well. `place_of` gives that of a node, `place` names the
    /// condition in an error.
    pub(super) fn acting_at(mut self, at: Vec3, place_of: impl Fn(u32) -> Vec3, place: &str) -> Result<Self, JobError> {
        if let Self::Load {
            weights,
            force,
            turning,
        } = &mut self
        {
            *turning = lever::turning(weights, place_of, *force, at, place)?;
        }
        Ok(self)
    }

    /// Of a load, by node
    fn forces(&self) -> impl Iterator<Item = (u32, Vec3)> + '_ {
        let (weights, force, turning): (&[_], _, &[_]) = match self {
            Self::Load {
                weights,
                force,
                turning,
            } => (weights, *force, turning),
            _ => (&[], [0.0; 3], &[]),
        };
        let more = turning.iter().copied().chain(std::iter::repeat([0.0; 3]));
        let each = move |((node, weight), more): (&(u32, f64), Vec3)| (*node, add(scale(force, *weight), more));
        weights.iter().zip(more).map(each)
    }

    /// Adds them to three values per node.
    pub(super) fn add_to(&self, load: &mut [f64]) {
        for (node, force) in self.forces() {
            for (to, force) in load[3 * node as usize..].iter_mut().zip(force) {
                *to += force;
            }
        }
    }
}
