//! Designs that look the same after a mirroring or a quarter turn about the middle of their grid. Where the loads and
//! supports do as well, only half of the grid needs to be computed.

use crate::discretization::{Grid, number, place};
use crate::job::{JobError, room_for, try_vec};
use crate::problem::{Contact, FaceSpring, Problem, Zone};

/// Two values closer than this share of the largest one are the same: they are sums of the same numbers in another order.
const SAME_VALUE: f64 = 1e-9;

/// What a turn makes of the loads of a problem whose supports fall onto themselves. Either way the design may fall onto
/// itself as well: with all loads reversed all displacements are, and the energy stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loads {
    Kept,
    Reversed,
}

impl Loads {
    fn other(self) -> Self {
        match self {
            Self::Kept => Self::Reversed,
            Self::Reversed => Self::Kept,
        }
    }

    /// What a turn that keeps the axes makes of a force along one of them
    pub(crate) fn along(axis: usize, turn: Turn) -> Self {
        if turn.flip[axis] { Self::Reversed } else { Self::Kept }
    }

    /// Of the image of a force, a displacement or a direction
    pub fn of(self, image: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Kept => image,
            Self::Reversed => image.map(|x| -x),
        }
    }
}

/// Along x, y and z: what goes on beyond the end of a grid as the image of what is before it
pub type Mirrored = [Option<Loads>; 3];

/// All combinations of what the same planes may make of a movement, this one first
pub(crate) fn all_kinds(first: Mirrored) -> Vec<Mirrored> {
    let mut all = vec![first];
    for axis in (0..3).filter(|d| first[*d].is_some()) {
        for n in 0..all.len() {
            let mut other = all[n];
            other[axis] = other[axis].map(Loads::other);
            all.push(other);
        }
    }
    all
}

/// The entry for a load, where there is one for each or a single one for all
pub(crate) fn of_load<T>(entries: &[T], load: usize) -> &T {
    &entries[if entries.len() == 1 { 0 } else { load }]
}

/// A map of space that lays a box of cubes over itself and leaves its middle where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Turn {
    /// Which coordinate of a place becomes x, y and z of its image…
    from: [usize; 3],
    /// …and whether it is mirrored on the way.
    flip: [bool; 3],
}

impl Turn {
    pub const SAME: Self = Self {
        from: [0, 1, 2],
        flip: [false; 3],
    };

    pub fn mirror(axis: usize) -> Self {
        let mut turn = Self::SAME;
        turn.flip[axis] = true;
        turn
    }

    /// Across the plane in which the coordinates along the two axes are equal, or with `opposite` in which one is minus
    /// the other.
    pub fn diagonal([a, b]: [usize; 2], opposite: bool) -> Self {
        let mut turn = Self::SAME;
        turn.from.swap(a, b);
        (turn.flip[a], turn.flip[b]) = (opposite, opposite);
        turn
    }

    pub fn quarter(axis: usize) -> Self {
        let [a, b] = [(axis + 1) % 3, (axis + 2) % 3];
        let mut turn = Self::diagonal([a, b], false);
        turn.flip[a] = true;
        turn
    }

    /// Across the planes normal to these axes
    fn mirrors(flip: [bool; 3]) -> Self {
        Self { flip, ..Self::SAME }
    }

    /// What one that [keeps the axes](Turn::keeps_axes) makes of a movement of this kind
    pub(crate) fn under(self, kind: &Mirrored) -> Loads {
        let reverses = |d: &usize| self.flip[*d] && kind[*d] == Some(Loads::Reversed);
        if (0..3).filter(reverses).count() % 2 == 1 {
            Loads::Reversed
        } else {
            Loads::Kept
        }
    }

    fn then(self, next: Self) -> Self {
        Self {
            from: next.from.map(|d| self.from[d]),
            flip: std::array::from_fn(|d| next.flip[d] != self.flip[next.from[d]]),
        }
    }

    pub(crate) fn back(self) -> Self {
        let mut back = Self::SAME;
        for d in 0..3 {
            back.from[self.from[d]] = d;
            back.flip[self.from[d]] = self.flip[d];
        }
        back
    }

    /// Across a plane
    pub fn is_mirror(self) -> bool {
        let kept = |d: &usize| self.from[*d] == *d;
        let along: i32 = (0..3).filter(kept).map(|d| if self.flip[d] { -1 } else { 1 }).sum();
        along == 1 && self.then(self) == Self::SAME
    }

    /// The image of a vector, or of a place seen from the middle.
    pub fn vector(self, v: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|d| {
            if self.flip[d] {
                -v[self.from[d]]
            } else {
                v[self.from[d]]
            }
        })
    }

    /// The image of a value per axis, whichever way that points.
    pub fn along_axes<T: Copy>(self, values: [T; 3]) -> [T; 3] {
        self.from.map(|d| values[d])
    }

    /// The axis onto which `axis` falls, and whether it then points the other way.
    pub fn axis(self, axis: usize) -> (usize, bool) {
        let to = (0..3).find(|d| self.from[*d] == axis).unwrap_or(axis);
        (to, self.flip[to])
    }

    pub fn keeps_axes(self) -> bool {
        self.from == Self::SAME.from
    }

    /// Of a cell or node among `count` of them along x, y and z.
    fn place(self, count: [usize; 3], at: [usize; 3]) -> [usize; 3] {
        std::array::from_fn(|d| {
            let i = at[self.from[d]];
            if self.flip[d] { count[d] - 1 - i } else { i }
        })
    }

    /// `None` if the loads or supports on the nodes of a grid do not fall onto themselves. Zones do not count: each
    /// is joined with its image. Also `None` with springs on faces, contacts or forces of uncertain direction.
    pub fn loads(self, grid: &Grid, problem: &Problem) -> Option<Loads> {
        let count = grid.cells.map(|c| c + 1);
        if !self.keeps_grid(grid)
            || !(problem.face_springs.is_empty() && problem.contacts.is_empty() && problem.turning.is_empty())
        {
            return None;
        }
        let image = |node: usize| number(count, self.place(count, place(count, node)));
        let same = |values: &[f64], turned: &dyn Fn([f64; 3]) -> [f64; 3]| {
            let near = SAME_VALUE * values.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
            let values = values.as_chunks::<3>().0;
            values.iter().enumerate().all(|(node, value)| {
                let there = values[image(node)];
                turned(*value).iter().zip(there).all(|(a, b)| (a - b).abs() <= near)
            })
        };
        let same_vector = |a: [f64; 3], b: [f64; 3]| {
            let near = SAME_VALUE * b.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
            a.iter().zip(b).all(|(a, b)| (a - b).abs() <= near)
        };
        let fixed = problem.fixed.as_chunks::<3>().0;
        let held = same(&problem.springs, &|k| self.along_axes(k))
            && fixed
                .iter()
                .enumerate()
                .all(|(node, held)| self.along_axes(*held) == fixed[image(node)]);
        let become_of = |loads: &Loads| {
            let turned = |f| loads.of(self.vector(f));
            let mut loads = problem.load.chunks_exact(3 * grid.node_count());
            loads.all(|load| same(load, &turned))
                && same(&problem.output, &turned)
                && problem.body_force.iter().all(|f| same_vector(turned(*f), *f))
        };
        [Loads::Kept, Loads::Reversed]
            .into_iter()
            .find(become_of)
            .filter(|_| held)
    }

    pub fn keeps_grid(self, grid: &Grid) -> bool {
        self.keeps_box(|a, b| grid.cells[a] == grid.cells[b] && grid.size[a] == grid.size[b])
    }

    pub fn keeps_box(self, equal: impl Fn(usize, usize) -> bool) -> bool {
        (0..3).all(|d| self.from[d] == d || equal(d, self.from[d]))
    }
}

/// A turn that a free mesh falls onto itself after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image {
    pub turn: Turn,
    /// `None` if the loads or supports do not fall onto themselves.
    pub loads: Option<Loads>,
}

impl Image {
    const SAME: Self = Self {
        turn: Turn::SAME,
        loads: Some(Loads::Kept),
    };

    /// All that these make when they follow one another, the one that changes nothing first.
    pub(crate) fn all(of: &[Self]) -> Vec<Self> {
        let mut all = vec![Self::SAME];
        let mut next = 0;
        while next < all.len() {
            for image in of {
                let more = all[next].then(*image);
                if all.iter().all(|i| i.turn != more.turn) {
                    all.push(more);
                }
            }
            next += 1;
        }
        all
    }

    pub(crate) fn then(self, next: Self) -> Self {
        let both = self.loads.zip(next.loads);
        Self {
            turn: self.turn.then(next.turn),
            loads: both.map(|(a, b)| if a == b { Loads::Kept } else { Loads::Reversed }),
        }
    }

    pub(crate) fn back(self) -> Self {
        Self {
            turn: self.turn.back(),
            ..self
        }
    }

    /// Of a displacement, or of a force that causes one
    pub(crate) fn vector(self, v: [f64; 3]) -> [f64; 3] {
        self.loads.unwrap_or(Loads::Kept).of(self.turn.vector(v))
    }
}

/// A node on one or several planes that the computed share of a mesh ends at.
#[derive(Clone, Debug, PartialEq)]
pub struct Images {
    pub node: u32,
    /// All that leave it where it is.
    pub all: Vec<Image>,
}

/// What a design shall look the same after.
#[derive(Clone, Debug, PartialEq)]
pub struct Symmetry {
    /// All that the chosen turns make when they follow one another.
    turns: Vec<Turn>,
    /// The axes along which only the half with the smaller coordinates is computed.
    halved: [bool; 3],
    /// Those of them whose mirroring reverses the loads: for each load, or once for all of them
    reversed: Vec<[bool; 3]>,
    /// See [`Symmetry::moving`].
    moving: Option<[Loads; 3]>,
    /// As from [`Symmetry::with_all_kinds`]
    pub(crate) has_all_kinds: bool,
}

impl Symmetry {
    /// `halved` may hold only for a chosen mirroring that keeps the loads and supports.
    pub fn new(chosen: &[Turn], halved: [bool; 3]) -> Self {
        let mut turns = vec![Turn::SAME];
        let mut next = 0;
        while next < turns.len() {
            for turn in chosen {
                let more = turns[next].then(*turn);
                if !turns.contains(&more) {
                    turns.push(more);
                }
            }
            next += 1;
        }
        let halved = [0, 1, 2].map(|d| halved[d] && chosen.contains(&Turn::mirror(d)));
        Self {
            turns,
            halved,
            reversed: vec![[false; 3]],
            moving: None,
            has_all_kinds: false,
        }
    }

    /// The halved axes whose mirroring [reverses](Loads::Reversed) the loads: one entry for all of them or one for each
    pub fn with_reversed(self, reversed: Vec<[bool; 3]>) -> Self {
        Self { reversed, ..self }
    }

    /// The part also moves in ways that are not symmetric, and these are looked at on the share as well: a job has them as its
    /// [kinds](crate::opt::Optimization::kinds) of movements.
    pub fn with_all_kinds(self) -> Self {
        Self {
            has_all_kinds: true,
            ..self
        }
    }

    /// The computed share for itself, for forces other than the loads: beyond each halved axis their image acts, kept or
    /// reversed as given here, whatever the loads do. Every force is the sum of such ones.
    pub fn moving(self, like: [Loads; 3]) -> Self {
        Self {
            moving: Some(like),
            ..self
        }
    }

    /// Whether nothing is known of the whole, as with [`Symmetry::moving`].
    pub fn is_share_alone(&self) -> bool {
        self.moving.is_some()
    }

    /// How often the whole has what is computed.
    pub fn copies(&self) -> usize {
        1 << self.halved.iter().filter(|h| **h).count()
    }

    /// What lies beyond the end of the computed grid along each axis: nothing, or its image as under these loads. For each
    /// load, or once for all of them. With `turning` forces of uncertain direction: for the load as entered, then for a force along x, y and z.
    pub(crate) fn mirrored(&self, turning: bool) -> Vec<Mirrored> {
        let of = |load| std::array::from_fn(|d| self.halved[d].then(|| self.movement(load, d)));
        let mut all: Vec<Mirrored> = (0..self.reversed.len()).map(of).collect();
        if turning && !self.is_share_alone() {
            let along = |axis| std::array::from_fn(|d| self.halved[d].then(|| Loads::along(axis, Turn::mirror(d))));
            all.extend((0..3).map(along));
        }
        all
    }

    fn loads(&self, load: usize, axis: usize) -> Loads {
        if of_load(&self.reversed, load)[axis] {
            Loads::Reversed
        } else {
            Loads::Kept
        }
    }

    fn movement(&self, load: usize, axis: usize) -> Loads {
        self.moving.map_or_else(|| self.loads(load, axis), |like| like[axis])
    }

    /// The displacement under a load on the other side of a halved axis, as [`Symmetry::unfold`] needs it
    pub fn displacement(&self, u: [f64; 3], axis: usize, load: usize) -> [f64; 3] {
        self.movement(load, axis).of(Turn::mirror(axis).vector(u))
    }

    pub fn is_halved(&self) -> bool {
        self.copies() > 1
    }

    fn check(&self, grid: &Grid) -> Result<(), JobError> {
        if !self.turns.iter().all(|turn| turn.keeps_grid(grid)) {
            return Err(JobError::BadInput(
                "a design with this symmetry needs as many cells in one direction as in the other".into(),
            ));
        }
        if (0..3).any(|d| self.halved[d] && !grid.cells[d].is_multiple_of(2)) {
            return Err(JobError::BadInput(
                "a grid that is computed by half needs an even number of cells".into(),
            ));
        }
        Ok(())
    }

    /// A zone counts for all its images, solid before void.
    pub fn join_zones(&self, grid: &Grid, zones: &mut [Zone]) -> Result<(), JobError> {
        self.check(grid)?;
        let orbits = orbits(&self.turns, grid.cells, grid.cells)?;
        let mut joined = try_vec(Zone::Free, orbits.len())?;
        for (first, zone) in orbits.iter().zip(&*zones) {
            let all = &mut joined[*first as usize];
            if *all != Zone::Solid && *zone != Zone::Free {
                *all = *zone;
            }
        }
        for (first, zone) in orbits.iter().zip(zones) {
            *zone = joined[*first as usize];
        }
        Ok(())
    }

    /// The half, quarter or eighth of the problem that is computed. What two halves have in common only nearly, because
    /// the triangles of a surface differ, becomes their mean. Each force of uncertain direction has to fall onto itself.
    pub(crate) fn reduce(
        &self,
        grid: &Grid,
        inside: &mut Vec<[f32; 8]>,
        problem: &mut Problem,
    ) -> Result<Grid, JobError> {
        self.join_zones(grid, &mut problem.zones)?;
        let carried = problem.swinging.iter_mut().flat_map(|swinging| &mut swinging.carried);
        for (node, _) in carried.flat_map(|one| &mut one.shares) {
            *node = self.computed_node(grid.cells, *node as usize).0 as u32;
        }
        let mut half = *grid;
        for axis in (0..3).filter(|d| self.halved[*d]) {
            half = halve(&half, axis, &|load| self.loads(load, axis), inside, problem)?;
        }
        Ok(half)
    }

    /// For each computed cell, the first one that must have the same density; empty if no two of them must.
    pub(crate) fn orbits(&self, grid: &Grid) -> Result<Vec<u32>, JobError> {
        if self.turns.len() == self.copies() {
            return Ok(vec![]);
        }
        orbits(&self.turns, grid.cells, self.computed(grid.cells))
    }

    /// How many of the cells of a grid are computed, along x, y and z.
    pub fn computed(&self, cells: [usize; 3]) -> [usize; 3] {
        std::array::from_fn(|d| if self.halved[d] { cells[d] / 2 } else { cells[d] })
    }

    /// From the computed nodes to all nodes of the whole grid. `mirrored` gives the value on the other side of a plane
    /// normal to an axis.
    pub fn unfold<'a, T: Copy>(
        &self,
        grid: &Grid,
        values: &'a [T],
        mirrored: impl Fn(T, usize) -> T + 'a,
    ) -> impl ExactSizeIterator<Item = T> + 'a {
        let cells = grid.cells;
        let of = self.clone();
        (0..grid.node_count()).map(move |node| {
            let (own, beyond) = of.computed_node(cells, node);
            (0..3).filter(|d| beyond[*d]).fold(values[own], &mirrored)
        })
    }

    /// The computed node that stands for this one of the whole grid, and beyond which of the halved axes that lies.
    pub fn computed_node(&self, cells: [usize; 3], node: usize) -> (usize, [bool; 3]) {
        fold(cells.map(|c| c + 1), self.computed(cells).map(|c| c + 1), node)
    }

    pub fn computed_cell(&self, cells: [usize; 3], cell: usize) -> (usize, [bool; 3]) {
        fold(cells, self.computed(cells), cell)
    }

    /// The computed node that stands for this one of the whole grid, and what lays it there
    pub(crate) fn image_of(&self, cells: [usize; 3], node: u32) -> (u32, Turn) {
        let (own, beyond) = self.computed_node(cells, node as usize);
        (own as u32, Turn::mirrors(beyond))
    }
}

/// Cells or nodes beyond the `computed` ones among `count` along x, y and z are mirrored back.
fn fold(count: [usize; 3], computed: [usize; 3], one: usize) -> (usize, [bool; 3]) {
    let mut at = place(count, one);
    let beyond = std::array::from_fn(|d| at[d] >= computed[d]);
    for d in 0..3 {
        at[d] = if beyond[d] { count[d] - 1 - at[d] } else { at[d] };
    }
    (number(computed, at), beyond)
}

/// For each of the `computed` cells at the low end of `cells`, the first one onto which one of the turns lays it.
fn orbits(turns: &[Turn], cells: [usize; 3], computed: [usize; 3]) -> Result<Vec<u32>, JobError> {
    let mut first = try_vec(0, computed.iter().product())?;
    for (cell, first) in first.iter_mut().enumerate() {
        let images = turns.iter().map(|turn| {
            let mut at = turn.place(cells, place(computed, cell));
            for d in 0..3 {
                if at[d] >= computed[d] {
                    at[d] = cells[d] - 1 - at[d];
                }
            }
            number(computed, at) as u32
        });
        *first = images.fold(cell as u32, u32::min);
    }
    Ok(first)
}

/// Gives all cells with the same first one their mean value.
pub(crate) fn average(orbits: &[u32], values: &mut [f64]) -> Result<(), JobError> {
    let mut sums = try_vec((0.0, 0u32), values.len())?;
    for (first, value) in orbits.iter().zip(&*values) {
        let (sum, count) = &mut sums[*first as usize];
        *sum += value;
        *count += 1;
    }
    for (first, value) in orbits.iter().zip(values) {
        let (sum, count) = sums[*first as usize];
        *value = sum / f64::from(count);
    }
    Ok(())
}

/// Leaves the half with the smaller coordinates along `axis`. On the plane between both, a node carries half of its load.
/// `loads` says what the mirroring makes of the load with a number. What the plane holds is up to the solver.
fn halve(
    grid: &Grid,
    axis: usize,
    loads: &dyn Fn(usize) -> Loads,
    inside: &mut Vec<[f32; 8]>,
    problem: &mut Problem,
) -> Result<Grid, JobError> {
    let mut half = *grid;
    half.cells[axis] /= 2;
    let cells = half.cells;
    let mirror = Turn::mirror(axis);
    let whole = |at: [usize; 3]| (number(grid.cells, at), number(grid.cells, mirror.place(grid.cells, at)));

    if !inside.is_empty() {
        let mut shares = room_for(half.cell_count())?;
        shares.extend((0..half.cell_count()).map(|cell| {
            let (own, other) = whole(place(cells, cell));
            std::array::from_fn(|eighth| 0.5 * (inside[own][eighth] + inside[other][eighth ^ 1 << axis]))
        }));
        *inside = shares;
    }
    let mut zones = room_for(half.cell_count())?;
    zones.extend((0..half.cell_count()).map(|cell| problem.zones[whole(place(cells, cell)).0]));
    problem.zones = zones;

    let (count, all) = (cells.map(|c| c + 1), grid.cells.map(|c| c + 1));
    let nodes = half.node_count();
    // A load, or the weights of an output
    let halved = |values: &[f64], loads: Loads| -> Result<Vec<f64>, JobError> {
        let values = values.as_chunks::<3>().0;
        let mut half = try_vec([0.0; 3], if values.is_empty() { 0 } else { nodes })?;
        for (node, half) in half.iter_mut().enumerate() {
            let at = place(count, node);
            let (own, other) = (number(all, at), number(all, mirror.place(all, at)));
            let images = loads.of(mirror.vector(values[other]));
            // On the plane both are the same node, of which this half has one half.
            let share = if at[axis] == cells[axis] { 0.25 } else { 0.5 };
            *half = std::array::from_fn(|c| share * (values[own][c] + images[c]));
        }
        Ok(half.into_flattened())
    };
    let mut halves = room_for(problem.load.len())?;
    for (n, load) in problem.load.chunks_exact(3 * grid.node_count()).enumerate() {
        halves.extend(halved(load, loads(n))?);
    }
    problem.load = halves;
    problem.output = halved(&problem.output, loads(0))?;
    for turning in &mut problem.turning {
        let mut spread = room_for(nodes)?;
        spread.extend((0..nodes).map(|node| {
            let at = place(count, node);
            let share = if at[axis] == cells[axis] { 0.25 } else { 0.5 };
            share * (turning.spread[number(all, at)] + turning.spread[number(all, mirror.place(all, at))])
        }));
        turning.spread = spread;
    }
    // One that acts with every load goes on as all of them do.
    for (n, force) in problem.body_force.iter_mut().enumerate() {
        let image = loads(n).of(mirror.vector(*force));
        *force = std::array::from_fn(|c| 0.5 * (force[c] + image[c]));
    }
    problem.weightless.retain_mut(|cell| {
        let at = place(grid.cells, *cell);
        *cell = number(cells, at);
        at[axis] < cells[axis]
    });
    if !problem.spared.is_empty() {
        let mut spared = room_for(nodes)?;
        spared.extend((0..nodes).map(|node| problem.spared[number(all, place(count, node))]));
        problem.spared = spared;
    }
    let mut fixed = try_vec([false; 3], nodes)?;
    let mut springs = try_vec([0.0; 3], if problem.springs.is_empty() { 0 } else { nodes })?;
    for (node, fixed) in fixed.iter_mut().enumerate() {
        let at = place(count, node);
        let on_plane = at[axis] == cells[axis];
        let own = number(all, at);
        *fixed = problem.fixed.as_chunks::<3>().0[own];
        if let Some(spring) = springs.get_mut(node) {
            let share = if on_plane { 0.5 } else { 1.0 };
            *spring = problem.springs.as_chunks::<3>().0[own].map(|k| share * k);
        }
    }
    problem.fixed = fixed.into_flattened();
    problem.springs = springs.into_flattened();

    let keep = |spring: &mut FaceSpring| {
        let at = place(grid.cells, spring.cell);
        let kept = at[axis] < cells[axis];
        if kept {
            spring.cell = number(cells, at);
        }
        kept
    };
    problem.face_springs.retain_mut(keep);
    problem.contacts.retain_mut(|Contact { spring, .. }| keep(spring));
    Ok(half)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_make_the_groups_they_should() {
        let count = |chosen: &[Turn]| Symmetry::new(chosen, [false; 3]).turns.len();
        assert_eq!(count(&[]), 1);
        assert_eq!(count(&[Turn::mirror(0)]), 2);
        assert_eq!(count(&[Turn::mirror(0), Turn::mirror(2)]), 4);
        assert_eq!(count(&[Turn::quarter(1)]), 4);
        assert_eq!(count(&[Turn::quarter(2), Turn::mirror(0)]), 8);
        assert_eq!(count(&[Turn::diagonal([0, 1], true)]), 2);
        assert_eq!(count(&[Turn::quarter(0), Turn::quarter(1), Turn::mirror(0)]), 48);
    }

    #[test]
    fn a_turn_moves_places_as_it_moves_vectors() {
        let turn = Turn::quarter(2).then(Turn::mirror(0));
        // x becomes y and y becomes -x; then x is mirrored.
        assert_eq!(turn.vector([1.0, 2.0, 3.0]), [2.0, 1.0, 3.0]);
        assert_eq!(turn, Turn::diagonal([0, 1], false));
        assert_eq!(Turn::quarter(2).place([4, 4, 2], [0, 1, 1]), [2, 0, 1]);
        assert_eq!(Turn::quarter(2).axis(0), (1, false));
        assert_eq!(Turn::quarter(2).axis(1), (0, true));
    }

    #[test]
    fn a_grid_that_does_not_fall_onto_itself_is_refused() {
        let grid = |cells| Grid {
            cells,
            size: [1.0; 3],
            origin: [0.0; 3],
        };
        let refused = |turn, halved, cells| Symmetry::new(&[turn], halved).check(&grid(cells)).is_err();
        assert!(!refused(Turn::mirror(0), [false; 3], [3, 2, 2]));
        assert!(refused(Turn::mirror(0), [true, false, false], [3, 2, 2]));
        assert!(refused(Turn::quarter(2), [false; 3], [4, 6, 2]));
        assert!(!refused(Turn::quarter(2), [false; 3], [5, 5, 2]));
    }
}
