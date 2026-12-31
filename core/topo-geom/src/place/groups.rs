//! Which cells hang together, and which of them something holds.

use super::spread::Cell;
use super::{SLIVER, carries, volume};
use crate::memory::{CHUNK, push};
use crate::scan::bad;
use crate::vector::{Vec3, length};
use crate::weld::join;
use topo_core::discretization::{Grid, number, place};
use topo_core::job::{Context, JobError, try_vec};
use topo_core::math;
use topo_core::problem::Problem;

/// Cells outside the part, or with no more than a sliver of it.
const NONE: u32 = u32::MAX;

/// The cells of the part, grouped by touching through sides. What touches only at an edge or a corner can move nearly
/// freely.
pub struct Groups<'a> {
    grid: &'a Grid,
    of: Vec<u32>,
    groups: Vec<Group>,
    /// Pairs of a crumb and a held cell that touches it, sorted.
    beside: Vec<(u32, u32)>,
}

struct Group {
    volume: f64,
    /// Along x, y and z, in sides of a cell.
    held: [f64; 3],
}

impl Group {
    fn holds(&self, axis: usize) -> bool {
        self.held[axis] >= SLIVER
    }

    fn is_held(&self) -> bool {
        (0..3).all(|axis| self.holds(axis))
    }

    fn free_axis(&self) -> &'static str {
        let free = (0..3).find(|axis| !self.holds(*axis)).unwrap_or(0);
        ["x", "y", "z"][free]
    }

    /// Too little to be a body of its own: a corner of the part that the grid cut off.
    fn is_crumb(&self) -> bool {
        self.volume < 1.0
    }
}

impl<'a> Groups<'a> {
    /// Held by what is in the `problem` so far
    pub fn new(grid: &'a Grid, inside: &[[f32; 8]], problem: &Problem, cx: &Context<'_>) -> Result<Self, JobError> {
        let mut found = Self {
            grid,
            of: try_vec(NONE, inside.len())?,
            groups: vec![],
            beside: vec![],
        };
        let count = grid.cells;
        let step = [1, count[0], count[0] * count[1]];
        // Every run of cells along x gets a number, and runs that touch are joined.
        let mut runs: Vec<u32> = Vec::new();
        for cell in 0..inside.len() {
            if cell.is_multiple_of(CHUNK) {
                cx.check_cancelled()?;
            }
            if !carries(&inside[cell]) {
                continue;
            }
            let at = found.place(cell);
            let before = |d: usize| if at[d] > 0 { found.of[cell - step[d]] } else { NONE };
            let [left, front, below] = [0, 1, 2].map(before);
            let own = if left == NONE { runs.len() as u32 } else { left };
            if left == NONE {
                push(&mut runs, own)?;
            }
            for other in [front, below] {
                if other != NONE && runs[other as usize] != runs[own as usize] {
                    join(&mut runs, own, other);
                }
            }
            found.of[cell] = own;
        }
        // The smallest number of a group stands for it, so those before `run` are done. From here on they count groups.
        for run in 0..runs.len() {
            let smallest = runs[run] as usize;
            runs[run] = if smallest == run {
                let group = found.groups.len() as u32;
                push(
                    &mut found.groups,
                    Group {
                        volume: 0.0,
                        held: [0.0; 3],
                    },
                )?;
                group
            } else {
                runs[smallest]
            };
        }
        for (of, shares) in found.of.iter_mut().zip(inside).filter(|(of, _)| **of != NONE) {
            *of = runs[*of as usize];
            found.groups[*of as usize].volume += volume(shares);
        }
        cx.check_cancelled()?;
        let side = math::pow(grid.size.iter().product(), 2.0 / 3.0);
        let contacts = problem.contacts.iter().map(|c| &c.spring);
        for spring in problem.face_springs.iter().chain(contacts) {
            let area = spring.area() / side;
            let held = &mut found.groups[found.of[spring.cell] as usize].held;
            for (held, stiffness) in held.iter_mut().zip(spring.stiffness) {
                *held += if stiffness > 0.0 { area } else { 0.0 };
            }
        }

        let loose = |g: &Group| g.is_crumb() && !g.is_held();
        if found.groups.iter().any(loose) {
            for cell in 0..inside.len() {
                let group = found.of[cell];
                if group == NONE || !loose(&found.groups[group as usize]) {
                    continue;
                }
                for near in around(found.place(cell), count) {
                    let near = number(count, near);
                    if found.of[near] != NONE && found.groups[found.of[near] as usize].is_held() {
                        push(&mut found.beside, (group, near as u32))?;
                    }
                }
            }
            found.beside.sort_unstable();
            found.beside.dedup();
        }
        Ok(found)
    }

    fn place(&self, cell: usize) -> Cell {
        place(self.grid.cells, cell)
    }

    /// The cells of the part with no weight: crumbs and slivers that nothing holds. Another body that nothing holds is
    /// refused.
    pub fn weightless(&self, inside: &[[f32; 8]]) -> Result<Vec<usize>, JobError> {
        let mut all = vec![];
        for (cell, number) in self.of.iter().enumerate() {
            if let Some(group) = self.groups.get(*number as usize) {
                if group.is_held() {
                    continue;
                }
                if !group.is_crumb() {
                    return bad(sags(group.free_axis()));
                }
            } else if inside[cell] == [0.0; 8] {
                continue;
            }
            push(&mut all, cell)?;
        }
        Ok(all)
    }

    /// The cell that takes a force at `p` in `cell`: itself if something holds it, and for a crumb the nearest held
    /// cell that touches it. Otherwise the direction in which nothing holds the body.
    pub fn carrier(&self, cell: Cell, p: Vec3) -> Result<Cell, &'static str> {
        let number = self.of[number(self.grid.cells, cell)];
        let group = &self.groups[number as usize];
        if group.is_held() {
            return Ok(cell);
        }
        let first = self.beside.partition_point(|(crumb, _)| *crumb < number);
        self.beside[first..]
            .iter()
            .take_while(|(crumb, _)| *crumb == number)
            .map(|(_, near)| self.place(*near as usize))
            .map(|near| (distance(near, p), near))
            .reduce(|a, b| if b.0 < a.0 { b } else { a })
            .map(|(_, near)| near)
            .ok_or_else(|| group.free_axis())
    }
}

/// The message for a body with a weight that is free along `axis`
pub fn sags(axis: &str) -> String {
    format!("a body of the part has weight, but nothing holds it in the {axis} direction: add a support to it")
}

/// The cell and those that touch it, also at an edge or a corner.
pub fn around(cell: Cell, count: [usize; 3]) -> impl Iterator<Item = Cell> {
    let range = |d: usize| cell[d].saturating_sub(1)..(cell[d] + 2).min(count[d]);
    let [x, y, z] = [0, 1, 2].map(range);
    z.flat_map(move |k| {
        let x = x.clone();
        y.clone().flat_map(move |j| x.clone().map(move |i| [i, j, k]))
    })
}

pub fn distance(cell: Cell, p: Vec3) -> f64 {
    length([0, 1, 2].map(|d| p[d] - p[d].clamp(cell[d] as f64, (cell[d] + 1) as f64)))
}
