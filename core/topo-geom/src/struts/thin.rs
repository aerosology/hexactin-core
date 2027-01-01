//! Takes away the outside of a solid of cubes until only lines through its middle are left that join what is fixed. Nothing is
//! cut apart or closed on the way, and a dead end vanishes.

use crate::memory::{push, room_for};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use topo_core::job::{Context, JobError, try_vec};

/// Cubes, numbered x first. The outermost layer has to be empty.
pub struct Cubes {
    pub count: [usize; 3],
    pub kinds: Vec<Kind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Empty,
    Solid,
    /// Stays
    Fixed,
}

impl Cubes {
    pub fn place(&self, n: usize) -> [usize; 3] {
        let [x, y, _] = self.count;
        [n % x, n / x % y, n / (x * y)]
    }

    /// From a cube to those around it, in the order of [`NEIGHBORS`]
    pub fn steps(&self) -> [isize; 26] {
        let [x, y, _] = self.count.map(|c| c as isize);
        NEIGHBORS.map(|[i, j, k]| i + x * (j + y * k))
    }

    pub fn around(&self, n: usize) -> impl Iterator<Item = usize> + use<> {
        self.steps().into_iter().map(move |step| (n as isize + step) as usize)
    }

    /// The empty cubes beside others
    pub fn beside(&self) -> Result<Vec<usize>, JobError> {
        let mut near = try_vec(false, self.kinds.len())?;
        for n in (0..self.kinds.len()).filter(|n| self.kinds[*n] != Kind::Empty) {
            self.around(n).for_each(|m| near[m] = true);
        }
        Ok((0..near.len())
            .filter(|n| near[*n] && self.kinds[*n] == Kind::Empty)
            .collect())
    }

    /// About the distance from the outside, in thirds of a cube
    pub fn depths(&self) -> Result<Vec<u16>, JobError> {
        let mut depths = try_vec(0u16, self.kinds.len())?;
        for (depth, kind) in depths.iter_mut().zip(&self.kinds) {
            *depth = if *kind == Kind::Empty { 0 } else { u16::MAX };
        }
        let steps = self.steps();
        let long = NEIGHBORS.map(|d| [0, 3, 4, 5][d.iter().filter(|x| **x != 0).count()]);
        // The first half of the neighbors comes before the cube itself.
        let mut pass = |n: usize, half: std::ops::Range<usize>| {
            if depths[n] > 0 {
                let least = half
                    .map(|i| depths[(n as isize + steps[i]) as usize].saturating_add(long[i]))
                    .min();
                depths[n] = depths[n].min(least.unwrap_or(u16::MAX));
            }
        };
        (0..self.kinds.len()).for_each(|n| pass(n, 0..13));
        (0..self.kinds.len()).rev().for_each(|n| pass(n, 13..26));
        Ok(depths)
    }
}

pub const NEIGHBORS: [[isize; 3]; 26] = {
    let mut all = [[0; 3]; 26];
    let (mut n, mut i) = (0, 0);
    while i < 27 {
        if i != 13 {
            all[n] = [i as isize % 3 - 1, i as isize / 3 % 3 - 1, i as isize / 9 - 1];
            n += 1;
        }
        i += 1;
    }
    all
};

/// For each neighbor those that it touches, and those that it shares a side with
const TOUCHING: [[u32; 26]; 2] = {
    let mut all = [[0; 26]; 2];
    let mut a = 0;
    while a < 26 {
        let mut b = 0;
        while b < 26 {
            let (p, q) = (NEIGHBORS[a], NEIGHBORS[b]);
            let d = [(p[0] - q[0]).abs(), (p[1] - q[1]).abs(), (p[2] - q[2]).abs()];
            if a != b && d[0] <= 1 && d[1] <= 1 && d[2] <= 1 {
                all[0][a] |= 1 << b;
                if d[0] + d[1] + d[2] == 1 {
                    all[1][a] |= 1 << b;
                }
            }
            b += 1;
        }
        a += 1;
    }
    all
};

/// Neighbors that share at most so many directions with the cube: 1 a side, 2 a side or an edge
const fn near(most: isize) -> u32 {
    let (mut set, mut a) = (0, 0);
    while a < 26 {
        let p = NEIGHBORS[a];
        if p[0].abs() + p[1].abs() + p[2].abs() <= most {
            set |= 1 << a;
        }
        a += 1;
    }
    set
}
const SIDES: u32 = near(1);
const SIDES_AND_EDGES: u32 = near(2);

/// The ones of `set` that are joined with its member `first`
fn joined(set: u32, first: u32, touching: &[u32; 26]) -> u32 {
    let (mut found, mut new) = (0, 1u32 << first);
    while new != 0 {
        found |= new;
        let mut next = 0;
        while new != 0 {
            next |= touching[new.trailing_zeros() as usize];
            new &= new - 1;
        }
        new = next & set & !found;
    }
    found
}

/// Whether the cube may go without changing how the rest hangs together (Bertrand and Malandain 1994), by its solid neighbors.
fn is_simple(solid: u32) -> bool {
    let empty = !solid & SIDES_AND_EDGES;
    solid != 0
        && empty & SIDES != 0
        && joined(solid, solid.trailing_zeros(), &TOUCHING[0]) == solid
        && joined(empty, (empty & SIDES).trailing_zeros(), &TOUCHING[1]) & SIDES == empty & SIDES
}

/// Leaves only the lines, those nearest to the outside first.
pub fn thin(cubes: &mut Cubes, depths: &[u16], cx: &Context<'_>) -> Result<(), JobError> {
    let steps = cubes.steps();
    let mut waiting: Vec<Reverse<(u16, u32)>> = vec![];
    let count = cubes.kinds.iter().filter(|k| **k == Kind::Solid).count();
    let mut queued = try_vec(false, cubes.kinds.len())?;
    let mut list = room_for(count)?;
    list.extend((0..cubes.kinds.len()).filter(|n| cubes.kinds[*n] == Kind::Solid));
    for n in list {
        if cubes.around(n).any(|m| cubes.kinds[m] == Kind::Empty) {
            push(&mut waiting, Reverse((depths[n], n as u32)))?;
            queued[n] = true;
        }
    }
    let mut waiting = BinaryHeap::from(waiting);
    let mut done = 0usize;
    while let Some(Reverse((_, n))) = waiting.pop() {
        done += 1;
        if done.is_multiple_of(1 << 14) {
            cx.check_cancelled()?;
        }
        let n = n as usize;
        queued[n] = false;
        let at = |i: usize| (n as isize + steps[i]) as usize;
        let solid = (0..26).fold(0, |set, i| set | u32::from(cubes.kinds[at(i)] != Kind::Empty) << i);
        if !is_simple(solid) {
            continue;
        }
        cubes.kinds[n] = Kind::Empty;
        for i in 0..26 {
            let m = at(i);
            if cubes.kinds[m] == Kind::Solid && !std::mem::replace(&mut queued[m], true) {
                waiting.try_reserve(1).map_err(|_| JobError::OutOfMemory { bytes: 8 })?;
                waiting.push(Reverse((depths[m], m as u32)));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::Pool;

    fn thinned(count: [usize; 3], kind: impl Fn([usize; 3]) -> Kind) -> Cubes {
        let mut cubes = Cubes {
            count,
            kinds: vec![Kind::Empty; count.iter().product()],
        };
        for n in 0..cubes.kinds.len() {
            cubes.kinds[n] = kind(cubes.place(n));
        }
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let depths = cubes.depths().unwrap();
        thin(
            &mut cubes,
            &depths,
            &Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            },
        )
        .unwrap();
        cubes
    }

    fn places(cubes: &Cubes) -> Vec<[usize; 3]> {
        (0..cubes.kinds.len())
            .filter(|n| cubes.kinds[*n] == Kind::Solid)
            .map(|n| cubes.place(n))
            .collect()
    }

    /// A beam with a dead branch, between two fixed ends
    #[test]
    fn a_beam_becomes_the_line_in_its_middle() {
        let left = places(&thinned([24, 14, 9], |[x, y, z]| {
            let beam = (2..7).contains(&y) && (2..7).contains(&z) && (1..23).contains(&x);
            let branch = (2..13).contains(&y) && (3..6).contains(&z) && (10..13).contains(&x);
            match (beam, branch) {
                (true, _) if !(3..21).contains(&x) => Kind::Fixed,
                (false, false) => Kind::Empty,
                _ => Kind::Solid,
            }
        }));
        assert_eq!(left.len(), 18);
        // Where the branch was, the middle may lie a cube aside.
        assert!(left.iter().all(|[_, y, z]| y.abs_diff(4) <= 1 && *z == 4), "{left:?}");
    }

    #[test]
    fn a_ring_stays_a_ring_and_a_block_vanishes() {
        let ring = |[x, y, z]: [usize; 3]| {
            let far = x.abs_diff(10).max(y.abs_diff(10));
            if (5..9).contains(&far) && (1..5).contains(&z) {
                Kind::Solid
            } else {
                Kind::Empty
            }
        };
        let cubes = thinned([21, 21, 6], ring);
        let left = places(&cubes);
        assert!(left.len() >= 32 && left.len() <= 48, "{}", left.len());
        for n in 0..cubes.kinds.len() {
            if cubes.kinds[n] == Kind::Solid {
                assert_eq!(cubes.around(n).filter(|m| cubes.kinds[*m] == Kind::Solid).count(), 2);
            }
        }
        // Without anything fixed, a last cube stands for the block.
        let block = thinned([9, 9, 9], |p| {
            if p.iter().all(|x| (2..7).contains(x)) {
                Kind::Solid
            } else {
                Kind::Empty
            }
        });
        assert_eq!(places(&block).len(), 1);
    }
}
