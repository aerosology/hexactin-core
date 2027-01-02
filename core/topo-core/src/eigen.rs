//! The largest values of a part and the movements that belong to them, from what forces do to it: G u = value · K u, with the stiffness K. For
//! vibrations G are the masses, and 1 / value is ω².
//!
//! Written from Y. Saad, "Numerical Methods for Large Eigenvalue Problems", 2nd ed., SIAM 2011: the method of Davidson (algorithm 8.1), here
//! with K⁻¹ in front of what is still wrong, several vectors at a time and in the inner product of K. With exact solutions it finds what the
//! method of Lanczos does. It needs none: what the solver has when it stops early is the exact movement under the forces without those left
//! over, so K u is known all the same, and nothing wrong gets into the values. Only the way to them could be longer; with a tenth of the
//! movement missing it is not.
//!
//! All vectors are in double precision: a movement without its share of all others is small, and with less precision its forces no longer
//! belong to it. On slender struts that put values up to 20 % off.

use crate::job::{Context, JobError, try_vec};
use crate::opt::Rough;
use crate::pool::Pool;
use crate::vector::{change, dot};

/// Vectors that are asked for together. Two struts that are alike, or vibrations of the same frequency, as of a square rod, need as many.
const BLOCK: usize = 3;
const MOST_ROUNDS: usize = 40;
/// What is still wrong with a movement, relative to its value: that is off by less, by about the square of this without close neighbors. Of
/// many values within a few percent of each other more could take a mixture for one of them.
const EXACT: f64 = 0.003;
/// Of a movement this much may be missing when the solver stops.
const TOLERANCE: f64 = 0.1;
/// One this close below the least that is wanted may be that one, but for rounding.
const ALIKE: f64 = 0.999;
const NOTHING: f64 = 1e-10;

/// A symmetric matrix as rows. Its values, the largest first, each with its vector (Jacobi).
pub fn eigen(matrix: &[Vec<f64>]) -> Vec<(f64, Vec<f64>)> {
    let n = matrix.len();
    let mut a = matrix.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let size = a.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    for _ in 0..50 {
        let rest: f64 = (0..n).flat_map(|p| a[p][p + 1..].iter()).map(|x| x * x).sum();
        if rest.sqrt() <= 1e-15 * size {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let off = a[p][q];
                if off == 0.0 {
                    continue;
                }
                let half = (a[q][q] - a[p][p]) / (2.0 * off);
                let tan = if half < 0.0 { -1.0 } else { 1.0 } / (half.abs() + (1.0 + half * half).sqrt());
                let cos = 1.0 / (1.0 + tan * tan).sqrt();
                let sin = tan * cos;
                for row in &mut a {
                    (row[p], row[q]) = (cos * row[p] - sin * row[q], sin * row[p] + cos * row[q]);
                }
                for m in [&mut a, &mut v] {
                    for k in 0..n {
                        (m[p][k], m[q][k]) = (cos * m[p][k] - sin * m[q][k], sin * m[p][k] + cos * m[q][k]);
                    }
                }
            }
        }
    }
    let mut all: Vec<(f64, Vec<f64>)> = v.into_iter().enumerate().map(|(i, v)| (a[i][i], v)).collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    all
}

/// What the search asks for, with three values per node each
pub trait Part {
    /// The movement under a force without what is left of it, of which about `tolerance` may be missing
    fn displace(&mut self, cx: &Context<'_>, force: &[f64], tolerance: f64) -> Result<Rough, JobError>;
    /// G u
    fn forces(&self, cx: &Context<'_>, u: &[f64]) -> Result<Vec<f64>, JobError>;
}

#[derive(Clone, Debug)]
pub struct Found {
    pub value: f64,
    pub shape: Vec<f64>,
}

struct Movement {
    value: f64,
    shape: Vec<f64>,
    /// Of each vector
    shares: Vec<f64>,
}

/// What the forces asked for are to make exact
struct Wrong {
    best: Vec<Movement>,
    /// The first of `best` that they belong to
    from: usize,
}

pub struct Search {
    wanted: usize,
    /// No value below this is wanted.
    least: f64,
    /// [`EXACT`] or as from [`Search::rough`]
    exact: f64,
    /// As from [`Search::rough`]
    counts: Option<fn(f64) -> f64>,
    /// So many vectors are kept, each with its forces; then the best `kept` of them are, and the search goes on.
    most: usize,
    kept: usize,
    /// `vectors[i]` · `held[j]` is 1 for i = j, otherwise 0.
    vectors: Vec<Vec<f64>>,
    /// K times each
    held: Vec<Vec<f64>>,
    /// `vectors[i]` · G `vectors[j]`
    matrix: Vec<Vec<f64>>,
    asked: Vec<Vec<f64>>,
    moved: Vec<Rough>,
    wrong: Option<Wrong>,
    rounds: usize,
}

/// `to` += `factor` `x`
fn add(pool: &Pool, factor: f64, x: &[f64], to: &mut [f64]) {
    change(pool, [to], |piece, [to]| {
        to.iter_mut().zip(&x[piece]).for_each(|(to, x)| *to += factor * x);
    });
}

/// The sum of the vectors with these shares
fn made(pool: &Pool, vectors: &[Vec<f64>], shares: &[f64]) -> Result<Vec<f64>, JobError> {
    let mut sum = try_vec(0.0, vectors.first().map_or(0, Vec::len))?;
    vectors
        .iter()
        .zip(shares)
        .for_each(|(vector, share)| add(pool, *share, vector, &mut sum));
    Ok(sum)
}

/// Smooth movements of the whole part that share no symmetry, so that nothing that is looked for is missing in them. They depend on the place
/// only, not on the mesh.
pub fn smooth_movements(places: &[[f64; 3]]) -> Result<Vec<Vec<f64>>, JobError> {
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in places {
        low = std::array::from_fn(|d| low[d].min(p[d]));
        high = std::array::from_fn(|d| high[d].max(p[d]));
    }
    let half = (0..3).fold(f64::MIN_POSITIVE, |m, d| m.max(0.5 * (high[d] - low[d])));
    let mut state = 1u64;
    let mut random = || {
        state = state * 48_271 % 2_147_483_647;
        2.0 * state as f64 / 2_147_483_647.0 - 1.0
    };
    let mut all = vec![];
    for _ in 0..BLOCK {
        let w: [[f64; 10]; 3] = std::array::from_fn(|_| std::array::from_fn(|_| random()));
        let mut movement = try_vec(0.0, 3 * places.len())?;
        for (to, p) in movement.as_chunks_mut::<3>().0.iter_mut().zip(places) {
            let [x, y, z] = std::array::from_fn(|d| (p[d] - 0.5 * (low[d] + high[d])) / half);
            let powers = [1.0, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x];
            *to = w.map(|w| w.iter().zip(powers).map(|(w, x)| w * x).sum());
        }
        all.push(movement);
    }
    Ok(all)
}

impl Search {
    /// The `wanted` largest values that are not below `least`. `places` of the nodes. `from`: movements to begin with beside those without
    /// symmetry, those of a part that is nearly the same.
    pub fn new(
        cx: &Context<'_>,
        part: &dyn Part,
        places: &[[f64; 3]],
        wanted: usize,
        least: f64,
        mut from: Vec<Vec<f64>>,
    ) -> Result<Self, JobError> {
        let fits = |movement: &Vec<f64>| movement.len() == 3 * places.len() && movement.iter().all(|x| x.is_finite());
        if !from.iter().all(fits) {
            return Err(JobError::BadInput("a movement needs three values for each node".into()));
        }
        from.extend(smooth_movements(places)?);
        Self::only_from(cx, part, wanted, least, &from)
    }

    /// The same with these movements alone. What shares nothing with any of them, as with another symmetry, is not found.
    pub fn only_from(
        cx: &Context<'_>,
        part: &dyn Part,
        wanted: usize,
        least: f64,
        from: &[Vec<f64>],
    ) -> Result<Self, JobError> {
        let asked = from.iter().map(|movement| part.forces(cx, movement));
        let asked = asked.collect::<Result<Vec<_>, _>>()?;
        let kept = wanted + 2 * BLOCK;
        Ok(Self {
            wanted,
            least,
            exact: EXACT,
            counts: None,
            most: 4 * kept,
            kept,
            vectors: vec![],
            held: vec![],
            matrix: vec![],
            asked,
            moved: vec![],
            wrong: None,
            rounds: 0,
        })
    }

    /// For a sum in which a value counts by `counts` of its share of the largest, at most 1: what is wrong with a movement may be `exact`
    /// relative to its value, and the more the less it counts. After the last round the values are what they are.
    pub fn rough(self, exact: f64, counts: fn(f64) -> f64) -> Self {
        Self {
            exact,
            counts: Some(counts),
            ..self
        }
    }

    /// Solves for one force. Those found at the end, the largest first
    pub fn step(&mut self, cx: &Context<'_>, part: &mut dyn Part) -> Result<Option<Vec<Found>>, JobError> {
        cx.check_cancelled()?;
        if let Some(force) = self.asked.get(self.moved.len()) {
            self.moved.push(part.displace(cx, force, TOLERANCE)?);
        }
        if self.moved.len() < self.asked.len() {
            return Ok(None);
        }
        self.rounds += 1;
        let (asked, moved) = (std::mem::take(&mut self.asked), std::mem::take(&mut self.moved));
        let mut found = 0;
        let before = self.wrong.take();
        if let Some(Wrong { best, from }) = &before {
            let is_exact = |(i, (force, moved)): (usize, (&Vec<f64>, &Rough))| {
                let value = best[from + i].value;
                // Below 0 only where the solver stopped far too early to tell.
                let off = dot(cx.pool, &moved.displacement, force).sqrt();
                // As if its value were as large as what is wrong with it allows
                let share = ((value + off) / best[0].value).min(1.0);
                let counts = self.counts.map_or(1.0, |counts| counts(share));
                off * counts <= self.exact * value.abs() || value + 2.0 * off < self.least
            };
            let exact = asked.iter().zip(&moved).enumerate().map(is_exact);
            found = from + exact.take_while(|is| *is).count();
            let is_below = found > 0 && best[found - 1].value < ALIKE * self.least;
            if found >= self.wanted.min(best.len()) || is_below {
                return Ok(Some(self.end(before, found)));
            }
            if self.rounds >= MOST_ROUNDS && self.counts.is_some() {
                let all = best.len();
                return Ok(Some(self.end(before, all)));
            }
            if self.rounds >= MOST_ROUNDS {
                return Err(JobError::NotConverged {
                    iterations: self.rounds,
                });
            }
        }
        if self.vectors.len() + moved.len() > self.most {
            self.restart(cx.pool)?;
        }
        for (mut force, moved) in asked.into_iter().zip(moved) {
            add(cx.pool, -1.0, &moved.left, &mut force);
            self.add(cx, part, moved.displacement, force)?;
        }
        let best = self.best(cx.pool, self.wanted + BLOCK)?;
        if let Some(before) = before {
            // One that was not seen before may stand in front of those that were exact.
            let is_new = |(now, before): (&Movement, &Movement)| now.value > (1.0 + EXACT) * before.value;
            if best.iter().zip(&before.best).take(found).any(is_new) {
                found = 0;
            }
        }
        let from = found.min(self.wanted);
        if from >= best.len() {
            return Ok(Some(self.end(Some(Wrong { best, from }), from)));
        }
        for movement in best[from..].iter().take(BLOCK) {
            self.asked.push(self.left(cx, part, movement)?);
        }
        self.wrong = Some(Wrong { best, from });
        Ok(None)
    }

    fn end(&self, wrong: Option<Wrong>, found: usize) -> Vec<Found> {
        let best = wrong.map_or(vec![], |wrong| wrong.best);
        let all = best.into_iter().take(found.min(self.wanted));
        all.filter(|m| m.value > 0.0 && m.value >= ALIKE * self.least)
            .map(|Movement { value, shape, .. }| Found { value, shape })
            .collect()
    }

    /// G u - value K u
    fn left(&self, cx: &Context<'_>, part: &dyn Part, movement: &Movement) -> Result<Vec<f64>, JobError> {
        let mut forces = part.forces(cx, &movement.shape)?;
        for (share, held) in movement.shares.iter().zip(&self.held) {
            add(cx.pool, -movement.value * share, held, &mut forces);
        }
        // Nothing of it acts along the vectors but what rounding leaves. On soft springs that moves the part farther than all that is wrong: the
        // search did not come to an end.
        for (vector, held) in self.vectors.iter().zip(&self.held) {
            add(cx.pool, -dot(cx.pool, vector, &forces), held, &mut forces);
        }
        Ok(forces)
    }

    /// The largest values that movements made of the vectors have
    fn best(&self, pool: &Pool, count: usize) -> Result<Vec<Movement>, JobError> {
        let all = eigen(&self.matrix).into_iter().take(count).map(|(value, shares)| {
            Ok(Movement {
                value,
                shape: made(pool, &self.vectors, &shares)?,
                shares,
            })
        });
        all.collect()
    }

    fn restart(&mut self, pool: &Pool) -> Result<(), JobError> {
        let best = eigen(&self.matrix).into_iter().take(self.kept);
        let (mut vectors, mut held, mut values) = (vec![], vec![], vec![]);
        for (value, shares) in best {
            vectors.push(made(pool, &self.vectors, &shares)?);
            held.push(made(pool, &self.held, &shares)?);
            values.push(value);
        }
        let row = |i: usize| {
            (0..values.len())
                .map(|j| if i == j { values[i] } else { 0.0 })
                .collect()
        };
        self.matrix = (0..values.len()).map(row).collect();
        (self.vectors, self.held) = (vectors, held);
        Ok(())
    }

    /// Takes the other vectors out of this one, whose forces K u are these, and keeps what is left, if anything.
    fn add(
        &mut self,
        cx: &Context<'_>,
        part: &dyn Part,
        mut vector: Vec<f64>,
        mut forces: Vec<f64>,
    ) -> Result<(), JobError> {
        let long = |vector: &[f64], forces: &[f64]| dot(cx.pool, vector, forces).max(0.0).sqrt();
        let before = long(&vector, &forces);
        // Twice, as rounding leaves something of them the first time.
        for _ in 0..2 {
            for (other, held) in self.vectors.iter().zip(&self.held) {
                let share = dot(cx.pool, &vector, held);
                add(cx.pool, -share, other, &mut vector);
                add(cx.pool, -share, held, &mut forces);
            }
        }
        let left = long(&vector, &forces);
        if left.is_nan() || left <= NOTHING * before {
            return Ok(());
        }
        for values in [&mut vector, &mut forces] {
            change(cx.pool, [values], |_, [values]| {
                values.iter_mut().for_each(|x| *x /= left)
            });
        }
        let image = part.forces(cx, &vector)?;
        self.vectors.push(vector);
        self.held.push(forces);
        let row: Vec<f64> = self.vectors.iter().map(|other| dot(cx.pool, other, &image)).collect();
        for (other, x) in self.matrix.iter_mut().zip(&row) {
            other.push(*x);
        }
        self.matrix.push(row);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::CancelWord;
    use crate::pool::NativePool;

    /// Masses in a row between two walls, each on springs of its own along x, y and z: K = k (2, -1). Along z the springs are as along y.
    struct Row {
        masses: Vec<f64>,
        springs: [f64; 3],
        solves: usize,
    }

    impl Part for Row {
        fn displace(&mut self, _: &Context<'_>, force: &[f64], tolerance: f64) -> Result<Rough, JobError> {
            self.solves += 1;
            let n = self.masses.len();
            let mut u = vec![0.0; 3 * n];
            // So much too far or not far enough, as symmetric as a solver is
            let rough = |i: usize| 1.0 + 0.5 * tolerance * (i as f64).sin();
            for c in 0..3 {
                // Forward and back
                let (mut upper, mut right) = (vec![0.0; n], vec![0.0; n]);
                for i in 0..n {
                    let (above, before) = if i > 0 {
                        (upper[i - 1], right[i - 1])
                    } else {
                        (0.0, 0.0)
                    };
                    let pivot = 2.0 + above;
                    upper[i] = -1.0 / pivot;
                    right[i] = (rough(3 * i + c) * force[3 * i + c] / self.springs[c] + before) / pivot;
                }
                for i in (0..n).rev() {
                    let next = if i + 1 < n { u[3 * (i + 1) + c] } else { 0.0 };
                    u[3 * i + c] = right[i] - upper[i] * next;
                }
            }
            u.iter_mut().enumerate().for_each(|(i, u)| *u *= rough(i));
            let at = |i: usize, c: usize| if i < n { u[3 * i + c] } else { 0.0 };
            let held = |i: usize, c: usize| 2.0 * at(i, c) - at(i + 1, c) - at(i.wrapping_sub(1), c);
            let left = (0..3 * n)
                .map(|i| force[i] - self.springs[i % 3] * held(i / 3, i % 3))
                .collect();
            Ok(Rough { displacement: u, left })
        }

        fn forces(&self, _: &Context<'_>, u: &[f64]) -> Result<Vec<f64>, JobError> {
            Ok(u.iter().enumerate().map(|(i, u)| self.masses[i / 3] * u).collect())
        }
    }

    fn found(row: &mut Row, wanted: usize, least: f64, from: Vec<Vec<f64>>) -> Vec<Found> {
        let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let places: Vec<[f64; 3]> = (0..row.masses.len()).map(|i| [i as f64, 0.0, 0.0]).collect();
        let mut search = Search::new(&cx, row, &places, wanted, least, from).unwrap();
        loop {
            if let Some(found) = search.step(&cx, row).unwrap() {
                return found;
            }
        }
    }

    #[test]
    fn the_largest_values_are_found_also_if_two_are_the_same_and_in_every_unit() {
        let n = 200;
        for unit in [1.0, 1e-12, 1e9] {
            let mut row = Row {
                masses: vec![unit; n],
                springs: [5.0, 1.0, 1.0],
                solves: 0,
            };
            // m / k (2 - 2 cos(j π / (n + 1)))⁻¹
            let value = |j: usize, k: f64| {
                let half = (j as f64 * std::f64::consts::PI / (2 * (n + 1)) as f64).sin();
                unit / (4.0 * k * half * half)
            };
            let exact = [
                value(1, 1.0),
                value(1, 1.0),
                value(2, 1.0),
                value(2, 1.0),
                value(1, 5.0),
            ];
            let all = found(&mut row, 5, 0.0, vec![]);
            assert_eq!(all.len(), 5);
            for (one, exact) in all.iter().zip(exact) {
                assert!((one.value / exact - 1.0).abs() < 1e-4, "{} {exact}", one.value);
            }
            let first = found(&mut row, 1, 0.0, vec![]);
            assert!(first.len() == 1 && (first[0].value / exact[0] - 1.0).abs() < 1e-4);
            // None is as large as this, and that is known sooner.
            let before = row.solves;
            assert!(found(&mut row, 1, 30.0 * exact[0], vec![]).is_empty());
            assert!(row.solves - before <= 2 * BLOCK + 3);
        }
    }

    #[test]
    fn a_known_movement_shortens_the_search_and_hides_nothing() {
        let n = 200;
        let mut row = Row {
            masses: (0..n).map(|i| 1.0 + 0.5 * (i as f64).cos()).collect(),
            springs: [1.0, 1.3, 1.6],
            solves: 0,
        };
        let without = found(&mut row, 1, 0.0, vec![]);
        // One along z, where nothing of the slowest one is
        let along_z = (0..3 * n).map(|i| if i % 3 == 2 { 1.0 } else { 0.0 }).collect();
        let with = found(&mut row, 1, 0.0, vec![along_z]);
        assert!((with[0].value / without[0].value - 1.0).abs() < 1e-5);
    }
}
