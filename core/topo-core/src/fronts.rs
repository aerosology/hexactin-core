//! A direct solver for nodes in a plane: Cholesky's method on small dense matrices, the fronts. The order of elimination
//! comes from cutting the plane in halves again and again: first the insides of the parts, each for itself, and last the
//! lines that separate them. In single precision, so as a preconditioner.

use crate::job::{Context, JobError, try_vec};
use crate::pool::{Parts, Pool};
use std::ops::Range;
use std::simd::Select;
use std::simd::prelude::*;

/// A part with at most this many nodes is not cut any more.
pub const LEAF: usize = 20;
/// The threads share out parts with this part of all nodes; the lines between those come one after another.
const SHARE: usize = 24;
/// But not smaller ones than this.
const SMALLEST_SHARE: usize = 200;
/// Columns eliminated at once.
const BLOCK: usize = 64;
/// Fewer rows than this are not worth a second thread.
const FEW_ROWS: usize = 150;
/// Smaller factors count as zero. Processors take far longer for products too small for single precision, and a matrix
/// that acts only close by is full of them.
const TINY: f32 = 1e-18;
/// Of all factors together, 1 GB. The memory of a page ends at 4 GB.
const MOST: usize = 1 << 28;

/// Some nodes, and all that were cut off from the others by them before.
pub struct Part {
    /// Those eliminated here come first, then those around the part that are left.
    pub nodes: Vec<u32>,
    pub own: usize,
    /// They come before this one, each right after all below it.
    pub children: Vec<usize>,
    /// Of nodes in all of it
    pub size: usize,
}

struct Front {
    /// Those eliminated here come first, then those around them that are left. The number of a node says when it is eliminated.
    nodes: Vec<u32>,
    own: usize,
    /// The number of the first
    start: usize,
    /// Where its values in [`Fronts::rests`] start
    rest: usize,
    children: Vec<usize>,
    /// Which node of the parent each of those left is.
    up: Vec<u32>,
}

impl Front {
    /// Which of its nodes this one is, given by its number.
    fn place(&self, node: u32) -> u32 {
        let found = self.nodes.binary_search(&node);
        found.expect("a front has all nodes around its part") as u32
    }
}

/// The number of a node without a cell
const NONE: u32 = u32::MAX;

pub struct Fronts {
    /// Per node
    unknowns: usize,
    /// When each node is eliminated
    order: Vec<u32>,
    fronts: Vec<Front>,
    /// Each a front with all below it.
    trees: Vec<Range<usize>>,
    /// Those above the trees, children first.
    top: Vec<usize>,
    /// Of each front the columns of its own unknowns, in rows; the diagonal has the inverse of the pivots.
    factors: Vec<Vec<f32>>,
    /// Room for a value per unknown that a front leaves, one front after another
    rests: Vec<f32>,
}

impl Fronts {
    /// `parts` have some of all `nodes`, each as the own node of a single one. `None` if the memory is not enough.
    pub fn new(nodes: usize, unknowns: usize, parts: &[Part]) -> Option<Self> {
        let mut order = try_vec(NONE, nodes).ok()?;
        for (next, node) in (0..).zip(parts.iter().flat_map(|part| &part.nodes[..part.own])) {
            order[*node as usize] = next;
        }
        let (mut fronts, mut first, mut start, mut rests) = (vec![], vec![], 0, 0);
        for (f, part) in parts.iter().enumerate() {
            let mut nodes: Vec<u32> = part.nodes.iter().map(|node| order[*node as usize]).collect();
            nodes[part.own..].sort_unstable();
            first.push(part.children.first().map_or(f, |child| first[*child]));
            let left = nodes.len() - part.own;
            fronts.push(Front {
                nodes,
                own: part.own,
                start,
                rest: rests,
                children: part.children.clone(),
                up: vec![],
            });
            start += part.own;
            rests += unknowns * left;
        }
        for f in 0..fronts.len() {
            for child in &parts[f].children {
                let left = &fronts[*child].nodes[fronts[*child].own..];
                fronts[*child].up = left.iter().map(|node| fronts[f].place(*node)).collect();
            }
        }

        let share = (nodes / SHARE).max(SMALLEST_SHARE);
        let (mut trees, mut top) = (vec![], vec![]);
        let mut open: Vec<usize> = fronts.len().checked_sub(1).into_iter().collect();
        while let Some(f) = open.pop() {
            if parts[f].size <= share {
                trees.push(first[f]..f + 1);
            } else {
                top.push(f);
                open.extend(&parts[f].children);
            }
        }
        // The largest first, so that no thread is left with one of them at the end.
        trees.sort_by_key(|tree| std::cmp::Reverse(tree.len()));
        top.sort_unstable();

        let size = |front: &Front| front.own * front.nodes.len() * unknowns * unknowns;
        if fronts.iter().map(size).sum::<usize>() > MOST {
            return None;
        }
        let factors: Result<_, _> = fronts.iter().map(|front| try_vec(0.0, size(front))).collect();
        let factors = factors.ok()?;
        Some(Self {
            unknowns,
            order,
            rests: try_vec(0.0, rests).ok()?,
            fronts,
            trees,
            top,
            factors,
        })
    }

    pub fn count(&self) -> usize {
        self.fronts.len()
    }

    /// The front that eliminates the first of these nodes, and which of its nodes they are. All must belong to a cell.
    pub fn find<const N: usize>(&self, nodes: [usize; N]) -> (usize, [u32; N]) {
        let nodes = nodes.map(|node| self.order[node]);
        let first = nodes.into_iter().fold(NONE, u32::min) as usize;
        let f = self.fronts.partition_point(|front| front.start <= first) - 1;
        (f, nodes.map(|node| self.fronts[f].place(node)))
    }

    /// `fill` adds the entries that a front eliminates to its matrix, row by row with the unknowns of a node side by side,
    /// or returns false to give up; only the lower half counts. Returns false then, and where the matrix is not positive
    /// definite or the memory not enough.
    pub fn factorize(
        &mut self,
        cx: &Context<'_>,
        fill: &(dyn Fn(usize, &mut [f32]) -> bool + Sync),
    ) -> Result<bool, JobError> {
        let count = self.fronts.len();
        let (mut factors, mut rests) = (std::mem::take(&mut self.factors), vec![vec![]; count]);
        let mut done = vec![false; count];
        {
            let (factors, rests, done) = (Parts::new(&mut factors), Parts::new(&mut rests), Parts::new(&mut done));
            let one = |f: usize| {
                // SAFETY: every front has its own factor, rest and entry in `done`. A child came before and is used by
                // its parent alone.
                unsafe {
                    let taken = |child: usize| std::mem::take(&mut rests.part(child, 1)[0]);
                    done.part(f, 1)[0] = self.reduce(
                        cx.pool,
                        f,
                        fill,
                        taken,
                        &mut factors.part(f, 1)[0],
                        &mut rests.part(f, 1)[0],
                    );
                }
            };
            cx.pool
                .run(self.trees.len(), 1, &|t| self.trees[t].clone().for_each(one));
            let mut top = self.top.iter();
            while cx.check_cancelled().is_ok()
                && let Some(f) = top.next()
            {
                one(*f);
            }
        }
        self.factors = factors;
        cx.check_cancelled()?;
        Ok(done.into_iter().all(|done| done))
    }

    /// Eliminates the own unknowns of front `f`. `rest` gets what is left for its parent, the lower half in rows.
    fn reduce(
        &self,
        pool: &Pool,
        f: usize,
        fill: &(dyn Fn(usize, &mut [f32]) -> bool + Sync),
        taken: impl Fn(usize) -> Vec<f32>,
        factor: &mut [f32],
        rest: &mut Vec<f32>,
    ) -> bool {
        let (front, d) = (&self.fronts[f], self.unknowns);
        let (n, own) = (d * front.nodes.len(), d * front.own);
        let left = n - own;
        let (Ok(mut a), Ok(to_parent)) = (try_vec(0.0f32, n * n), try_vec(0.0, left * left)) else {
            return false;
        };
        *rest = to_parent;
        if !fill(f, &mut a) {
            return false;
        }
        for child in &front.children {
            let (from, up) = (taken(*child), &self.fronts[*child].up);
            let size = d * up.len();
            if from.len() != size * size {
                return false;
            }
            let to = Parts::new(&mut a);
            pool.run(size, if size < FEW_ROWS { size } else { 16 }, &|i| {
                // SAFETY: every row of the child has its own one here.
                let to = unsafe { to.part((d * up[i / d] as usize + i % d) * n, n) };
                for (from, column) in from[i * size..][..d * (i / d + 1)].chunks_exact(d).zip(up) {
                    let to = &mut to[d * *column as usize..][..d];
                    to.iter_mut().zip(from).for_each(|(to, x)| *to += x);
                }
            });
        }
        if !eliminate(pool, &mut a, n, own) {
            return false;
        }
        for (i, row) in a.chunks_exact(n).enumerate() {
            factor[i * own..][..own].copy_from_slice(&row[..own]);
            if i >= own {
                rest[(i - own) * left..][..left].copy_from_slice(&row[own..]);
            }
        }
        true
    }

    /// The unknowns of a node, of which `solve` takes and gives the values; `None` for one without a cell.
    pub fn place(&self, node: usize) -> Option<Range<usize>> {
        let (order, d) = (self.order[node], self.unknowns);
        (order != NONE).then(|| d * order as usize..d * (order as usize + 1))
    }

    /// `values`: the right-hand side in the order of [`Fronts::place`] on entry, then the solution.
    pub fn solve(&mut self, pool: &Pool, values: &mut [f32]) {
        let d = self.unknowns;
        let (values, rests) = (Parts::new(values), Parts::new(&mut self.rests));
        let (fronts, factors) = (&self.fronts, &self.factors);
        // SAFETY: in both loops the own unknowns and the rest belong to a single front. The fronts above and below that
        // read them come after or before, never at the same time.
        let own_of = |front: &Front| unsafe { values.part(d * front.start, d * front.own) };
        // SAFETY: see above.
        let rest_of = |front: &Front| unsafe { rests.part(front.rest, d * (front.nodes.len() - front.own)) };
        let down = |f: usize| {
            let front = &fronts[f];
            let (x, rest) = (own_of(front), rest_of(front));
            rest.fill(0.0);
            let own = x.len();
            for child in front.children.iter().map(|child| &fronts[*child]) {
                for (at, from) in child.up.iter().zip(rest_of(child).chunks_exact(d)) {
                    let at = d * *at as usize;
                    let to = if at < own { &mut x[at..] } else { &mut rest[at - own..] };
                    to.iter_mut().zip(from).for_each(|(to, x)| *to += x);
                }
            }
            let (square, below) = factors[f].split_at(own * own);
            for i in 0..own {
                let row = &square[i * own..][..own];
                x[i] = (x[i] - dot(&row[..i], &x[..i])) * row[i];
            }
            for (rest, row) in rest.iter_mut().zip(below.chunks_exact(own.max(1))) {
                *rest -= dot(row, x);
            }
        };
        let up = |f: usize| {
            let front = &fronts[f];
            let (x, rest) = (own_of(front), rest_of(front));
            for (to, node) in rest.chunks_exact_mut(d).zip(&front.nodes[front.own..]) {
                // SAFETY: see above.
                to.copy_from_slice(unsafe { values.part(d * *node as usize, d) });
            }
            let own = x.len();
            let (square, below) = factors[f].split_at(own * own);
            let subtract = |x: &mut [f32], row: &[f32], by: f32| x.iter_mut().zip(row).for_each(|(x, l)| *x -= l * by);
            for (by, row) in rest.iter().zip(below.chunks_exact(own.max(1))) {
                subtract(x, row, *by);
            }
            for i in (0..own).rev() {
                let row = &square[i * own..][..own];
                x[i] *= row[i];
                let by = x[i];
                subtract(&mut x[..i], row, by);
            }
        };
        pool.run(self.trees.len(), 1, &|t| self.trees[t].clone().for_each(down));
        self.top.iter().copied().for_each(down);
        self.top.iter().rev().copied().for_each(up);
        pool.run(self.trees.len(), 1, &|t| self.trees[t].clone().rev().for_each(up));
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let ((a2, a1), (b2, b1)) = (a.as_chunks::<2>(), b.as_chunks::<2>());
    let times = |a: &[f32; 8], b: &[f32; 8]| f32x8::from_array(*a) * f32x8::from_array(*b);
    let mut sums = [f32x8::splat(0.0); 2];
    for (a, b) in a2.iter().zip(b2) {
        sums[0] += times(&a[0], &b[0]);
        sums[1] += times(&a[1], &b[1]);
    }
    for (a, b) in a1.iter().zip(b1) {
        sums[0] += times(a, b);
    }
    let sum = (sums[0] + sums[1]).to_array().iter().sum::<f32>();
    a_rest.iter().zip(b_rest).fold(sum, |sum, (a, b)| sum + a * b)
}

/// Cholesky's method for the first `own` columns of a symmetric matrix with `n` rows, of which only the lower half
/// counts. The diagonal gets the inverse of the pivots. False if one of them is not positive.
fn eliminate(pool: &Pool, a: &mut [f32], n: usize, own: usize) -> bool {
    let zero = f32x8::splat(0.0);
    let mut panel = vec![zero; BLOCK.min(own) * n.div_ceil(8)];
    let mut square = [[0.0f32; BLOCK]; BLOCK];
    for k in (0..own).step_by(BLOCK) {
        let block = BLOCK.min(own - k);
        for i in 0..block {
            let (done, row) = square.split_at_mut(i);
            let row = &mut row[0];
            row[..=i].copy_from_slice(&a[(k + i) * n + k..][..=i]);
            for (j, other) in done.iter().enumerate() {
                let x = (row[j] - dot(&row[..j], &other[..j])) * other[j];
                row[j] = if x.abs() < TINY { 0.0 } else { x };
            }
            let pivot = row[i] - dot(&row[..i], &row[..i]);
            if !(pivot > 0.0 && pivot.is_finite()) {
                return false;
            }
            row[i] = 1.0 / pivot.sqrt();
            a[(k + i) * n + k..][..=i].copy_from_slice(&row[..=i]);
        }
        let first = k + block;
        let left = n - first;
        // Eight rows at a time, in the panel side by side
        let groups = left.div_ceil(8);
        let grain = if left < FEW_ROWS { groups } else { 2 };
        let rows = |g: usize| (0..8.min(left - 8 * g)).map(move |r| (r, (first + 8 * g + r) * n));
        let (a, to) = (Parts::new(a), Parts::new(&mut panel));
        let square = &square;
        pool.run(groups, grain, &|g| {
            // SAFETY: every group has its own rows and its own piece of the panel.
            let (row_of, x) = unsafe { (|row: usize| a.part(row + k, block), to.part(g * block, block)) };
            for (r, row) in rows(g) {
                x.iter_mut().zip(row_of(row)).for_each(|(x, a)| x[r] = *a);
            }
            for (j, l) in square[..block].iter().enumerate() {
                let (done, x) = x.split_at_mut(j);
                let sum = done.iter().zip(l).fold(x[0], |sum, (x, l)| sum - *x * f32x8::splat(*l));
                let value = sum * f32x8::splat(l[j]);
                x[0] = value.abs().simd_lt(f32x8::splat(TINY)).select(zero, value);
            }
            for (r, row) in rows(g) {
                x.iter().zip(row_of(row)).for_each(|(x, a)| *a = x[r]);
            }
        });
        let panel = &panel;
        pool.run(groups, grain, &|g| {
            let x = &panel[g * block..][..block];
            // Four columns at a time up to the diagonal
            for columns in (0..(8 * g + 8).min(left)).step_by(4) {
                let y = &panel[columns / 8 * block..][..block];
                let mut sums = [zero; 4];
                for (x, y) in x.iter().zip(y) {
                    let y = &y.as_array()[columns % 8..][..4];
                    sums.iter_mut()
                        .zip(y)
                        .for_each(|(sum, y)| *sum += *x * f32x8::splat(*y));
                }
                for (r, row) in rows(g) {
                    // SAFETY: every group has its own rows.
                    let to = unsafe { a.part(row + first + columns, 4.min(left - columns)) };
                    to.iter_mut().zip(&sums).for_each(|(to, sum)| *to -= sum[r]);
                }
            }
        });
    }
    true
}
