//! The preconditioner on a free mesh: one V-cycle of multigrid by smoothed aggregation (Vaněk, Mandel, Brezina 1996).
//!
//! The finest level, with most of the memory, computes in single precision. The others use double: rounded, their
//! matrix would hide the bending of slender parts, which only the coarse levels see.
//!
//! The nodes of a level are joined to small groups, the nodes of the next one. Between the levels the `M` motions pass
//! that cost no energy: the six rigid motions of elasticity, or the constant of the filter. A node of the finest level
//! has `B` components, one of the others `M`. Groups and patterns come from the mesh and stay; the numbers follow the
//! density.

use super::sorted::NONE;
use super::sparse::{Graph, Groups, Pattern};
use crate::banded::Banded;
use crate::job::{Context, JobError, try_collect, try_vec};
use crate::math::powi;
use crate::pool::{Parts, Pool};
use crate::vector::{change_by, chebyshev, convert, sum};
use std::ops::{Add, AddAssign, Mul, Neg, Range, SubAssign};
use std::sync::Arc;

/// The estimate of the largest eigenvalue comes from below.
const MARGIN: f64 = 1.05;
/// Products for the first estimate, which has no vector to start from.
const FIRST: usize = 30;
/// A level with fewer unknowns is solved directly.
const COARSEST: usize = 600;
/// A pivot of that level below this share of its diagonal entry is lost in the rounding of the finest level, which is in
/// single precision.
const FREE: f64 = 1e-7;
const ROWS: usize = 256;
/// A pivot below this share of its diagonal entry is lost in single precision; its direction is left out.
const LOST: f64 = 1e-6;

/// A neighbor counts for the groups up to this multiple of the distance to the nearest one. Flatter cells are joined
/// across their thin side only, because they are stiff in that direction.
const REACH: f64 = 2.5;

pub trait Real:
    Copy + Default + Send + Sync + Add<Output = Self> + Mul<Output = Self> + AddAssign + SubAssign + Neg<Output = Self>
{
    fn of(x: f64) -> Self;
    fn wide(self) -> f64;
}

impl Real for f32 {
    #[inline(always)]
    fn of(x: f64) -> Self {
        x as f32
    }

    #[inline(always)]
    fn wide(self) -> f64 {
        f64::from(self)
    }
}

impl Real for f64 {
    #[inline(always)]
    fn of(x: f64) -> Self {
        x
    }

    #[inline(always)]
    fn wide(self) -> f64 {
        self
    }
}

/// `C` columns of `R` values.
type Block<T, const R: usize, const C: usize> = [[T; R]; C];

#[inline(always)]
fn add_product<T: Real, const R: usize, const K: usize, const C: usize>(
    a: &Block<T, R, K>,
    b: &Block<T, K, C>,
    c: &mut Block<T, R, C>,
) {
    for (c, b) in c.iter_mut().zip(b) {
        for (a, b) in a.iter().zip(b) {
            for (c, a) in c.iter_mut().zip(a) {
                *c += *a * *b;
            }
        }
    }
}

fn turned<T: Copy, const R: usize, const C: usize>(a: &Block<T, R, C>) -> Block<T, C, R> {
    std::array::from_fn(|r| std::array::from_fn(|c| a[c][r]))
}

#[inline(always)]
fn times<T: Real, const R: usize, const C: usize>(a: &Block<T, R, C>, x: &[T; C]) -> [T; R] {
    let mut y = [T::default(); R];
    for (a, x) in a.iter().zip(x) {
        for (y, a) in y.iter_mut().zip(a) {
            *y += *a * *x;
        }
    }
    y
}

/// The inverse of a symmetric positive block by the sweep operator. Directions without stiffness get zeros.
fn inverted<T: Real, const B: usize>(block: &Block<T, B, B>) -> Block<T, B, B> {
    let mut a = block.map(|column| column.map(T::wide));
    let diagonal: [f64; B] = std::array::from_fn(|i| a[i][i]);
    let mut kept = [true; B];
    for p in 0..B {
        let pivot = a[p][p];
        kept[p] = pivot > LOST * diagonal[p];
        if !kept[p] {
            continue;
        }
        for i in (0..B).filter(|i| *i != p) {
            for j in (0..B).filter(|j| *j != p) {
                a[i][j] -= a[i][p] * a[p][j] / pivot;
            }
        }
        for i in (0..B).filter(|i| *i != p) {
            a[i][p] /= pivot;
            a[p][i] /= pivot;
        }
        a[p][p] = -1.0 / pivot;
    }
    std::array::from_fn(|i| std::array::from_fn(|j| T::of(if kept[i] && kept[j] { -a[i][j] } else { 0.0 })))
}

fn change<T: Send, const N: usize>(
    pool: &Pool,
    size: usize,
    arrays: [&mut [T]; N],
    task: impl Fn(Range<usize>, [&mut [T]; N]) + Sync,
) {
    change_by(pool, size, 1, arrays, task);
}

/// Calls `row(i, target)` for every row, where `target` are the elements of `to` for its entries, with `size` rows in
/// one work item.
fn each_row<T: Send>(pool: &Pool, size: usize, pattern: &Pattern, to: &mut [T], row: impl Fn(usize, &mut [T]) + Sync) {
    assert_eq!(to.len(), pattern.entries());
    let to = Parts::new(to);
    pool.run(pattern.rows().div_ceil(size), 1, &|item| {
        for i in item * size..((item + 1) * size).min(pattern.rows()) {
            let entries = pattern.row(i);
            // SAFETY: every row has its own entries.
            row(i, unsafe { to.part(entries.start, entries.len()) });
        }
    });
}

enum Entries {
    /// Both sides of the diagonal are stored.
    Full(Pattern),
    Half(Arc<Graph>),
}

impl Entries {
    fn pattern(&self) -> &Pattern {
        match self {
            Entries::Full(pattern) => pattern,
            Entries::Half(graph) => &graph.full,
        }
    }

    /// The block of entry `k` of [`Entries::pattern`], which lies in row `i`.
    #[inline(always)]
    fn block<T: Real, const B: usize>(&self, blocks: &[Block<T, B, B>], i: usize, k: usize) -> Block<T, B, B> {
        match self {
            Entries::Full(_) => blocks[k],
            Entries::Half(graph) => {
                let block = &blocks[graph.stored[k] as usize];
                if graph.full.column(k) < i {
                    turned(block)
                } else {
                    *block
                }
            }
        }
    }
}

struct Matrix<T, const B: usize> {
    entries: Entries,
    blocks: Vec<Block<T, B, B>>,
}

impl<T: Real, const B: usize> Matrix<T, B> {
    fn new(entries: Entries) -> Result<Self, JobError> {
        let stored = match &entries {
            Entries::Full(pattern) => pattern,
            Entries::Half(graph) => &graph.half,
        };
        let blocks = try_vec([[T::default(); B]; B], stored.entries())?;
        Ok(Self { entries, blocks })
    }

    fn pattern(&self) -> &Pattern {
        self.entries.pattern()
    }

    #[inline(always)]
    fn block(&self, i: usize, k: usize) -> Block<T, B, B> {
        self.entries.block(&self.blocks, i, k)
    }

    fn subtract_product(&self, pool: &Pool, x: &[[T; B]], y: &mut [[T; B]]) {
        match &self.entries {
            Entries::Half(graph) => graph.add_product(pool, -T::of(1.0), &self.blocks, x, y),
            Entries::Full(pattern) => change(pool, 64, [y], |piece, [y]| {
                for (i, y) in piece.zip(y) {
                    let mut sum = [T::default(); B];
                    for (&j, block) in pattern.columns(i).iter().zip(&self.blocks[pattern.row(i)]) {
                        for (sum, value) in sum.iter_mut().zip(times(block, &x[j as usize])) {
                            *sum += value;
                        }
                    }
                    for (y, sum) in y.iter_mut().zip(sum) {
                        *y -= sum;
                    }
                }
            }),
        }
    }
}

/// Smooths with a Chebyshev polynomial over the inverted blocks of the diagonal, for the eigenvalues from the largest
/// down to its `range`-th part.
#[derive(Clone, Copy)]
pub struct Smoothing {
    pub degree: usize,
    pub range: f64,
}

struct Level<T, const B: usize> {
    matrix: Matrix<T, B>,
    x: Vec<[T; B]>,
    b: Vec<[T; B]>,
}

impl<T: Real, const B: usize> Level<T, B> {
    fn new(entries: Entries) -> Result<Self, JobError> {
        let matrix = Matrix::new(entries)?;
        let nodes = matrix.pattern().rows();
        Ok(Self {
            matrix,
            x: try_vec([T::default(); B], nodes)?,
            b: try_vec([T::default(); B], nodes)?,
        })
    }
}

/// Any vector without symmetry, always the same one.
fn probe<T: Real, const B: usize>(nodes: usize) -> Result<Vec<[T; B]>, JobError> {
    try_collect((0..nodes).map(|i| std::array::from_fn(|c| T::of(((i * B + c) * 7919 % 1009) as f64 / 504.0 - 1.0))))
}

/// [`Step::largest`] and [`Step::probe`]
type Estimate<T, const B: usize> = (f64, Vec<[T; B]>);

/// Those of the finest level and of the coarser ones.
pub struct Estimates<const B: usize, const M: usize>(Estimate<f32, B>, Vec<Estimate<f64, M>>);

/// Smoothing on a level, and the way from there to the next one.
struct Step<T, const B: usize, const M: usize> {
    inverse: Vec<Block<T, B, B>>,
    largest: f64,
    /// The vector whose growth measures `largest`.
    probe: Vec<[T; B]>,
    r: Vec<[T; B]>,
    d: Vec<[T; B]>,
    /// Of each node; [`NONE`] for a node that is held in all directions.
    group: Vec<u32>,
    /// Of each group, orthonormal, as the values at its nodes.
    motions: Vec<Block<T, B, M>>,
    /// The motions of the nodes, and those of the groups in the new ones, where some neighbors are not near.
    #[allow(clippy::type_complexity)]
    beyond: Option<(Vec<[[f64; B]; M]>, Vec<[[f64; M]; M]>)>,
    /// The interpolation P: rows are nodes, columns groups.
    p: Pattern,
    p_blocks: Vec<Block<T, B, M>>,
    /// Its entries by group.
    by_group: (Pattern, Vec<u32>),
    kp: Pattern,
    /// The rows of P by the groups they touch.
    rows: Groups,
}

/// What the groups are made from.
pub struct Nodes<const B: usize, const M: usize> {
    pub points: Vec<[f64; 3]>,
    /// Without energy, each as its values at the node.
    pub motions: Vec<[[f64; B]; M]>,
}

/// The entries between nodes that are close compared to the nearest neighbor of both.
fn near(pool: &Pool, graph: &Pattern, points: &[[f64; 3]]) -> Result<Pattern, JobError> {
    let distance = |i: usize, j: usize| (0..3).map(|d| powi(points[i][d] - points[j][d], 2)).sum::<f64>();
    let others = |i: usize| graph.columns(i).iter().map(|j| *j as usize).filter(move |j| *j != i);
    let mut nearest = try_vec([0.0; 1], graph.rows())?;
    change(pool, ROWS, [&mut nearest], |piece, [nearest]| {
        for (i, nearest) in piece.zip(nearest) {
            *nearest = [others(i).map(|j| distance(i, j)).fold(f64::INFINITY, f64::min)];
        }
    });
    Pattern::new(pool, graph.rows(), |i, to| {
        to.push(i as u32);
        let close = |j: &usize| distance(i, *j) <= REACH * REACH * nearest[i][0].min(nearest[*j][0]);
        to.extend(others(i).filter(close).map(|j| j as u32));
    })
}

fn middles(group: &[u32], count: usize, points: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, JobError> {
    let mut sums = try_vec(([0.0; 3], 0.0), count)?;
    for (g, x) in group.iter().zip(points).filter(|(g, _)| **g != NONE) {
        let (sum, members) = &mut sums[*g as usize];
        (0..3).for_each(|d| sum[d] += x[d]);
        *members += 1.0;
    }
    Ok(sums
        .into_iter()
        .map(|(sum, members)| sum.map(|x| x / members))
        .collect())
}

/// Joins each node with its free neighbors; the rest goes where most of its neighbors are. Returns the group of each
/// node and the number of groups.
fn groups(graph: &Pattern, held: &[bool]) -> Result<(Vec<u32>, usize), JobError> {
    let nodes = graph.rows();
    let mut group = try_vec(NONE, nodes)?;
    let mut count = 0;
    let neighbors = |i: usize| graph.columns(i).iter().map(|j| *j as usize).filter(|j| !held[*j]);
    for i in (0..nodes).filter(|i| !held[*i]) {
        if neighbors(i).all(|j| group[j] == NONE) {
            neighbors(i).for_each(|j| group[j] = count);
            count += 1;
        }
    }
    let first = group.clone();
    let mut votes: Vec<(u32, u32)> = vec![];
    for i in (0..nodes).filter(|i| !held[*i] && first[*i] == NONE) {
        votes.clear();
        for g in neighbors(i).map(|j| first[j]).filter(|g| *g != NONE) {
            match votes.iter_mut().find(|v| v.1 == g) {
                Some(vote) => vote.0 += 1,
                None => votes.push((1, g)),
            }
        }
        // A node of the rest has a neighbor in a group, otherwise it would have founded one.
        if let Some((_, g)) = votes.iter().max() {
            group[i] = *g;
        }
    }
    Ok((group, count as usize))
}

/// Makes the motions orthonormal on each group. Returns their values at the nodes, and the old ones expressed in the
/// new: the motions of the next level. A motion that a group cannot do becomes zero.
#[allow(clippy::type_complexity)]
fn orthonormal<T: Real, const B: usize, const M: usize>(
    group: &[u32],
    count: usize,
    motions: &[[[f64; B]; M]],
) -> Result<(Vec<Block<T, B, M>>, Vec<[[f64; M]; M]>), JobError> {
    let mut members = try_vec(vec![], count)?;
    for (i, g) in group.iter().enumerate().filter(|(_, g)| **g != NONE) {
        members[*g as usize].push(i);
    }
    let mut local = try_vec([[T::default(); B]; M], group.len())?;
    let mut next = try_vec([[0.0; M]; M], count)?;
    for (members, next) in members.iter().zip(&mut next) {
        let mut q: [Vec<f64>; M] = std::array::from_fn(|m| members.iter().flat_map(|i| motions[*i][m]).collect());
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        for m in 0..M {
            let (done, rest) = q.split_at_mut(m);
            let own = &mut rest[0];
            let before = dot(own, own).sqrt();
            // Gram and Schmidt twice, against rounding
            for _ in 0..2 {
                for (other, next) in done.iter().zip(&mut next[m]) {
                    let share = dot(other, own);
                    *next += share;
                    own.iter_mut().zip(other).for_each(|(own, other)| *own -= share * other);
                }
            }
            let left = dot(own, own).sqrt();
            let scale = if left > 1e-6 * before { 1.0 / left } else { 0.0 };
            next[m][m] = if scale > 0.0 { left } else { 0.0 };
            own.iter_mut().for_each(|x| *x *= scale);
        }
        for (place, i) in members.iter().enumerate() {
            local[*i] = std::array::from_fn(|m| std::array::from_fn(|c| T::of(q[m][B * place + c])));
        }
    }
    Ok((local, next))
}

fn norm<T: Real, const B: usize>(pool: &Pool, x: &[[T; B]]) -> f64 {
    let square = |x: &[T; B]| x.iter().map(|x| x.wide() * x.wide()).sum::<f64>();
    sum(pool, x.len(), |piece| x[piece].iter().map(square).sum()).sqrt()
}

impl<T: Real, const B: usize, const M: usize> Step<T, B, M> {
    /// Also returns the pattern of the next level and its nodes.
    #[allow(clippy::type_complexity)]
    fn new(
        cx: &Context<'_>,
        graph: &Pattern,
        held: &[bool],
        nodes: &Nodes<B, M>,
    ) -> Result<(Self, Pattern, Nodes<M, M>), JobError> {
        let (Nodes { points, motions }, pool) = (nodes, cx.pool);
        let nodes = graph.rows();
        let close = near(pool, graph, points)?;
        let mut near = &close;
        let (mut group, mut count) = groups(near, held)?;
        // Where most nodes have a distance to all others, the level would hardly shrink.
        if 4 * count > 3 * nodes {
            near = graph;
            (group, count) = groups(near, held)?;
        }
        let (local, next_motions) = orthonormal(&group, count, motions)?;
        let next_nodes = Nodes {
            points: middles(&group, count, points)?,
            motions: next_motions,
        };
        let beyond = if near.entries() < graph.entries() {
            Some((motions.clone(), next_nodes.motions.clone()))
        } else {
            None
        };
        cx.check_cancelled()?;
        let p = Pattern::new(pool, nodes, |i, to| {
            if group[i] != NONE {
                to.extend(
                    near.columns(i)
                        .iter()
                        .map(|j| group[*j as usize])
                        .filter(|g| *g != NONE),
                );
            }
        })?;
        let by_group = p.transposed(count)?;
        cx.check_cancelled()?;
        let kp = Pattern::new(pool, nodes, |i, to| {
            if group[i] != NONE {
                graph.columns(i).iter().for_each(|j| to.extend(p.columns(*j as usize)));
            }
        })?;
        cx.check_cancelled()?;
        let next = Pattern::new(pool, count, |i, to| {
            by_group
                .0
                .columns(i)
                .iter()
                .for_each(|f| to.extend(kp.columns(*f as usize)));
        })?;
        let rows = Groups::new(nodes, count, |i| p.columns(i))?;
        cx.check_cancelled()?;
        let step = Self {
            inverse: try_vec([[T::default(); B]; B], nodes)?,
            largest: 0.0,
            probe: probe(nodes)?,
            r: try_vec([T::default(); B], nodes)?,
            d: try_vec([T::default(); B], nodes)?,
            group,
            motions: local,
            beyond,
            p_blocks: try_vec([[T::default(); B]; M], p.entries())?,
            p,
            by_group,
            rows,
            kp,
        };
        Ok((step, next, next_nodes))
    }

    /// Takes over a new matrix of the level and computes that of the next one in double precision.
    fn update(
        &mut self,
        cx: &Context<'_>,
        matrix: &Matrix<T, B>,
        exact: &[Block<f64, B, B>],
        next: &mut Matrix<f64, M>,
    ) -> Result<(), JobError> {
        let pool = cx.pool;
        change(pool, ROWS, [&mut self.inverse], |piece, [inverse]| {
            for (i, inverse) in piece.zip(inverse) {
                let pattern = matrix.pattern();
                *inverse = inverted(&matrix.block(i, pattern.find(i, i as u32)));
            }
        });
        self.measure(cx, matrix)?;
        self.interpolate(pool, matrix);
        cx.check_cancelled()?;

        // The next matrix is the sum of Pᵀ K P over the rows of K. Columns ascend in every pattern and each sum has all
        // those of its terms, so one walk along the row finds them.
        let Entries::Full(pattern) = &next.entries else {
            unreachable!("only the finest level stores one half")
        };
        change(pool, ROWS, [&mut next.blocks], |_, [blocks]| blocks.fill([[0.0; M]; M]));
        let to = Parts::new(&mut next.blocks);
        let (graph, p, p_blocks) = (matrix.pattern(), &self.p, &self.p_blocks);
        self.rows.run(pool, &|rows| {
            let mut kp = vec![];
            for i in rows.filter(|i| !p.row(*i).is_empty()) {
                let kp_columns = self.kp.columns(i);
                kp.clear();
                kp.resize(kp_columns.len(), [[0.0; B]; M]);
                for k in graph.row(i) {
                    let (j, block) = (graph.column(k), matrix.entries.block(exact, i, k));
                    let mut at = 0;
                    for (c, p) in p.columns(j).iter().zip(&p_blocks[p.row(j)]) {
                        while kp_columns[at] != *c {
                            at += 1;
                        }
                        add_product(&block, &p.map(|c| c.map(T::wide)), &mut kp[at]);
                    }
                }
                for (g, p) in p.columns(i).iter().zip(&p_blocks[p.row(i)]) {
                    let (p, row) = (turned(&p.map(|c| c.map(T::wide))), pattern.row(*g as usize));
                    // SAFETY: a row of the next level belongs to its group, and no other item of these touches that.
                    let to = unsafe { to.part(row.start, row.len()) };
                    let mut at = 0;
                    for (c, kp) in kp_columns.iter().zip(&kp).filter(|(c, _)| *c >= g) {
                        while pattern.column(row.start + at) != *c as usize {
                            at += 1;
                        }
                        add_product(&p, kp, &mut to[at]);
                    }
                }
            }
        });
        pool.run(pattern.rows().div_ceil(ROWS), 1, &|item| {
            for i in item * ROWS..((item + 1) * ROWS).min(pattern.rows()) {
                for k in pattern.row(i).take_while(|k| pattern.column(*k) < i) {
                    let other = pattern.find(pattern.column(k), i as u32);
                    // SAFETY: only entries below the diagonal are written, each by its row, and only others are read.
                    unsafe { to.part(k, 1)[0] = turned(&to.part(other, 1)[0]) };
                }
            }
        });
        cx.check_cancelled()
    }

    /// Measures the largest eigenvalue of D⁻¹ K by repeated products, starting from the vector of the last time.
    fn measure(&mut self, cx: &Context<'_>, matrix: &Matrix<T, B>) -> Result<(), JobError> {
        let (pool, mut growth) = (cx.pool, 0.0);
        for _ in 0..if self.largest == 0.0 { FIRST } else { 3 } {
            cx.check_cancelled()?;
            let scale = T::of(1.0 / norm(pool, &self.probe));
            change(pool, ROWS, [&mut self.probe, &mut self.r], |_, [probe, r]| {
                probe.as_flattened_mut().iter_mut().for_each(|x| *x = scale * *x);
                r.fill([T::default(); B]);
            });
            matrix.subtract_product(pool, &self.probe, &mut self.r);
            let (r, inverse) = (&self.r, &self.inverse);
            change(pool, ROWS, [&mut self.probe], |piece, [probe]| {
                for ((x, r), inverse) in probe.iter_mut().zip(&r[piece.clone()]).zip(&inverse[piece]) {
                    *x = times(inverse, r);
                }
            });
            growth = norm(pool, &self.probe);
        }
        // A few products find a sudden rise only in part, so an old bound is given up slowly.
        let (new, old) = (MARGIN * growth, 0.98 * self.largest);
        self.largest = if new > old { new } else { old };
        cx.check_cancelled()
    }

    fn swap(&mut self, (largest, probe): &mut Estimate<T, B>) {
        std::mem::swap(&mut self.largest, largest);
        std::mem::swap(&mut self.probe, probe);
    }

    /// The motions of group `g` as they go on at node `j` outside of it.
    fn continued(&self, g: usize, j: usize) -> Block<T, B, M> {
        let Some((motions, next)) = &self.beyond else {
            return [[T::default(); B]; M];
        };
        let mut q = motions[j];
        for (m, next) in next[g].iter().enumerate() {
            let (done, rest) = q.split_at_mut(m);
            for (other, share) in done.iter().zip(next) {
                rest[0].iter_mut().zip(other).for_each(|(x, other)| *x -= share * other);
            }
            let length = next[m];
            let scale = if length > 0.0 { 1.0 / length } else { 0.0 };
            rest[0].iter_mut().for_each(|x| *x *= scale);
        }
        q.map(|c| c.map(T::of))
    }

    /// P = (1 - ω D⁻¹ K) applied to the motions of the groups, with ω = 4/3 through the largest eigenvalue. Neighbors
    /// in groups that are not near move with the group of the node itself, so that they add no entries. The rigid
    /// motions stay exact.
    fn interpolate(&mut self, pool: &Pool, matrix: &Matrix<T, B>) {
        let factor = T::of(4.0 / 3.0 / self.largest);
        let mut p_blocks = std::mem::take(&mut self.p_blocks);
        let (graph, group, motions, inverse) = (matrix.pattern(), &self.group, &self.motions, &self.inverse);
        each_row(pool, ROWS, &self.p, &mut p_blocks, |i, to| {
            if to.is_empty() {
                return;
            }
            let columns = self.p.columns(i);
            let mut sums = [[[T::default(); B]; M]; 32];
            let mut more = vec![];
            let sums = if to.len() <= sums.len() {
                &mut sums[..to.len()]
            } else {
                more.resize(to.len(), [[T::default(); B]; M]);
                &mut more[..]
            };
            for k in graph.row(i) {
                let j = graph.column(k);
                if let Some(at) = columns.iter().position(|c| *c == group[j]) {
                    add_product(&matrix.block(i, k), &motions[j], &mut sums[at]);
                } else if group[j] != NONE
                    && let Some(at) = columns.iter().position(|c| *c == group[i])
                {
                    let motions = self.continued(group[i] as usize, j);
                    add_product(&matrix.block(i, k), &motions, &mut sums[at]);
                }
            }
            for ((to, sum), column) in to.iter_mut().zip(sums).zip(columns) {
                *to = if *column == group[i] {
                    motions[i]
                } else {
                    [[T::default(); B]; M]
                };
                add_product(&inverse[i].map(|c| c.map(|x| -factor * x)), sum, to);
            }
        });
        self.p_blocks = p_blocks;
    }

    /// `r` is the residual before and after, but with `last` it is not needed afterwards.
    fn smooth(&mut self, pool: &Pool, smoothing: Smoothing, matrix: &Matrix<T, B>, x: &mut [[T; B]], last: bool) {
        let factors = chebyshev(self.largest / smoothing.range, self.largest);
        for (step, (keep, add)) in (1..=smoothing.degree).zip(factors) {
            let (r, inverse) = (&self.r, &self.inverse);
            let (k, a) = (T::of(keep), T::of(add));
            change(pool, ROWS, [&mut self.d, &mut *x], |piece, [d, x]| {
                for (((d, x), r), inverse) in d.iter_mut().zip(x).zip(&r[piece.clone()]).zip(&inverse[piece]) {
                    let z = times(inverse, r);
                    for c in 0..B {
                        d[c] = k * d[c] + a * z[c];
                        x[c] += d[c];
                    }
                }
            });
            if last && step == smoothing.degree {
                return;
            }
            matrix.subtract_product(pool, &self.d, &mut self.r);
        }
    }

    fn restrict(&self, pool: &Pool, b: &mut [[f64; M]]) {
        let (pattern, entry) = &self.by_group;
        change(pool, 64, [b], |piece, [b]| {
            for (i, b) in piece.zip(b) {
                let mut sum = [T::default(); M];
                for k in pattern.row(i) {
                    let (p, r) = (&self.p_blocks[entry[k] as usize], &self.r[pattern.column(k)]);
                    for (sum, p) in sum.iter_mut().zip(p) {
                        let mut part = T::default();
                        for (p, r) in p.iter().zip(r) {
                            part += *p * *r;
                        }
                        *sum += part;
                    }
                }
                *b = sum.map(T::wide);
            }
        });
    }

    /// `x` += P `e`, and the residual follows.
    fn prolong(&mut self, pool: &Pool, matrix: &Matrix<T, B>, e: &[[f64; M]], x: &mut [[T; B]]) {
        let (p, p_blocks) = (&self.p, &self.p_blocks);
        change(pool, ROWS, [&mut self.d, x], |piece, [d, x]| {
            for ((i, d), x) in piece.zip(d).zip(x) {
                *d = [T::default(); B];
                for (g, p) in p.columns(i).iter().zip(&p_blocks[p.row(i)]) {
                    for (d, value) in d.iter_mut().zip(times(p, &e[*g as usize].map(T::of))) {
                        *d += value;
                    }
                }
                for (x, d) in x.iter_mut().zip(d) {
                    *x += *d;
                }
            }
        });
        matrix.subtract_product(pool, &self.d, &mut self.r);
    }
}

struct Coarse<const M: usize> {
    level: Level<f64, M>,
    step: Option<Step<f64, M, M>>,
}

pub struct Multigrid<const B: usize, const M: usize> {
    smoothing: Smoothing,
    finest: Level<f32, B>,
    step: Step<f32, B, M>,
    coarser: Vec<Coarse<M>>,
    direct: Banded,
    solution: Vec<f64>,
}

impl<const B: usize, const M: usize> Multigrid<B, M> {
    /// `held` marks nodes without a free component.
    pub fn new(
        cx: &Context<'_>,
        graph: Arc<Graph>,
        smoothing: Smoothing,
        held: &[bool],
        nodes: &Nodes<B, M>,
    ) -> Result<Self, JobError> {
        let (step, mut pattern, mut places) = Step::new(cx, &graph.full, held, nodes)?;
        let finest = Level::new(Entries::Half(graph))?;
        let mut coarser = vec![];
        loop {
            cx.check_cancelled()?;
            let nodes = pattern.rows();
            let next = if M * nodes > COARSEST {
                let next = Step::new(cx, &pattern, &try_vec(false, nodes)?, &places)?;
                // Bodies without contact are never joined.
                Some(next).filter(|(_, pattern, _)| pattern.rows() < nodes)
            } else {
                None
            };
            let level = Level::new(Entries::Full(pattern))?;
            let Some((step, below, passed)) = next else {
                let pattern = level.matrix.pattern();
                let reach =
                    (0..nodes).flat_map(|i| pattern.columns(i).iter().map(move |j| i.saturating_sub(*j as usize)));
                let direct = Banded::new(M * nodes, M * (reach.max().unwrap_or(0) + 1) - 1, FREE)?;
                coarser.push(Coarse { level, step: None });
                return Ok(Self {
                    smoothing,
                    finest,
                    step,
                    coarser,
                    direct,
                    solution: try_vec(0.0, M * nodes)?,
                });
            };
            let step = Some(step);
            coarser.push(Coarse { level, step });
            (pattern, places) = (below, passed);
        }
    }

    /// Restarts and returns the estimates of the eigenvalues, for a matrix that has little to do with the one before.
    pub fn forget(&mut self) -> Result<Estimates<B, M>, JobError> {
        let steps = self.coarser.iter().filter_map(|coarse| coarse.step.as_ref());
        let coarser = steps.map(|step| Ok((0.0, probe(step.probe.len())?)));
        let mut estimates = Estimates(
            (0.0, probe(self.step.probe.len())?),
            coarser.collect::<Result<_, JobError>>()?,
        );
        self.swap(&mut estimates);
        Ok(estimates)
    }

    /// Raised if they turn out too low, so that [`Multigrid::solve`] is not positive. The next [`Multigrid::update`] starts from them.
    pub fn scale_estimates(&mut self, by: f64) {
        self.step.largest *= by;
        let steps = self.coarser.iter_mut().filter_map(|coarse| coarse.step.as_mut());
        steps.for_each(|step| step.largest *= by);
    }

    pub fn swap(&mut self, Estimates(finest, coarser): &mut Estimates<B, M>) {
        self.step.swap(finest);
        let steps = self.coarser.iter_mut().filter_map(|coarse| coarse.step.as_mut());
        steps.zip(coarser).for_each(|(step, estimate)| step.swap(estimate));
    }

    /// `blocks` are those for the entries of [`Graph::half`], in the range of single precision.
    pub fn update(&mut self, cx: &Context<'_>, blocks: &[Block<f64, B, B>]) -> Result<(), JobError> {
        let to = &mut self.finest.matrix.blocks;
        convert(
            cx.pool,
            [blocks.as_flattened().as_flattened()],
            [to.as_flattened_mut().as_flattened_mut()],
            |x| x as f32,
        );
        let Some((first, _)) = self.coarser.split_first_mut() else {
            return Ok(());
        };
        self.step
            .update(cx, &self.finest.matrix, blocks, &mut first.level.matrix)?;
        for l in 1..self.coarser.len() {
            let (done, rest) = self.coarser.split_at_mut(l);
            if let Coarse {
                level,
                step: Some(step),
            } = &mut done[l - 1]
            {
                step.update(cx, &level.matrix, &level.matrix.blocks, &mut rest[0].level.matrix)?;
            }
        }
        if let Some(Coarse { level, .. }) = self.coarser.last() {
            self.direct.clear();
            let pattern = level.matrix.pattern();
            for i in 0..pattern.rows() {
                for k in pattern.row(i) {
                    for (c, column) in level.matrix.blocks[k].iter().enumerate() {
                        for (r, value) in column.iter().enumerate() {
                            let (row, column) = (M * i + r, M * pattern.column(k) + c);
                            if column <= row {
                                self.direct.set(row, column, *value);
                            }
                        }
                    }
                }
            }
            self.direct.factorize();
        }
        Ok(())
    }

    pub fn right_hand_side(&mut self) -> &mut [[f32; B]] {
        &mut self.finest.b
    }

    /// One V-cycle: linear, symmetric and positive in the right-hand side, up to rounding.
    pub fn solve(&mut self, pool: &Pool) -> &[[f32; B]] {
        let (direct, solution) = (&self.direct, &mut self.solution);
        let mut end = |level: &mut Level<f64, M>| {
            solution.copy_from_slice(level.b.as_flattened());
            direct.solve(solution);
            level.x.as_flattened_mut().copy_from_slice(solution);
        };
        cycle(
            pool,
            self.smoothing,
            &mut self.finest,
            &mut self.step,
            &mut self.coarser,
            &mut end,
        );
        &self.finest.x
    }
}

fn cycle<T: Real, const B: usize, const M: usize>(
    pool: &Pool,
    smoothing: Smoothing,
    level: &mut Level<T, B>,
    step: &mut Step<T, B, M>,
    coarser: &mut [Coarse<M>],
    end: &mut dyn FnMut(&mut Level<f64, M>),
) {
    let Some((next, rest)) = coarser.split_first_mut() else {
        return;
    };
    let b = &level.b;
    change(pool, ROWS, [&mut level.x, &mut step.r], |piece, [x, r]| {
        x.fill([T::default(); B]);
        r.copy_from_slice(&b[piece]);
    });
    step.smooth(pool, smoothing, &level.matrix, &mut level.x, false);
    step.restrict(pool, &mut next.level.b);
    match &mut next.step {
        Some(below) => cycle(pool, smoothing, &mut next.level, below, rest, end),
        None => end(&mut next.level),
    }
    step.prolong(pool, &level.matrix, &next.level.x, &mut level.x);
    step.smooth(pool, smoothing, &level.matrix, &mut level.x, true);
}
