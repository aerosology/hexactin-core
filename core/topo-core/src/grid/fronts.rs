//! A direct solver for the nodes of a plane grid: Cholesky's method on small dense matrices, the fronts. The order of
//! elimination comes from cutting the grid in halves again and again: first the insides of the parts, each for itself,
//! and last the lines that separate them. In single precision, so as a preconditioner.

use crate::job::{Context, JobError, try_vec};
use crate::pool::{Parts, Pool};
use std::ops::Range;
use std::simd::f32x8;

/// A rectangle with at most this many nodes is not cut any more.
const LEAF: usize = 20;
/// The threads share out rectangles with this part of all nodes; the lines between those come one after another.
const SHARE: usize = 24;
/// But not smaller ones than this.
const SMALLEST_SHARE: usize = 200;
/// Columns eliminated at once.
const BLOCK: usize = 64;
/// Fewer rows than this are not worth a second thread.
const FEW_ROWS: usize = 150;
/// Of all factors together, 1 GB. The memory of a page ends at 4 GB.
const MOST: usize = 1 << 28;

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
    /// Those with a corner among the own nodes and none eliminated before, with the numbers of their corners in `nodes`.
    cells: Vec<(u32, [u32; 4])>,
    /// Of all below this one; they come right before it.
    first: usize,
    /// Of the rectangle
    size: usize,
}

/// The number of a node without a cell
const NONE: u32 = u32::MAX;

pub struct Fronts {
    /// Per node
    unknowns: usize,
    /// When each node of the grid is eliminated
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

struct Cutter<'a> {
    nodes: [usize; 2],
    used: &'a [bool],
    /// When a node is eliminated
    order: Vec<u32>,
    next: u32,
    fronts: Vec<Front>,
}

impl Cutter<'_> {
    /// Returns the front of a rectangle of nodes, unless none of them is used.
    fn cut(&mut self, x: Range<usize>, y: Range<usize>) -> Option<usize> {
        let first = self.fronts.len();
        let (width, height) = (x.len(), y.len());
        let (line, parts) = if width * height <= LEAF {
            ((x.clone(), y.clone()), vec![])
        } else if width >= height {
            let at = x.start + width / 2;
            let parts = vec![(x.start..at, y.clone()), (at + 1..x.end, y.clone())];
            ((at..at + 1, y.clone()), parts)
        } else {
            let at = y.start + height / 2;
            let parts = vec![(x.clone(), y.start..at), (x.clone(), at + 1..y.end)];
            ((x.clone(), at..at + 1), parts)
        };
        let children: Vec<usize> = parts.into_iter().filter_map(|(x, y)| self.cut(x, y)).collect();

        let [nx, ny] = self.nodes;
        let used = |x: Range<usize>, y: Range<usize>| {
            let all = y.flat_map(move |j| x.clone().map(move |i| i + nx * j));
            all.filter(|node| self.used[*node]).map(|node| node as u32)
        };
        let mut nodes: Vec<u32> = used(line.0, line.1).collect();
        let own = nodes.len();
        let wide = x.start.saturating_sub(1)..(x.end + 1).min(nx);
        if y.start > 0 {
            nodes.extend(used(wide.clone(), y.start - 1..y.start));
        }
        if x.start > 0 {
            nodes.extend(used(x.start - 1..x.start, y.clone()));
        }
        if x.end < nx {
            nodes.extend(used(x.end..x.end + 1, y.clone()));
        }
        if y.end < ny {
            nodes.extend(used(wide, y.end..y.end + 1));
        }
        if own == 0 && children.is_empty() {
            return None;
        }
        for node in &nodes[..own] {
            self.order[*node as usize] = self.next;
            self.next += 1;
        }
        self.fronts.push(Front {
            nodes,
            own,
            start: self.next as usize - own,
            rest: 0,
            children,
            up: vec![],
            cells: vec![],
            first,
            size: width * height,
        });
        Some(self.fronts.len() - 1)
    }
}

/// Corner `c` lies at the far end along x if `c & 1`, along y if `c >> 1`.
pub fn corners(nx: usize, cell: usize) -> [usize; 4] {
    let first = cell + cell / (nx - 1);
    [first, first + 1, first + nx, first + nx + 1]
}

impl Fronts {
    /// For the nodes of all cells for which `used` holds. `None` if the memory is not enough.
    pub fn new(nodes: [usize; 2], unknowns: usize, used: impl Fn(usize) -> bool) -> Option<Self> {
        let [nx, ny] = nodes;
        let cells = || (0..(nx - 1) * (ny - 1)).filter(|cell| used(*cell));
        let mut of_part = try_vec(false, nx * ny).ok()?;
        for node in cells().flat_map(|cell| corners(nx, cell)) {
            of_part[node] = true;
        }
        let mut cutter = Cutter {
            nodes,
            used: &of_part,
            order: try_vec(NONE, nx * ny).ok()?,
            next: 0,
            fronts: vec![],
        };
        cutter.cut(0..nx, 0..ny);
        let Cutter { order, mut fronts, .. } = cutter;
        let mut front_of = try_vec(0, nx * ny).ok()?;
        let mut rests = 0;
        for (f, front) in fronts.iter_mut().enumerate() {
            front.nodes.iter_mut().for_each(|node| *node = order[*node as usize]);
            front.nodes[front.own..].sort_unstable();
            front_of[front.start..][..front.own].fill(f);
            front.rest = rests;
            rests += unknowns * (front.nodes.len() - front.own);
        }
        let place = |front: &Front, node: u32| {
            let found = front.nodes.binary_search(&node);
            found.expect("a front has all nodes around its rectangle") as u32
        };
        for f in 0..fronts.len() {
            for child in std::mem::take(&mut fronts[f].children) {
                let left = &fronts[child].nodes[fronts[child].own..];
                fronts[child].up = left.iter().map(|node| place(&fronts[f], *node)).collect();
                fronts[f].children.push(child);
            }
        }
        for cell in cells() {
            let corners = corners(nx, cell).map(|node| order[node]);
            let first = corners.into_iter().fold(NONE, u32::min);
            let front = &mut fronts[front_of[first as usize]];
            let at = corners.map(|node| place(front, node));
            front.cells.push((cell as u32, at));
        }

        let share = (nx * ny / SHARE).max(SMALLEST_SHARE);
        let (mut trees, mut top) = (vec![], vec![]);
        let mut open: Vec<usize> = fronts.len().checked_sub(1).into_iter().collect();
        while let Some(f) = open.pop() {
            if fronts[f].size <= share {
                trees.push(fronts[f].first..f + 1);
            } else {
                top.push(f);
                open.extend(&fronts[f].children);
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

    /// `matrix` fills in the matrix of a cell, row by row with the unknowns of a corner side by side, or returns false
    /// to give up. Returns false then, and where the matrix is not positive definite or the memory not enough.
    pub fn factorize(
        &mut self,
        cx: &Context<'_>,
        matrix: &(dyn Fn(usize, &mut [f64]) -> bool + Sync),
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
                        matrix,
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
        matrix: &(dyn Fn(usize, &mut [f64]) -> bool + Sync),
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
        let mut of_cell = [0.0; 144];
        let of_cell = &mut of_cell[..16 * d * d];
        for (cell, at) in &front.cells {
            if !matrix(*cell as usize, of_cell) {
                return false;
            }
            for (row, from) in of_cell.chunks_exact(4 * d).enumerate() {
                let to = &mut a[(d * at[row / d] as usize + row % d) * n..][..n];
                for (at_column, from) in at.iter().zip(from.chunks_exact(d)) {
                    let to = &mut to[d * *at_column as usize..][..d];
                    to.iter_mut().zip(from).for_each(|(to, x)| *to += *x as f32);
                }
            }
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
                row[j] = (row[j] - dot(&row[..j], &other[..j])) * other[j];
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
                x[0] = sum * f32x8::splat(l[j]);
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
