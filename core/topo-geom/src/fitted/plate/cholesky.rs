//! Cholesky's method for a sparse symmetric matrix whose unknowns lie in a plane.

use super::Point;

const NONE: u32 = u32::MAX;
/// A pivot below this share of its diagonal entry belongs to a motion that nothing holds; that unknown becomes 0.
const LOST: f64 = 1e-11;
/// Fewer unknowns are not cut in halves any more.
const LEAF: usize = 12;

pub struct Cholesky {
    /// The unknown that is eliminated at each step
    order: Vec<u32>,
    /// Where each column starts in `below`; its first entry is the diagonal.
    first: Vec<usize>,
    below: Vec<(u32, f64)>,
}

/// Sums up entries at the same place. Rows are sorted by column.
pub fn rows(n: usize, mut entries: Vec<(u32, u32, f64)>) -> Vec<Vec<(u32, f64)>> {
    let mut rows = vec![vec![]; n];
    entries.sort_by_key(|e| (e.0, e.1));
    for group in entries.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        rows[group[0].0 as usize].push((group[0].1, group.iter().map(|e| e.2).sum()));
    }
    rows
}

/// Halves the unknowns again and again; those of one half beside the other come last.
fn cut(
    all: &mut [u32],
    rows: &[Vec<(u32, f64)>],
    at: &[Point],
    side: &mut [u32],
    mark: &mut u32,
    order: &mut Vec<u32>,
) {
    if all.len() <= LEAF {
        order.extend_from_slice(all);
        return;
    }
    let spread = [0, 1].map(|d| {
        let ends = all.iter().map(|i| at[*i as usize][d]);
        let ends = ends.fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], x| [a.min(x), b.max(x)]);
        ends[1] - ends[0]
    });
    let d = usize::from(spread[1] > spread[0]);
    all.sort_by(|i, j| at[*i as usize][d].total_cmp(&at[*j as usize][d]).then(i.cmp(j)));
    let (low, high) = all.split_at_mut(all.len() / 2);
    *mark += 1;
    let beyond = *mark;
    high.iter().for_each(|i| side[*i as usize] = beyond);
    let (mut between, mut rest) = (vec![], vec![]);
    for i in low.iter() {
        let touches = rows[*i as usize].iter().any(|(j, _)| side[*j as usize] == beyond);
        if touches { &mut between } else { &mut rest }.push(*i);
    }
    cut(&mut rest, rows, at, side, mark, order);
    cut(high, rows, at, side, mark, order);
    order.extend(between);
}

impl Cholesky {
    /// `rows` with the entries on both sides of the diagonal; `at` is where the unknowns lie.
    pub fn new(rows: &[Vec<(u32, f64)>], at: &[Point]) -> Self {
        let n = rows.len();
        let mut order = Vec::with_capacity(n);
        let mut all: Vec<u32> = (0..n as u32).collect();
        cut(&mut all, rows, at, &mut vec![0; n], &mut 0, &mut order);
        let mut step = vec![0; n];
        order.iter().enumerate().for_each(|(k, i)| step[*i as usize] = k as u32);

        // The column that each one is first subtracted from
        let (mut parent, mut ancestor) = (vec![NONE; n], vec![NONE; n]);
        for k in 0..n as u32 {
            for (j, _) in &rows[order[k as usize] as usize] {
                let mut i = step[*j as usize];
                while i != NONE && i < k {
                    let next = std::mem::replace(&mut ancestor[i as usize], k);
                    if next == NONE {
                        parent[i as usize] = k;
                    }
                    i = next;
                }
            }
        }
        // The columns that reach row `k`, each before its parent
        let (mut seen, mut call) = (vec![0u32; n], 0);
        let mut reached = |k: usize, all: &mut Vec<u32>| {
            all.clear();
            call += 1;
            for (j, _) in &rows[order[k] as usize] {
                let mut i = step[*j as usize] as usize;
                while i < k && seen[i] != call {
                    seen[i] = call;
                    all.push(i as u32);
                    i = parent[i] as usize;
                }
            }
            all.sort_unstable();
        };
        let mut row = vec![];
        let mut first = vec![0; n + 1];
        for k in 0..n {
            reached(k, &mut row);
            first[k + 1] += 1;
            row.iter().for_each(|i| first[*i as usize + 1] += 1);
        }
        (0..n).for_each(|k| first[k + 1] += first[k]);
        let mut below = vec![(0, 0.0); first[n]];
        let mut end: Vec<usize> = first[..n].to_vec();
        let mut x = vec![0.0; n];
        for k in 0..n {
            reached(k, &mut row);
            for (j, value) in &rows[order[k] as usize] {
                let i = step[*j as usize] as usize;
                if i <= k {
                    x[i] = *value;
                }
            }
            let whole = std::mem::take(&mut x[k]);
            let mut pivot = whole;
            for i in &row {
                let i = *i as usize;
                let by = std::mem::take(&mut x[i]) / below[first[i]].1;
                for (j, value) in &below[first[i] + 1..end[i]] {
                    x[*j as usize] -= value * by;
                }
                pivot -= by * by;
                below[end[i]] = (k as u32, by);
                end[i] += 1;
            }
            let root = if pivot > LOST * whole {
                pivot.sqrt()
            } else {
                f64::INFINITY
            };
            below[first[k]] = (k as u32, root);
            end[k] += 1;
        }
        Self { order, first, below }
    }

    /// `values`: right-hand sides on entry, then the solutions.
    pub fn solve<const N: usize>(&self, values: &mut [[f64; N]]) {
        let mut x: Vec<[f64; N]> = self.order.iter().map(|i| values[*i as usize]).collect();
        let column = |k: usize| &self.below[self.first[k]..self.first[k + 1]];
        for k in 0..x.len() {
            let (own, below) = (column(k)[0].1, &column(k)[1..]);
            let by = x[k].map(|v| v / own);
            x[k] = by;
            for (j, value) in below {
                let to = &mut x[*j as usize];
                (0..N).for_each(|c| to[c] -= value * by[c]);
            }
        }
        for k in (0..x.len()).rev() {
            let (own, below) = (column(k)[0].1, &column(k)[1..]);
            let mut sum = x[k];
            for (j, value) in below {
                let from = x[*j as usize];
                (0..N).for_each(|c| sum[c] -= value * from[c]);
            }
            x[k] = sum.map(|v| v / own);
        }
        self.order.iter().zip(x).for_each(|(i, x)| values[*i as usize] = x);
    }
}
