//! Sparse matrices on the nodes of a free mesh, with products whose result does not depend on the threads.

use crate::job::{JobError, try_vec};
use crate::pool::{Parts, Pool};
use std::ops::{Add, AddAssign, Mul, Range};

/// Rows or cells in one work item of [`Groups`].
const CHUNK: usize = 128;

/// The columns of the entries of each row, ascending.
#[derive(Default)]
pub struct Pattern {
    /// Where each row starts, and at the end their total.
    first: Vec<u32>,
    columns: Vec<u32>,
}

impl Pattern {
    /// `row(i, columns)` adds the columns of row `i`, in any order and also repeatedly.
    pub fn new(pool: &Pool, rows: usize, row: impl Fn(usize, &mut Vec<u32>) + Sync) -> Result<Self, JobError> {
        const ROWS: usize = 1024;
        let mut parts: Vec<(Vec<u32>, Vec<u32>)> = vec![Default::default(); rows.div_ceil(ROWS)];
        let to = Parts::new(&mut parts);
        pool.run(rows.div_ceil(ROWS), 1, &|p| {
            // SAFETY: every item has its own element.
            let (ends, columns) = unsafe { &mut to.part(p, 1)[0] };
            let mut wanted = vec![];
            for i in p * ROWS..((p + 1) * ROWS).min(rows) {
                wanted.clear();
                row(i, &mut wanted);
                wanted.sort_unstable();
                wanted.dedup();
                columns.extend_from_slice(&wanted);
                ends.push(columns.len() as u32);
            }
        });
        let total: usize = parts.iter().map(|(_, columns)| columns.len()).sum();
        if u32::try_from(total).is_err() {
            return Err(JobError::BadInput("the mesh has too many cells".into()));
        }
        let (mut first, mut all) = (try_vec(0, rows + 1)?, try_vec(0, total)?);
        let (mut i, mut at) = (0, 0);
        for (ends, columns) in parts {
            for end in ends {
                i += 1;
                first[i] = (at + end as usize) as u32;
            }
            all[at..at + columns.len()].copy_from_slice(&columns);
            at += columns.len();
        }
        Ok(Self { first, columns: all })
    }

    pub fn rows(&self) -> usize {
        self.first.len() - 1
    }

    pub fn entries(&self) -> usize {
        self.columns.len()
    }

    #[inline(always)]
    pub fn row(&self, i: usize) -> Range<usize> {
        self.first[i] as usize..self.first[i + 1] as usize
    }

    #[inline(always)]
    pub fn columns(&self, i: usize) -> &[u32] {
        &self.columns[self.row(i)]
    }

    #[inline(always)]
    pub fn column(&self, entry: usize) -> usize {
        self.columns[entry] as usize
    }

    /// The entry of a row with this column, which must exist.
    pub fn find(&self, row: usize, column: u32) -> usize {
        let place = self.columns(row).binary_search(&column);
        self.row(row).start + place.expect("the pattern has this entry")
    }

    /// A pattern whose rows are the `columns` of this one, and the number of each entry here.
    pub fn transposed(&self, columns: usize) -> Result<(Self, Vec<u32>), JobError> {
        let mut first = try_vec(0u32, columns + 1)?;
        for &c in &self.columns {
            first[c as usize + 1] += 1;
        }
        for i in 0..columns {
            first[i + 1] += first[i];
        }
        let mut next = first.clone();
        let (mut to, mut entry) = (try_vec(0, self.entries())?, try_vec(0, self.entries())?);
        for row in 0..self.rows() {
            for k in self.row(row) {
                let at = &mut next[self.column(k)];
                to[*at as usize] = row as u32;
                entry[*at as usize] = k as u32;
                *at += 1;
            }
        }
        Ok((Self { first, columns: to }, entry))
    }
}

/// Work items in groups: two items of one group touch no common node, and the groups run one after another. So every
/// node gets its additions in a fixed order.
pub struct Groups {
    chunks: Vec<u32>,
    /// Where each group starts in `chunks`, and at the end their number.
    first: Vec<usize>,
    items: usize,
}

impl Groups {
    /// `touched(i)` are the nodes that item `i` writes to.
    pub fn new<'a>(items: usize, nodes: usize, touched: impl Fn(usize) -> &'a [u32]) -> Result<Self, JobError> {
        let mut groups = Self {
            chunks: vec![],
            first: vec![0],
            items,
        };
        // One bit for each of 64 groups. What finds no place in them waits for the next 64.
        let mut taken = try_vec(0u64, nodes)?;
        let mut waiting: Vec<u32> = (0..items.div_ceil(CHUNK) as u32).collect();
        while !waiting.is_empty() {
            taken.fill(0);
            let mut members = vec![vec![]; 64];
            waiting.retain(|&chunk| {
                let nodes = || groups.range(chunk).flat_map(&touched).map(|n| *n as usize);
                let group = (!nodes().fold(0, |all, n| all | taken[n])).trailing_zeros();
                if group < 64 {
                    nodes().for_each(|n| taken[n] |= 1 << group);
                    members[group as usize].push(chunk);
                }
                group == 64
            });
            for members in members.into_iter().filter(|m| !m.is_empty()) {
                groups.chunks.extend(members);
                groups.first.push(groups.chunks.len());
            }
        }
        Ok(groups)
    }

    fn range(&self, chunk: u32) -> Range<usize> {
        let start = chunk as usize * CHUNK;
        start..(start + CHUNK).min(self.items)
    }

    /// Calls `task` for ranges that together are all items. While it runs, nobody else touches its nodes.
    pub fn run(&self, pool: &Pool, task: &(dyn Fn(Range<usize>) + Sync)) {
        for group in self.first.windows(2) {
            let chunks = &self.chunks[group[0]..group[1]];
            pool.run(chunks.len(), 1, &|i| task(self.range(chunks[i])));
        }
    }
}

/// The entries of a symmetric matrix: two nodes have one when a cell has both. Only those on and above the diagonal are
/// stored.
pub struct Graph {
    /// The first of each row is the one on the diagonal.
    pub half: Pattern,
    pub full: Pattern,
    /// For every entry of `full` the stored one; below the diagonal that of the other side.
    pub stored: Vec<u32>,
    groups: Groups,
}

impl Graph {
    pub fn new(pool: &Pool, full: Pattern) -> Result<Self, JobError> {
        let rows = full.rows();
        let half = Pattern::new(pool, rows, |i, to| {
            to.extend(full.columns(i).iter().filter(|c| **c as usize >= i));
        })?;
        let mut stored = try_vec(0, full.entries())?;
        let to = Parts::new(&mut stored);
        pool.run(rows, 256, &|i| {
            for k in full.row(i) {
                let j = full.column(k);
                // SAFETY: every row has its own entries.
                unsafe { to.part(k, 1)[0] = half.find(i.min(j), i.max(j) as u32) as u32 };
            }
        });
        let groups = Groups::new(rows, rows, |i| half.columns(i))?;
        Ok(Self {
            half,
            full,
            stored,
            groups,
        })
    }

    /// `y` += `factor` A `x` for a matrix of blocks, each stored by columns.
    pub fn add_product<T, const B: usize>(
        &self,
        pool: &Pool,
        factor: T,
        a: &[[[T; B]; B]],
        x: &[[T; B]],
        y: &mut [[T; B]],
    ) where
        T: Copy + Default + Send + Sync + Add<Output = T> + Mul<Output = T> + AddAssign,
    {
        let half = &self.half;
        assert!(a.len() == half.entries() && x.len() == half.rows() && y.len() == half.rows());
        let y = Parts::new(y);
        self.groups.run(pool, &|rows| {
            for i in rows {
                let own = x[i];
                let scaled = own.map(|x| factor * x);
                let mut sum = [T::default(); B];
                let entries = half.row(i);
                for (k, (&j, a)) in half.columns[entries.clone()].iter().zip(&a[entries]).enumerate() {
                    let j = j as usize;
                    // SAFETY: a column of the half is a row of the same matrix, so `j` is below the length of `x` and
                    // `y`, checked above.
                    let other = unsafe { x.get_unchecked(j) };
                    for (a, x) in a.iter().zip(other) {
                        for (sum, a) in sum.iter_mut().zip(a) {
                            *sum += *a * *x;
                        }
                    }
                    if k > 0 {
                        // SAFETY: as above; and no other item of the group touches the node `j`.
                        let y = unsafe { &mut *y.as_ptr().add(j) };
                        for (y, a) in y.iter_mut().zip(a) {
                            let mut sum = T::default();
                            for (a, x) in a.iter().zip(&scaled) {
                                sum += *a * *x;
                            }
                            *y += sum;
                        }
                    }
                }
                // SAFETY: no other item of the group touches the node `i`.
                let y = unsafe { &mut y.part(i, 1)[0] };
                for (y, sum) in y.iter_mut().zip(sum) {
                    *y += factor * sum;
                }
            }
        });
    }
}
