//! The system check: a small but complete solve on the thread pool.
//!
//! It solves -Δu = 1 on the unit cube, u = 0 on the surface, with the 7-point stencil and conjugate gradients. It uses
//! only operations that IEEE 754 rounds exactly, so [`Outcome::checksum`] is the same on every machine.

use crate::job::{Context, Job, JobError, Status, try_vec};
use crate::pool::Parts;

pub const MIN_CELLS: usize = 4;
pub const MAX_CELLS: usize = 256;

/// FNV-1a over the bits.
pub fn checksum(values: &[f64]) -> u64 {
    let bytes = values.iter().flat_map(|x| x.to_le_bytes());
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Along each edge; even, so that the center of the cube is a grid point.
    pub cells: usize,
    pub tolerance: f64,
    /// Tests only: a work item panics in this iteration.
    pub fault_at: Option<usize>,
}

impl Params {
    pub fn new(cells: usize) -> Self {
        Self {
            cells,
            tolerance: 1e-10,
            fault_at: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub iterations: usize,
    pub residual: f64,
    /// At the center of the cube; the exact solution is 0.0562128…
    pub center: f64,
    pub checksum: u64,
}

pub struct SystemCheck {
    params: Params,
    /// Along each edge, including the surface.
    points: usize,
    u: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    /// One per plane, added up in plane order.
    sums: Vec<f64>,
    rr: f64,
    rr_start: f64,
    beta: f64,
    iterations: usize,
}

const LANES: usize = 8;

fn total(sums: &[f64]) -> f64 {
    sums.iter().sum()
}

fn fold(lanes: [f64; LANES]) -> f64 {
    lanes.iter().sum()
}

impl SystemCheck {
    pub fn new(params: Params) -> Result<Self, JobError> {
        let cells = params.cells;
        if !(MIN_CELLS..=MAX_CELLS).contains(&cells) || !cells.is_multiple_of(2) {
            return Err(JobError::BadInput(format!(
                "the number of cells must be even and between {MIN_CELLS} and {MAX_CELLS}, not {cells}"
            )));
        }
        let points = cells + 1;
        let size = points * points * points;
        let h = 1.0 / cells as f64;
        let (u, p, q) = (try_vec(0.0, size)?, try_vec(0.0, size)?, try_vec(0.0, size)?);
        // The start vector is 0, so the residual is the right-hand side: h² inside and 0 on the surface.
        let mut r = try_vec(0.0, size)?;
        for z in 1..cells {
            for y in 1..cells {
                let row = (z * points + y) * points;
                r[row + 1..row + cells].fill(h * h);
            }
        }
        let inside = (cells - 1) as f64;
        let rr = inside * inside * inside * (h * h) * (h * h);
        let sums = try_vec(0.0, cells - 1)?;
        Ok(Self {
            params,
            points,
            u,
            r,
            p,
            q,
            sums,
            rr,
            rr_start: rr,
            beta: 0.0,
            iterations: 0,
        })
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }

    pub fn residual(&self) -> f64 {
        (self.rr / self.rr_start).sqrt()
    }

    pub fn outcome(&self) -> Outcome {
        let half = self.params.cells / 2;
        Outcome {
            iterations: self.iterations,
            residual: self.residual(),
            center: self.u[(half * self.points + half) * self.points + half],
            checksum: checksum(&self.u),
        }
    }
}

impl Job for SystemCheck {
    fn step(&mut self, cx: &Context<'_>) -> Result<Status, JobError> {
        cx.check_cancelled()?;
        let limit = 20 * self.params.cells;
        if self.iterations >= limit {
            return Err(JobError::NotConverged { iterations: limit });
        }
        let n = self.points;
        let inner = n - 2;
        let plane = n * n;
        let beta = self.beta;
        let fault = self.params.fault_at == Some(self.iterations);

        let r = &self.r;
        let p = Parts::new(&mut self.p);
        cx.pool.run(inner, 1, &|k| {
            assert!(!fault, "fault injected by a test");
            // SAFETY: every item has its own plane.
            let p = unsafe { p.part((k + 1) * plane, plane) };
            for (p, r) in p.iter_mut().zip(&r[(k + 1) * plane..]) {
                *p = r + beta * *p;
            }
        });

        let p = &self.p;
        let q = Parts::new(&mut self.q);
        let sums = Parts::new(&mut self.sums);
        cx.pool.run(inner, 1, &|k| {
            let mut lanes = [0.0; LANES];
            for y in 1..=inner {
                let start = ((k + 1) * n + y) * n + 1;
                let row = |at: usize| &p[at..at + inner];
                let (c, w, e) = (row(start), row(start - 1), row(start + 1));
                let (s, t) = (row(start - n), row(start + n));
                let (d, o) = (row(start - plane), row(start + plane));
                // SAFETY: every item writes only rows of its own plane.
                let q = unsafe { q.part(start, inner) };
                for i in 0..inner {
                    q[i] = 6.0 * c[i] - (w[i] + e[i]) - (s[i] + t[i]) - (d[i] + o[i]);
                }
                for (q, c) in q.chunks(LANES).zip(c.chunks(LANES)) {
                    for ((lane, q), c) in lanes.iter_mut().zip(q).zip(c) {
                        *lane += q * c;
                    }
                }
            }
            // SAFETY: every item has its own sum.
            unsafe { sums.part(k, 1)[0] = fold(lanes) };
        });
        let alpha = self.rr / total(&self.sums);

        let (p, q) = (&self.p, &self.q);
        let u = Parts::new(&mut self.u);
        let r = Parts::new(&mut self.r);
        let sums = Parts::new(&mut self.sums);
        cx.pool.run(inner, 1, &|k| {
            let start = (k + 1) * plane;
            // SAFETY: every item has its own plane.
            let (u, r) = unsafe { (u.part(start, plane), r.part(start, plane)) };
            let (p, q) = (&p[start..start + plane], &q[start..start + plane]);
            for (u, p) in u.iter_mut().zip(p) {
                *u += alpha * p;
            }
            let mut lanes = [0.0; LANES];
            for (r, q) in r.chunks_mut(LANES).zip(q.chunks(LANES)) {
                for ((lane, r), q) in lanes.iter_mut().zip(r).zip(q) {
                    *r -= alpha * q;
                    *lane += *r * *r;
                }
            }
            // SAFETY: every item has its own sum.
            unsafe { sums.part(k, 1)[0] = fold(lanes) };
        });
        let rr = total(&self.sums);
        self.beta = rr / self.rr;
        self.rr = rr;
        self.iterations += 1;
        Ok(if self.residual() <= self.params.tolerance {
            Status::Done
        } else {
            Status::Running
        })
    }
}
