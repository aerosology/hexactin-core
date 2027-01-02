//! Curved faces over a layout of quadrilaterals: one bicubic Bézier patch each, from a mesh of control points.
//!
//! Where four quadrilaterals meet, neighbors join with the same curvature, as the surface is that of E. Catmull and J. Clark there. At other
//! corners the patches are those of C. Loop and S. Schaefer: Approximating Catmull-Clark subdivision surfaces with bicubic patches, 2008, but
//! with the ends of the edges in one plane. They meet along the same curve there, and nearly without an angle.

use super::quads::Quads;
use super::{across, each, feet, foot, middle, numbered, through, ways};
use crate::place::tree::Tree;
use crate::struts::Triangles;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use topo_core::job::{Context, JobError, try_vec};

/// Rounds after which places farther off than allowed begin to count more, and how much at most
const FREE_ROUNDS: usize = 8;
const MOST_WEIGHT: f64 = 20.0;
/// Price of an uneven mesh of control points against the distance to the surface
const FAIR: f64 = 1.0;
/// Rounds of the fit: each moves the patches to the places that are nearest to them now.
const ROUNDS: usize = 20;
/// After so many rounds each time, what the patches have missed is looked for.
const LOOK: usize = 3;
/// Steps of the solver in each round, and where it stops
const STEPS: usize = 40;
const SOLVED: f64 = 1e-3;
/// Places on a patch along each side that are fitted
const PLACES: usize = 4;

/// Row by row, the second parameter runs fastest.
pub type Poles = [Vec3; 16];

/// Of the corners of a quadrilateral in its patch: along u first
const CORNERS: [[usize; 2]; 4] = [[0, 0], [3, 0], [3, 3], [0, 3]];

/// The pole at a corner, moved one on towards the next or the last corner, or both
fn pole(corner: usize, next: bool, last: bool) -> usize {
    let [u, v] = CORNERS[corner];
    let towards = |other: usize, by: bool, at: usize, d: usize| match (by, CORNERS[other][d]) {
        (true, to) if to > at => 1,
        (true, to) if to < at => -1,
        _ => 0i32,
    };
    let step = |at: usize, d: usize| {
        at as i32 + towards((corner + 1) % 4, next, at, d) + towards((corner + 3) % 4, last, at, d)
    };
    (4 * step(u, 0) + step(v, 1)) as usize
}

pub fn bernstein(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t]
}

fn slopes(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [
        -3.0 * s * s,
        3.0 * s * (s - 2.0 * t),
        3.0 * t * (2.0 * s - t),
        3.0 * t * t,
    ]
}

fn weighted(poles: &Poles, a: [f64; 4], b: [f64; 4]) -> Vec3 {
    (0..16).fold([0.0; 3], |sum, n| add(sum, scale(poles[n], a[n / 4] * b[n % 4])))
}

pub fn place(poles: &Poles, u: f64, v: f64) -> Vec3 {
    weighted(poles, bernstein(u), bernstein(v))
}

/// Not of length 1
pub fn normal(poles: &Poles, u: f64, v: f64) -> Vec3 {
    cross(
        weighted(poles, slopes(u), bernstein(v)),
        weighted(poles, bernstein(u), slopes(v)),
    )
}

type Row = Vec<(u32, f64)>;

fn of(row: &Row, points: &[Vec3]) -> Vec3 {
    row.iter()
        .fold([0.0; 3], |sum, (p, w)| add(sum, scale(points[*p as usize], *w)))
}

fn joined<'a>(parts: impl Iterator<Item = (&'a Row, f64)>) -> Row {
    let mut all = BTreeMap::<u32, f64>::new();
    for (row, by) in parts {
        row.iter().for_each(|(p, w)| *all.entry(*p).or_default() += w * by);
    }
    all.into_iter().collect()
}

/// How each pole follows from the control points
pub struct Rules {
    quads: Vec<[u32; 4]>,
    /// Inner poles, four for each quadrilateral
    inner: Vec<Row>,
    /// Of each control point
    corners: Vec<Row>,
    /// Beside a corner on an edge, for the edge from the first point to the second
    edges: BTreeMap<(u32, u32), Row>,
    valence: Vec<u32>,
}

impl Rules {
    pub fn new(quads: &[[u32; 4]], points: usize) -> Self {
        let mut valence = vec![0u32; points];
        quads.as_flattened().iter().for_each(|p| valence[*p as usize] += 1);
        let mut inner: Vec<Row> = vec![];
        let mut around = vec![vec![]; points];
        let mut beside = BTreeMap::<(u32, u32), Vec<usize>>::new();
        for q in quads {
            for k in 0..4 {
                let n = f64::from(valence[q[k] as usize]);
                let weights = [(0, n), (1, 2.0), (2, 1.0), (3, 2.0)];
                let at = inner.len();
                inner.push(weights.map(|(d, w)| (q[(k + d) % 4], w / (n + 5.0))).to_vec());
                around[q[k] as usize].push(at);
                for d in [1, 3] {
                    beside.entry((q[k], q[(k + d) % 4])).or_default().push(at);
                }
            }
        }
        let mean = |all: &Vec<usize>| joined(all.iter().map(|n| (&inner[*n], 1.0 / all.len() as f64)));
        Self {
            quads: quads.to_vec(),
            corners: around.iter().map(mean).collect(),
            edges: beside.iter().map(|(edge, both)| (*edge, mean(both))).collect(),
            inner,
            valence,
        }
    }

    /// The row of each of the 16 poles of a patch
    fn rows(&self, q: usize) -> [&Row; 16] {
        let quad = self.quads[q];
        let mut all = [&self.inner[4 * q]; 16];
        for k in 0..4 {
            let [p, next, last] = [0, 1, 3].map(|d| quad[(k + d) % 4]);
            all[pole(k, false, false)] = &self.corners[p as usize];
            all[pole(k, true, false)] = &self.edges[&(p, next)];
            all[pole(k, false, true)] = &self.edges[&(p, last)];
            all[pole(k, true, true)] = &self.inner[4 * q + k];
        }
        all
    }

    pub fn patches(&self, points: &[Vec3]) -> Vec<Poles> {
        let corners: Vec<Vec3> = self.corners.iter().map(|row| of(row, points)).collect();
        let mut edges: BTreeMap<(u32, u32), Vec3> = self.edges.iter().map(|(e, row)| (*e, of(row, points))).collect();
        let mut normals = vec![[0.0; 3]; points.len()];
        for q in &self.quads {
            for k in 0..4 {
                let [p, next, last] = [0, 1, 3].map(|d| q[(k + d) % 4]);
                let way = |to: u32| sub(edges[&(p, to)], corners[p as usize]);
                normals[p as usize] = add(normals[p as usize], cross(way(next), way(last)));
            }
        }
        for ((p, _), at) in &mut edges {
            let p = *p as usize;
            if self.valence[p] != 4 {
                let normal = scale(normals[p], 1.0 / length(normals[p]).max(f64::MIN_POSITIVE));
                *at = sub(*at, scale(normal, dot(sub(*at, corners[p]), normal)));
            }
        }
        let inner: Vec<Vec3> = self.inner.iter().map(|row| of(row, points)).collect();
        let patch = |(q, quad): (usize, &[u32; 4])| {
            let mut poles = [[0.0; 3]; 16];
            for k in 0..4 {
                let [p, next, last] = [0, 1, 3].map(|d| quad[(k + d) % 4]);
                poles[pole(k, false, false)] = corners[p as usize];
                poles[pole(k, true, false)] = edges[&(p, next)];
                poles[pole(k, false, true)] = edges[&(p, last)];
                poles[pole(k, true, true)] = inner[4 * q + k];
            }
            poles
        };
        self.quads.iter().enumerate().map(patch).collect()
    }
}

/// Rows of numbers that are mostly 0
struct Sparse {
    starts: Vec<u32>,
    entries: Vec<(u32, f64)>,
}

impl Sparse {
    fn new(rows: impl Iterator<Item = Row>) -> Self {
        let (mut starts, mut entries) = (vec![0], vec![]);
        for row in rows {
            entries.extend(row);
            starts.push(entries.len() as u32);
        }
        Self { starts, entries }
    }

    fn row(&self, n: usize) -> &[(u32, f64)] {
        &self.entries[self.starts[n] as usize..self.starts[n + 1] as usize]
    }

    fn rows(&self) -> impl Iterator<Item = &[(u32, f64)]> {
        (0..self.starts.len() - 1).map(|n| self.row(n))
    }

    fn transposed(&self, columns: usize) -> Self {
        let mut turned = vec![vec![]; columns];
        for (n, row) in self.rows().enumerate() {
            row.iter().for_each(|(p, w)| turned[*p as usize].push((n as u32, *w)));
        }
        Self::new(turned.into_iter())
    }

    /// The same with any number of threads, as each row is summed by one
    fn times(&self, x: &[Vec3], cx: &Context<'_>) -> Result<Vec<Vec3>, JobError> {
        each(self.starts.len() - 1, cx, &|n| {
            let add_to = |sum, (p, w): &(u32, f64)| add(sum, scale(x[*p as usize], *w));
            self.row(n).iter().fold([0.0; 3], add_to)
        })
    }
}

/// What the patches follow
pub struct Target<'a> {
    /// The surface that goes on beyond the part
    pub onto: &'a Triangles,
    /// The surface of the result, and how far it may be from the other one
    pub free: &'a Triangles,
    pub reach: f64,
    /// Triangles of `onto` inside of the part
    pub inside: &'a [[Vec3; 3]],
    /// How much a place on it counts
    pub weight: &'a (dyn Fn(Vec3) -> f64 + Sync),
    pub deviation: f64,
}

/// Control points whose patches follow a surface
pub fn fitted(layout: &Quads, rules: &Rules, to: &Target<'_>, cx: &Context<'_>) -> Result<Vec<Vec3>, JobError> {
    let Target {
        onto,
        free,
        inside,
        weight,
        deviation,
        ..
    } = *to;
    let (points, quads) = (&layout.points, &layout.quads);
    let shares = [0, 1, 2, 3].map(|n| bernstein(n as f64 / PLACES as f64));
    let places = Sparse::new((0..quads.len() * PLACES * PLACES).map(|n| {
        let rows = rules.rows(n / (PLACES * PLACES));
        let (a, b) = (shares[n / PLACES % PLACES], shares[n % PLACES]);
        joined(
            (0..16)
                .map(|k| (rows[k], a[k / 4] * b[k % 4]))
                .filter(|(_, w)| *w != 0.0),
        )
    }));
    let mut beside = vec![BTreeMap::<u32, f64>::new(); points.len()];
    for q in quads {
        for k in 0..4 {
            let (p, n) = (q[k], f64::from(rules.valence[q[k] as usize]));
            beside[p as usize].insert(p, -1.0);
            for d in [1, 3] {
                *beside[p as usize].entry(q[(k + d) % 4]).or_default() += 0.5 / n;
            }
        }
    }
    let uneven = Sparse::new(beside.into_iter().map(|row| row.into_iter().collect()));
    let of_place = PLACES * PLACES;
    let sides: Vec<Vec3> = quads.iter().map(|q| across(*q, points)).collect();
    let found = feet(onto, &places.times(points, cx)?, &|n| sides[n / of_place], cx)?;
    let first: Vec<f64> = found.iter().map(|p| weight(*p)).collect();
    let mut weights = first.clone();
    let (to_places, to_uneven) = (places.transposed(points.len()), uneven.transposed(points.len()));
    let apply = |x: &[Vec3], weights: &[f64]| -> Result<Vec<Vec3>, JobError> {
        let mut there = places.times(x, cx)?;
        there.iter_mut().zip(weights).for_each(|(y, w)| *y = scale(*y, *w));
        let mut sum = to_places.times(&there, cx)?;
        let price = to_uneven.times(&uneven.times(x, cx)?, cx)?;
        sum.iter_mut()
            .zip(price)
            .for_each(|(s, p)| *s = add(*s, scale(p, FAIR)));
        Ok(sum)
    };
    let product = |a: &[Vec3], b: &[Vec3]| a.iter().zip(b).map(|(a, b)| dot(*a, *b)).sum::<f64>();
    let mut x = points.clone();
    // Nothing draws the patches to what none of them is near, such as the end of a fin. Each such place draws the nearest one of theirs.
    let mut missed = BTreeSet::new();
    let pulls = |now: &[Vec3], patches: &[Poles], missed: &mut BTreeSet<usize>| -> Result<Vec<(u32, Vec3)>, JobError> {
        if let Some(around) = numbered(patches.iter().flat_map(through).collect(), cx)? {
            let ways = ways(inside, &around, cx)?;
            missed.extend((0..ways.len()).filter(|n| ways[*n].0 > deviation));
        }
        let all: Vec<[Vec3; 3]> = missed.iter().map(|n| inside[*n]).collect();
        let tree = Tree::new(now.len(), &|n| [now[n as usize]; 3], cx)?;
        let nearest = each(all.len(), cx, &|n| {
            let (middle, normal) = middle(all[n]);
            let best = Cell::new((f64::INFINITY, 0));
            tree.nearest(middle, &|k| {
                if dot(sides[k as usize / of_place], normal) < 0.0 {
                    return f64::INFINITY;
                }
                let off = length(sub(now[k as usize], middle));
                if off < best.get().0 {
                    best.set((off, k));
                }
                off
            });
            (best.get(), middle)
        })?;
        let mut farthest = BTreeMap::<u32, (f64, Vec3)>::new();
        for ((off, k), p) in nearest {
            let known = farthest.entry(k).or_insert((0.0, p));
            if off.is_finite() && off > known.0 {
                *known = (off, p);
            }
        }
        Ok(farthest
            .into_iter()
            .filter(|(_, (off, _))| *off > 0.0)
            .map(|(k, (_, p))| (k, p))
            .collect())
    };
    let mut pulled = vec![];
    for round in 0..ROUNDS {
        cx.check_cancelled()?;
        let now = places.times(&x, cx)?;
        let mut feet = feet(onto, &now, &|n| sides[n / of_place], cx)?;
        // The surface itself rather than the one made from it, whose triangles cut off a little of every strut once more
        feet = each(now.len(), cx, &|n| {
            let exact = (first[n] == 1.0).then(|| foot(free, now[n], sides[n / of_place]));
            let near = exact.flatten().filter(|p| length(sub(*p, feet[n])) < to.reach);
            near.unwrap_or(feet[n])
        })?;
        if round >= LOOK && round % LOOK == 0 {
            pulled = pulls(&now, &rules.patches(&x), &mut missed)?;
        }
        for (k, p) in &pulled {
            feet[*k as usize] = *p;
        }
        if round >= FREE_ROUNDS {
            for (n, to) in weights.iter_mut().enumerate() {
                let off = length(sub(now[n], feet[n])) / deviation;
                *to = (*to * (off * off).max(0.8)).clamp(first[n], first[n] * MOST_WEIGHT);
            }
        }
        let mut diagonal = try_vec(0.0, points.len())?;
        for (row, w) in places.rows().zip(&weights) {
            row.iter().for_each(|(p, a)| diagonal[*p as usize] += w * a * a);
        }
        for row in uneven.rows() {
            row.iter().for_each(|(p, a)| diagonal[*p as usize] += FAIR * a * a);
        }
        feet.iter_mut().zip(&weights).for_each(|(y, w)| *y = scale(*y, *w));
        let right = to_places.times(&feet, cx)?;
        // Conjugate gradients
        let mut left: Vec<Vec3> = right
            .iter()
            .zip(apply(&x, &weights)?)
            .map(|(b, a)| sub(*b, a))
            .collect();
        let eased =
            |left: &[Vec3]| -> Vec<Vec3> { left.iter().zip(&diagonal).map(|(r, d)| scale(*r, 1.0 / d)).collect() };
        let mut way = eased(&left);
        let mut size = product(&left, &way);
        let enough = SOLVED * SOLVED * size;
        for _ in 0..STEPS {
            if size <= enough || size == 0.0 {
                break;
            }
            let moved = apply(&way, &weights)?;
            let far = size / product(&way, &moved);
            for p in 0..x.len() {
                x[p] = add(x[p], scale(way[p], far));
                left[p] = sub(left[p], scale(moved[p], far));
            }
            let next = eased(&left);
            let after = product(&left, &next);
            for (w, n) in way.iter_mut().zip(&next) {
                *w = add(*n, scale(*w, after / size));
            }
            size = after;
        }
    }
    Ok(x)
}
