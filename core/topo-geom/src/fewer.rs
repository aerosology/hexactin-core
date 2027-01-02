//! Fewer triangles for a surface that may move by a given distance at most.
//!
//! One edge after the other shrinks to a point, the one with the least volume between the old triangles and the new point first:
//! P. Lindstrom, G. Turk, Fast and memory efficient polygonal simplification, IEEE Visualization 1998.

use crate::Surface;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use topo_core::job::{Context, JobError};

/// Height over longest side. A triangle narrower than this is made only where one of those before was no better.
const NARROW: f64 = 0.1;
/// The direction of a triangle narrower than this says nothing: that of all around it counts.
const NEEDLE: f64 = 0.05;
/// How much the shape of the triangles counts beside the volume
const SHAPE: f64 = 1e-3;
/// Cosine of the angle that a triangle may turn by in one step
const TURN: f64 = 0.7;
/// So many steps between two looks at whether the job was cancelled
const LOOK: usize = 1024;

type Corners = [Vec3; 3];

/// An edge and the point that it may shrink to
struct Step {
    cost: f64,
    edge: [u32; 2],
    at: Vec3,
    /// Of both ends when this was worked out: it no longer holds after a change there.
    versions: [u32; 2],
}

impl Ord for Step {
    /// The cheapest comes first out of a heap.
    fn cmp(&self, other: &Self) -> Ordering {
        let cost = other.cost.total_cmp(&self.cost);
        cost.then_with(|| other.edge.cmp(&self.edge))
    }
}

impl PartialOrd for Step {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Step {}

struct Work<'a> {
    points: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    /// Triangles at each point; none at a point that is gone
    around: Vec<Vec<u32>>,
    versions: Vec<u32>,
    fixed: &'a [bool],
    old: &'a [Vec3],
    /// Outwards at each of them
    outwards: Vec<Vec3>,
    /// Old points beside each triangle
    beside: Vec<Vec<u32>>,
    deviation: f64,
}

fn normal([a, b, c]: Corners) -> Vec3 {
    cross(sub(b, a), sub(c, a))
}

fn shape(corners: Corners) -> f64 {
    let [a, b, c] = corners;
    let longest = [sub(b, a), sub(c, b), sub(a, c)]
        .iter()
        .fold(f64::MIN_POSITIVE, |most, side| most.max(dot(*side, *side)));
    length(normal(corners)) / longest
}

fn distance(p: Vec3, [a, b, c]: Corners) -> f64 {
    let (ab, ac) = (sub(b, a), sub(c, a));
    let from = |q: Vec3| length(sub(p, q));
    let along = |q: Vec3| (dot(ab, sub(p, q)), dot(ac, sub(p, q)));
    let ((ab_a, ac_a), (ab_b, ac_b), (ab_c, ac_c)) = (along(a), along(b), along(c));
    if ab_a <= 0.0 && ac_a <= 0.0 {
        return from(a);
    }
    if ab_b >= 0.0 && ac_b <= ab_b {
        return from(b);
    }
    if ac_c >= 0.0 && ab_c <= ac_c {
        return from(c);
    }
    if ab_a * ac_b <= ab_b * ac_a && ab_a >= 0.0 && ab_b <= 0.0 {
        return from(add(a, scale(ab, ab_a / (ab_a - ab_b))));
    }
    if ab_c * ac_a <= ab_a * ac_c && ac_a >= 0.0 && ac_c <= 0.0 {
        return from(add(a, scale(ac, ac_a / (ac_a - ac_c))));
    }
    let (to_c, to_b) = (ac_b - ab_b, ab_c - ac_c);
    if ab_b * ac_c <= ab_c * ac_b && to_c >= 0.0 && to_b >= 0.0 {
        return from(add(b, scale(sub(c, b), to_c / (to_c + to_b))));
    }
    let n = cross(ab, ac);
    (dot(n, sub(p, a)) / length(n)).abs()
}

/// Of a symmetric matrix
fn inverse([a, b, c]: [Vec3; 3]) -> Option<[Vec3; 3]> {
    let columns = [cross(b, c), cross(c, a), cross(a, b)];
    let det = dot(a, columns[0]);
    (det > 0.0).then(|| columns.map(|column| scale(column, 1.0 / det)))
}

impl Work<'_> {
    fn corners(&self, t: u32) -> Corners {
        self.triangles[t as usize].map(|p| self.points[p as usize])
    }

    /// The triangles at either end, and whether each has both
    fn star(&self, [a, b]: [u32; 2]) -> Vec<(u32, bool)> {
        let has = |t: u32, p: u32| self.triangles[t as usize].contains(&p);
        let at_a = self.around[a as usize].iter().map(|t| (*t, has(*t, b)));
        let only_b = self.around[b as usize].iter().filter(|t| !has(**t, a));
        at_a.chain(only_b.map(|t| (*t, false))).collect()
    }

    /// The points joined with this one by an edge
    fn beyond(&self, p: u32) -> Vec<u32> {
        let corners = self.around[p as usize].iter().flat_map(|t| self.triangles[*t as usize]);
        let mut all: Vec<u32> = corners.filter(|q| *q != p).collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    fn step(&self, edge: [u32; 2]) -> Option<Step> {
        let ends = edge.map(|p| self.points[p as usize]);
        let middle = scale(add(ends[0], ends[1]), 0.5);
        // The sum of the squared volumes between each old triangle and the new point, as `at m at - 2 right at + ...`
        let (mut m, mut right) = ([[0.0; 3]; 3], [0.0; 3]);
        let mut planes = vec![];
        let star = self.star(edge);
        for (t, _) in &star {
            let corners = self.corners(*t).map(|p| sub(p, middle));
            let n = normal(corners);
            let off = dot(n, corners[0]);
            planes.push((n, off));
            for (row, x) in m.iter_mut().zip(n) {
                *row = add(*row, scale(n, x));
            }
            right = add(right, scale(n, off));
        }
        // A point in the middle of those around gives triangles of a good shape.
        let weight = SHAPE * (m[0][0] + m[1][1] + m[2][2]);
        let mut rim: Vec<u32> = edge
            .iter()
            .flat_map(|p| self.beyond(*p))
            .filter(|p| !edge.contains(p))
            .collect();
        rim.sort_unstable();
        rim.dedup();
        let sum = rim
            .iter()
            .fold([0.0; 3], |sum, p| add(sum, sub(self.points[*p as usize], middle)));
        let center = scale(sum, 1.0 / rim.len() as f64);
        for d in 0..3 {
            m[d][d] += weight;
            right[d] += weight * center[d];
        }
        let at = match edge.map(|p| self.fixed[p as usize]) {
            [true, true] => return None,
            [true, false] => sub(ends[0], middle),
            [false, true] => sub(ends[1], middle),
            [false, false] => inverse(m)?.map(|row| dot(row, right)),
        };
        let between = planes.iter().map(|(n, off)| (dot(*n, at) - off) * (dot(*n, at) - off));
        let from_center = sub(at, center);
        let cost = between.sum::<f64>() + weight * dot(from_center, from_center);
        cost.is_finite().then(|| Step {
            cost,
            edge,
            at: add(at, middle),
            versions: edge.map(|p| self.versions[p as usize]),
        })
    }

    /// The point that is left; none if the surface would fold, leave the old one or no longer be closed where it was.
    fn take(&mut self, step: &Step) -> Option<u32> {
        let [a, b] = step.edge;
        let [a, b] = if self.fixed[b as usize] { [b, a] } else { [a, b] };
        let star = self.star([a, b]);
        let at_b = self.beyond(b);
        let shared = self.beyond(a).iter().filter(|p| at_b.binary_search(p).is_ok()).count();
        if shared != 2 || star.iter().filter(|(_, both)| *both).count() != 2 {
            return None;
        }
        let worst = star
            .iter()
            .fold(NARROW, |worst, (t, _)| worst.min(shape(self.corners(*t))));
        let all = star
            .iter()
            .fold([0.0; 3], |sum, (t, _)| add(sum, normal(self.corners(*t))));
        let mut new: Vec<(u32, Corners)> = vec![];
        for (t, _) in star.iter().filter(|(_, both)| !both) {
            let old = self.corners(*t);
            let ids = self.triangles[*t as usize];
            let corners = [0, 1, 2].map(|i| if ids[i] == a || ids[i] == b { step.at } else { old[i] });
            let (before, turn) = if shape(old) < NEEDLE {
                (all, 0.0)
            } else {
                (normal(old), TURN)
            };
            let now = normal(corners);
            if dot(before, now) <= turn * length(before) * length(now) || shape(corners) < worst {
                return None;
            }
            new.push((*t, corners));
        }
        let old = star
            .iter()
            .flat_map(|(t, _)| &self.beside[*t as usize])
            .map(|p| *p as usize);
        let way = |p: usize| sub(step.at, self.old[p]);
        let nearest = old.min_by(|p, q| dot(way(*p), way(*p)).total_cmp(&dot(way(*q), way(*q))));
        if nearest.is_some_and(|p| dot(self.outwards[p], way(p)).abs() > self.deviation) {
            return None;
        }
        let mut beside: Vec<Vec<u32>> = vec![vec![]; new.len()];
        for p in star.iter().flat_map(|(t, _)| &self.beside[*t as usize]) {
            let offs = new.iter().map(|(_, corners)| distance(self.old[*p as usize], *corners));
            let (nearest, off) = offs.enumerate().min_by(|(_, a), (_, b)| a.total_cmp(b))?;
            if off > self.deviation {
                return None;
            }
            beside[nearest].push(*p);
        }
        for ((t, _), beside) in new.iter().zip(beside) {
            self.beside[*t as usize] = beside;
            for p in self.triangles[*t as usize].iter_mut().filter(|p| **p == b) {
                *p = a;
            }
        }
        for (t, _) in star.iter().filter(|(_, both)| *both) {
            self.beside[*t as usize] = vec![];
            for p in self.triangles[*t as usize] {
                self.around[p as usize].retain(|other| other != t);
            }
        }
        let moved = std::mem::take(&mut self.around[b as usize]);
        self.around[a as usize].extend(moved);
        self.points[a as usize] = step.at;
        for p in [a, b] {
            self.versions[p as usize] += 1;
        }
        Some(a)
    }
}

/// Points that are `fixed` stay; an open border has to be. With the new number of each point, which only those have that are left.
pub fn fewer(
    surface: &Surface,
    fixed: &[bool],
    deviation: f64,
    cx: &Context<'_>,
) -> Result<(Surface, Vec<Option<u32>>), JobError> {
    let count = surface.points.len();
    let mut around = vec![vec![]; count];
    let mut beside = vec![vec![]; surface.triangles.len()];
    let mut outwards = vec![[0.0; 3]; count];
    for (t, corners) in surface.triangles.iter().enumerate() {
        let n = normal(corners.map(|p| surface.points[p as usize]));
        for p in corners {
            outwards[*p as usize] = add(outwards[*p as usize], n);
            if around[*p as usize].is_empty() {
                beside[t].push(*p);
            }
            around[*p as usize].push(t as u32);
        }
    }
    let outwards = outwards
        .iter()
        .map(|n| scale(*n, 1.0 / length(*n).max(f64::MIN_POSITIVE)))
        .collect();
    let mut work = Work {
        points: surface.points.clone(),
        triangles: surface.triangles.clone(),
        around,
        versions: vec![0; count],
        fixed,
        old: &surface.points,
        outwards,
        beside,
        deviation,
    };
    let mut steps = BinaryHeap::new();
    for [a, b, c] in &surface.triangles {
        for [p, q] in [[a, b], [b, c], [c, a]] {
            // The triangle on the other side has it the other way around.
            if p < q {
                steps.extend(work.step([*p, *q]));
            }
        }
    }
    let mut looked = 0;
    while let Some(next) = steps.pop() {
        looked += 1;
        if looked % LOOK == 0 {
            cx.check_cancelled()?;
        }
        if next.edge.map(|p| work.versions[p as usize]) != next.versions {
            continue;
        }
        if let Some(a) = work.take(&next) {
            let beyond = work.beyond(a);
            steps.extend(beyond.iter().filter_map(|p| work.step([a.min(*p), a.max(*p)])));
        }
    }
    let mut numbers = vec![None; count];
    let mut left = Surface::default();
    for (t, corners) in work.triangles.iter().enumerate() {
        if !work.around[corners[0] as usize].contains(&(t as u32)) {
            continue;
        }
        left.triangles.push(corners.map(|p| {
            *numbers[p as usize].get_or_insert_with(|| {
                left.points.push(work.points[p as usize]);
                left.points.len() as u32 - 1
            })
        }));
    }
    Ok((left, numbers))
}
