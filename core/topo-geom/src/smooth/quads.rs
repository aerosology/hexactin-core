//! A layout of quadrilaterals over a closed surface, all about as large and as square as it allows.
//!
//! A field of crosses and one of grid points on the surface come from neighbors that agree step by step, first on coarse levels, after W. Jakob,
//! M. Tarini, D. Panozzo, O. Sorkine-Hornung: Instant field-aligned meshes, 2015. What is different is how quadrilaterals come from them: the
//! points that belong to one grid point are a region of the surface, and where three regions meet is a triangle. So the layout is always closed
//! and goes around the same holes as the surface. Pairs of triangles become quadrilaterals, and each face is cut into four at its middle.

use super::{across, feet};
use crate::Surface;
use crate::struts::Triangles;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::collections::{BTreeMap, BTreeSet};
use topo_core::job::{Context, JobError, try_collect, try_vec};

/// Rounds on each level of the fields
const ROUNDS: usize = 6;
/// Rounds that move the corners amid their neighbors
const EVEN: usize = 20;
/// Of the area of a grid cell: a smaller region joins one beside it.
const SMALL: f64 = 0.15;
/// The cosine of an angle of a quadrilateral may have at most this size, or two triangles stay apart.
const SLANTED: f64 = 0.75;
/// More faces than this around a corner make a bump.
const MOST_AROUND: usize = 8;

/// All corners counterclockwise as seen from outside
pub struct Quads {
    pub points: Vec<Vec3>,
    pub quads: Vec<[u32; 4]>,
}

/// Points with their neighbors
struct Level {
    points: Vec<Vec3>,
    normals: Vec<Vec3>,
    areas: Vec<f64>,
    /// Those of point `p` are `around[starts[p]..starts[p + 1]]`, with their weight.
    starts: Vec<u32>,
    around: Vec<(u32, f64)>,
    /// The point of the next level that stands for each
    up: Vec<u32>,
}

fn unit(a: Vec3) -> Vec3 {
    scale(a, 1.0 / length(a).max(f64::MIN_POSITIVE))
}

/// Without its share along the normal
fn flat(a: Vec3, normal: Vec3) -> Vec3 {
    sub(a, scale(normal, dot(a, normal)))
}

/// Where the neighbors of each point start, and these with their weight
type Neighbors = (Vec<u32>, Vec<(u32, f64)>);

/// Neighbors with their weight from pairs, in the order of their numbers
fn neighbors(count: usize, mut pairs: Vec<(u32, u32, f64)>) -> Result<Neighbors, JobError> {
    pairs.sort_unstable_by_key(|(a, b, _)| (*a, *b));
    let mut starts = try_vec(0u32, count + 1)?;
    let mut around: Vec<(u32, f64)> = vec![];
    let mut last = None;
    for (a, b, weight) in pairs {
        if last == Some((a, b)) {
            if let Some(known) = around.last_mut() {
                known.1 += weight;
            }
        } else {
            around.push((b, weight));
            starts[a as usize + 1] += 1;
            last = Some((a, b));
        }
    }
    for p in 0..count {
        starts[p + 1] += starts[p];
    }
    Ok((starts, around))
}

impl Level {
    fn finest(surface: &Surface) -> Result<Self, JobError> {
        let count = surface.points.len();
        let mut normals = try_vec([0.0; 3], count)?;
        let mut areas = try_vec(0.0, count)?;
        let mut pairs = vec![];
        for t in &surface.triangles {
            let [a, b, c] = t.map(|p| surface.points[p as usize]);
            let across = cross(sub(b, a), sub(c, a));
            for (k, p) in t.iter().enumerate() {
                normals[*p as usize] = add(normals[*p as usize], across);
                areas[*p as usize] += length(across) / 6.0;
                // The other way around comes from the triangle beside it.
                pairs.push((*p, t[(k + 1) % 3], 0.5));
                pairs.push((t[(k + 1) % 3], *p, 0.5));
            }
        }
        normals.iter_mut().for_each(|n| *n = unit(*n));
        let (starts, around) = neighbors(count, pairs)?;
        Ok(Self {
            points: surface.points.clone(),
            normals,
            areas,
            starts,
            around,
            up: vec![],
        })
    }

    fn around(&self, p: usize) -> &[(u32, f64)] {
        &self.around[self.starts[p] as usize..self.starts[p + 1] as usize]
    }

    /// Joins pairs of points, first those that are most alike. `None` if hardly any can be.
    fn coarser(&mut self) -> Result<Option<Self>, JobError> {
        let count = self.points.len();
        let mut pairs = vec![];
        for p in 0..count {
            for (q, _) in self.around(p).iter().filter(|(q, _)| *q as usize > p) {
                let (a, b) = (self.areas[p], self.areas[*q as usize]);
                let alike =
                    dot(self.normals[p], self.normals[*q as usize]) * a.min(b) / a.max(b).max(f64::MIN_POSITIVE);
                pairs.push((alike, p as u32, *q));
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let mut up = try_vec(u32::MAX, count)?;
        let (mut points, mut normals, mut areas) = (vec![], vec![], vec![]);
        for (_, p, q) in pairs {
            let (p, q) = (p as usize, q as usize);
            if up[p] == u32::MAX && up[q] == u32::MAX {
                (up[p], up[q]) = (points.len() as u32, points.len() as u32);
                let (a, b) = (self.areas[p], self.areas[q]);
                let share = if a + b > 0.0 { a / (a + b) } else { 0.5 };
                let mix = |x: Vec3, y: Vec3| add(scale(x, share), scale(y, 1.0 - share));
                points.push(mix(self.points[p], self.points[q]));
                let normal = mix(self.normals[p], self.normals[q]);
                normals.push(if length(normal) > 1e-6 {
                    unit(normal)
                } else {
                    self.normals[p]
                });
                areas.push(a + b);
            }
        }
        for p in 0..count {
            if up[p] == u32::MAX {
                up[p] = points.len() as u32;
                points.push(self.points[p]);
                normals.push(self.normals[p]);
                areas.push(self.areas[p]);
            }
        }
        if points.len() * 20 > count * 19 {
            return Ok(None);
        }
        let mut pairs = vec![];
        for p in 0..count {
            for (q, weight) in self.around(p) {
                let (a, b) = (up[p], up[*q as usize]);
                if a != b {
                    pairs.push((a, b, *weight));
                }
            }
        }
        let (starts, around) = neighbors(points.len(), pairs)?;
        self.up = up;
        Ok(Some(Self {
            points,
            normals,
            areas,
            starts,
            around,
            up: vec![],
        }))
    }
}

/// The two directions of two crosses that agree best. The first is one of the cross `a`.
fn agreeing(a: Vec3, na: Vec3, b: Vec3, nb: Vec3) -> (Vec3, Vec3) {
    let (first, second) = ([a, cross(na, a)], [b, cross(nb, b)]);
    let mut best = (-1.0, a, b);
    for one in first {
        for other in second {
            let along = dot(one, other);
            if along.abs() > best.0 {
                best = (along.abs(), one, scale(other, if along < 0.0 { -1.0 } else { 1.0 }));
            }
        }
    }
    (best.1, best.2)
}

/// A grid point on the plane of a point: that of the grid of `size` through `origin` at or before `p`
fn floor(origin: Vec3, along: Vec3, normal: Vec3, p: Vec3, size: f64) -> [f64; 2] {
    let way = sub(p, origin);
    [along, cross(normal, along)].map(|d| (dot(way, d) / size).floor())
}

fn grid_point(origin: Vec3, along: Vec3, normal: Vec3, steps: [f64; 2], size: f64) -> Vec3 {
    let up = scale(cross(normal, along), steps[1] * size);
    add(origin, add(scale(along, steps[0] * size), up))
}

/// Where the planes of two points meet, nearest to both
fn between(a: Vec3, na: Vec3, b: Vec3, nb: Vec3) -> Vec3 {
    let (aa, ab, ba, bb, both) = (dot(na, a), dot(na, b), dot(nb, a), dot(nb, b), dot(na, nb));
    let share = 1.0 / (1.0 - both * both + 1e-4);
    let first = 2.0 * (ab - aa - both * (ba - bb)) * share;
    let second = 2.0 * (ba - bb - both * (ab - aa)) * share;
    let off = add(scale(na, first), scale(nb, second));
    sub(scale(add(a, b), 0.5), scale(off, 0.25))
}

/// A point with its cross and its grid point
#[derive(Clone, Copy)]
struct Site {
    point: Vec3,
    normal: Vec3,
    along: Vec3,
    origin: Vec3,
}

/// The grid points of two sites that are nearest to each other between them, as steps from the origin of each
fn meeting(a: Site, b: Site, size: f64) -> ([f64; 2], [f64; 2]) {
    let middle = between(a.point, a.normal, b.point, b.normal);
    let low = [a, b].map(|s| floor(s.origin, s.along, s.normal, middle, size));
    let mut best = (f64::INFINITY, low[0], low[1]);
    let step = |low: [f64; 2], n: usize| [low[0] + (n & 1) as f64, low[1] + (n >> 1) as f64];
    for i in 0..4 {
        let one = step(low[0], i);
        let at = grid_point(a.origin, a.along, a.normal, one, size);
        for j in 0..4 {
            let other = step(low[1], j);
            let way = sub(at, grid_point(b.origin, b.along, b.normal, other, size));
            if dot(way, way) < best.0 {
                best = (dot(way, way), one, other);
            }
        }
    }
    (best.1, best.2)
}

/// A cross and a grid point for each point of the finest level
fn fields(levels: &[Level], size: f64, cx: &Context<'_>) -> Result<(Vec<Vec3>, Vec<Vec3>), JobError> {
    let mut along: Vec<Vec3> = vec![];
    for (n, level) in levels.iter().enumerate().rev() {
        cx.check_cancelled()?;
        let start = |p: usize| {
            let normal = level.normals[p];
            let from_above = levels.get(n + 1).map(|_| flat(along[level.up[p] as usize], normal));
            if let Some(known) = from_above.filter(|a| length(*a) > 1e-3) {
                return unit(known);
            }
            // The axis that lies best in the plane
            let axis = (1..3).fold(0, |m, d| if normal[d].abs() < normal[m].abs() { d } else { m });
            let mut axes = [0.0; 3];
            axes[axis] = 1.0;
            unit(flat(axes, normal))
        };
        let mut own: Vec<Vec3> = try_collect((0..level.points.len()).map(start))?;
        for _ in 0..ROUNDS {
            for p in 0..own.len() {
                let normal = level.normals[p];
                let (mut sum, mut weight) = (own[p], 0.0);
                for (q, w) in level.around(p) {
                    let (a, b) = agreeing(sum, normal, own[*q as usize], level.normals[*q as usize]);
                    let next = flat(add(scale(a, weight), scale(b, *w)), normal);
                    if length(next) > 1e-9 {
                        sum = unit(next);
                    }
                    weight += w;
                }
                own[p] = sum;
            }
        }
        along = own;
        // The same crosses for the grid points need the ones of each level.
        if n == 0 {
            break;
        }
    }
    // Crosses of the coarse levels for the grid points: those of the finest one, joined.
    let mut crosses = vec![along];
    for n in 1..levels.len() {
        let (below, level) = (&levels[n - 1], &levels[n]);
        let mut own = try_vec([0.0; 3], level.points.len())?;
        for (p, to) in below.up.iter().enumerate() {
            let (to, normal) = (*to as usize, level.normals[*to as usize]);
            let from = crosses[n - 1][p];
            own[to] = if own[to] == [0.0; 3] {
                unit(flat(from, normal))
            } else {
                let (a, b) = agreeing(own[to], normal, from, below.normals[p]);
                unit(flat(add(a, b), normal))
            };
        }
        crosses.push(own);
    }
    let mut origins: Vec<Vec3> = vec![];
    for (n, level) in levels.iter().enumerate().rev() {
        cx.check_cancelled()?;
        let start = |p: usize| match levels.get(n + 1) {
            Some(_) => {
                let known = origins[level.up[p] as usize];
                add(level.points[p], flat(sub(known, level.points[p]), level.normals[p]))
            }
            None => level.points[p],
        };
        let mut own: Vec<Vec3> = try_collect((0..level.points.len()).map(start))?;
        for _ in 0..ROUNDS {
            for p in 0..own.len() {
                let (point, normal) = (level.points[p], level.normals[p]);
                let (mut sum, mut weight) = (own[p], 0.0);
                for (q, w) in level.around(p) {
                    let q = *q as usize;
                    let (a, b) = agreeing(crosses[n][p], normal, crosses[n][q], level.normals[q]);
                    let here = Site {
                        point,
                        normal,
                        along: a,
                        origin: sum,
                    };
                    let there = Site {
                        point: level.points[q],
                        normal: level.normals[q],
                        along: b,
                        origin: own[q],
                    };
                    let (i, j) = meeting(here, there, size);
                    let one = grid_point(sum, a, normal, i, size);
                    let other = grid_point(own[q], b, there.normal, j, size);
                    let mixed = scale(add(scale(one, weight), scale(other, *w)), 1.0 / (weight + w));
                    sum = add(point, flat(sub(mixed, point), normal));
                    weight += w;
                }
                let here = crosses[n][p];
                let way = sub(point, sum);
                let steps = [here, cross(normal, here)].map(|d| (dot(way, d) / size).round());
                own[p] = grid_point(sum, here, normal, steps, size);
            }
        }
        origins = own;
    }
    Ok((crosses.swap_remove(0), origins))
}

fn root(first: &mut [u32], p: u32) -> u32 {
    let mut at = p;
    while first[at as usize] != at {
        first[at as usize] = first[first[at as usize] as usize];
        at = first[at as usize];
    }
    at
}

/// For each point the region it belongs to
fn regions(
    surface: &Surface,
    level: &Level,
    along: &[Vec3],
    origins: &[Vec3],
    size: f64,
) -> Result<Vec<u32>, JobError> {
    let count = level.points.len();
    let mut first: Vec<u32> = try_collect((0..count).map(|p| p as u32))?;
    let site = |p: usize, along: Vec3| Site {
        point: level.points[p],
        normal: level.normals[p],
        along,
        origin: origins[p],
    };
    for p in 0..count {
        for (q, _) in level.around(p).iter().filter(|(q, _)| *q as usize > p) {
            let q = *q as usize;
            let (a, b) = agreeing(along[p], level.normals[p], along[q], level.normals[q]);
            let (i, j) = meeting(site(p, a), site(q, b), size);
            if i == j {
                let (r, s) = (root(&mut first, p as u32), root(&mut first, q as u32));
                first[r.max(s) as usize] = r.min(s);
            }
        }
    }
    // Regions too small, and those with fewer than three around them, join the one they share most with.
    loop {
        let labels: Vec<u32> = try_collect((0..count).map(|p| p as u32))?;
        let labels: Vec<u32> = labels.into_iter().map(|p| root(&mut first, p)).collect();
        let mut area = BTreeMap::<u32, f64>::new();
        let mut shared = BTreeMap::<u32, BTreeMap<u32, f64>>::new();
        let mut meets = BTreeMap::<u32, usize>::new();
        for p in 0..count {
            *area.entry(labels[p]).or_default() += level.areas[p];
            for (q, _) in level.around(p).iter().filter(|(q, _)| labels[*q as usize] != labels[p]) {
                *shared
                    .entry(labels[p])
                    .or_default()
                    .entry(labels[*q as usize])
                    .or_default() += 1.0;
            }
        }
        for t in &surface.triangles {
            let [a, b, c] = t.map(|p| labels[p as usize]);
            if a != b && b != c && c != a {
                [a, b, c].iter().for_each(|r| *meets.entry(*r).or_default() += 1);
            }
        }
        let mut is_done = true;
        let mut changed = BTreeSet::new();
        let mut small: Vec<(f64, u32)> = area.iter().map(|(r, a)| (*a, *r)).collect();
        small.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (own, r) in small {
            let few = meets.get(&r).copied().unwrap_or(0) < 3;
            if !few && own >= SMALL * size * size {
                continue;
            }
            let Some(beside) = shared.get(&r) else { continue };
            let most = beside
                .iter()
                .fold((0.0, r), |m, (s, n)| if *n > m.0 { (*n, *s) } else { m });
            if !changed.contains(&r) && !changed.contains(&most.1) {
                changed.extend([r, most.1]);
                first[r.max(most.1) as usize] = r.min(most.1);
                is_done = false;
            }
        }
        if is_done {
            return Ok(labels);
        }
    }
}

fn key(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Triangles joined to quadrilaterals, the squarest first
fn paired(points: &[Vec3], triangles: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut beside = BTreeMap::<(u32, u32), Vec<usize>>::new();
    let mut valence = vec![0usize; points.len()];
    for (n, t) in triangles.iter().enumerate() {
        for k in 0..3 {
            beside.entry(key(t[k], t[(k + 1) % 3])).or_default().push(n);
            valence[t[k] as usize] += 1;
        }
    }
    let at = |p: u32| points[p as usize];
    let normal = |t: [u32; 3]| unit(cross(sub(at(t[1]), at(t[0])), sub(at(t[2]), at(t[0]))));
    let mut pairs = vec![];
    for (edge, both) in &beside {
        let [one, other] = both[..] else { continue };
        let tip = |t: [u32; 3]| t.into_iter().find(|p| *p != edge.0 && *p != edge.1).unwrap_or(edge.0);
        let t = triangles[one];
        let k = t.iter().position(|p| *p == tip(t)).unwrap_or(0);
        let quad = [t[k], t[(k + 1) % 3], tip(triangles[other]), t[(k + 2) % 3]];
        if quad[0] == quad[2] || dot(normal(t), normal(triangles[other])) < 0.2 {
            continue;
        }
        let slant = (0..4).map(|k| {
            let [a, b, c] = [3, 0, 1].map(|d| at(quad[(k + d) % 4]));
            dot(unit(sub(a, b)), unit(sub(c, b))).abs()
        });
        let (sum, most) = slant.fold((0.0, 0.0f64), |(s, m), x| (s + x * x, m.max(x)));
        if most < SLANTED {
            pairs.push((sum, one, other, quad, *edge));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut is_used = vec![false; triangles.len()];
    let mut faces = vec![];
    for (_, one, other, quad, (a, b)) in pairs {
        if is_used[one] || is_used[other] || valence[a as usize] <= 3 || valence[b as usize] <= 3 {
            continue;
        }
        (is_used[one], is_used[other]) = (true, true);
        valence[a as usize] -= 1;
        valence[b as usize] -= 1;
        faces.push(quad.to_vec());
    }
    let left = triangles.iter().zip(&is_used).filter(|(_, used)| !**used);
    faces.extend(left.map(|(t, _)| t.to_vec()));
    faces
}

/// Each face cut into quadrilaterals at its middle and those of its edges
fn in_four(mut points: Vec<Vec3>, faces: &[Vec<u32>]) -> Quads {
    let mut middles = BTreeMap::<(u32, u32), u32>::new();
    let mut quads = vec![];
    for face in faces {
        let sum = face.iter().fold([0.0; 3], |sum, p| add(sum, points[*p as usize]));
        let center = points.len() as u32;
        points.push(scale(sum, 1.0 / face.len() as f64));
        let middle: Vec<u32> = (0..face.len())
            .map(|k| {
                let (a, b) = (face[k], face[(k + 1) % face.len()]);
                *middles.entry(key(a, b)).or_insert_with(|| {
                    points.push(scale(add(points[a as usize], points[b as usize]), 0.5));
                    points.len() as u32 - 1
                })
            })
            .collect();
        for k in 0..face.len() {
            quads.push([face[k], middle[k], center, middle[(k + face.len() - 1) % face.len()]]);
        }
    }
    Quads { points, quads }
}

/// Slides the corners along the surface until each lies amid its neighbors: uneven quadrilaterals make waves.
fn even(quads: &mut Quads, onto: &Triangles, cx: &Context<'_>) -> Result<(), JobError> {
    for round in 0..=EVEN {
        cx.check_cancelled()?;
        if round > 0 {
            let mut sums = try_vec(([0.0; 3], 0.0), quads.points.len())?;
            for q in &quads.quads {
                for k in 0..4 {
                    let (sum, count) = &mut sums[q[k] as usize];
                    let both = add(
                        quads.points[q[(k + 1) % 4] as usize],
                        quads.points[q[(k + 3) % 4] as usize],
                    );
                    (*sum, *count) = (add(*sum, both), *count + 2.0);
                }
            }
            for (p, (sum, count)) in quads.points.iter_mut().zip(sums) {
                *p = scale(add(*p, scale(sum, 1.0 / count)), 0.5);
            }
        }
        let mut facing = try_vec([0.0; 3], quads.points.len())?;
        for q in &quads.quads {
            let own = across(*q, &quads.points);
            q.iter()
                .for_each(|p| facing[*p as usize] = add(facing[*p as usize], own));
        }
        quads.points = feet(onto, &quads.points, &|p| facing[p], cx)?;
    }
    Ok(())
}

/// Whether the faces go around every edge once in each direction, and as many holes as the surface has
fn is_like(points: usize, triangles: &[[u32; 3]], surface: &Surface) -> bool {
    let ways: BTreeSet<(u32, u32)> = triangles
        .iter()
        .flat_map(|t| [0, 1, 2].map(|k| (t[k], t[(k + 1) % 3])))
        .collect();
    let euler = |points: usize, triangles: usize| points as i64 - triangles as i64 / 2;
    ways.len() == 3 * triangles.len()
        && ways.iter().all(|(a, b)| ways.contains(&(*b, *a)))
        && euler(points, triangles.len()) == euler(surface.points.len(), surface.triangles.len())
}

/// `edge`: about the length of the sides. `None` if no layout of this size follows the surface; another size may.
pub fn layout(surface: &Surface, onto: &Triangles, edge: f64, cx: &Context<'_>) -> Result<Option<Quads>, JobError> {
    let size = 2.0 * edge;
    let mut levels = vec![Level::finest(surface)?];
    while let Some(next) = levels.last_mut().map(Level::coarser).transpose()?.flatten() {
        cx.check_cancelled()?;
        levels.push(next);
    }
    let (along, origins) = fields(&levels, size, cx)?;
    let labels = regions(surface, &levels[0], &along, &origins, size)?;
    let mut numbers = BTreeMap::<u32, (u32, Vec3, f64)>::new();
    for (p, label) in labels.iter().enumerate() {
        let next = numbers.len() as u32;
        let (_, sum, area) = numbers.entry(*label).or_insert((next, [0.0; 3], 0.0));
        let own = levels[0].areas[p];
        (*sum, *area) = (add(*sum, scale(origins[p], own)), *area + own);
    }
    let mut points = try_vec([0.0; 3], numbers.len())?;
    for (n, sum, area) in numbers.values() {
        points[*n as usize] = scale(*sum, 1.0 / area.max(f64::MIN_POSITIVE));
    }
    let of = |p: u32| numbers[&labels[p as usize]].0;
    let meeting = surface.triangles.iter().map(|t| t.map(of));
    let triangles: Vec<[u32; 3]> = meeting.filter(|[a, b, c]| a != b && b != c && c != a).collect();
    if !is_like(points.len(), &triangles, surface) {
        return Ok(None);
    }
    let mut facing = try_vec([0.0; 3], points.len())?;
    for (p, normal) in levels[0].normals.iter().enumerate() {
        let to = &mut facing[of(p as u32) as usize];
        *to = add(*to, scale(*normal, levels[0].areas[p]));
    }
    points = feet(onto, &points, &|p| facing[p], cx)?;
    let faces = paired(&points, &triangles);
    let mut quads = in_four(points, &faces);
    even(&mut quads, onto, cx)?;
    let mut valence = vec![0; quads.points.len()];
    quads
        .quads
        .as_flattened()
        .iter()
        .for_each(|p| valence[*p as usize] += 1);
    Ok(valence.iter().all(|n| (3..=MOST_AROUND).contains(n)).then_some(quads))
}
