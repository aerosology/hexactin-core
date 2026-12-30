//! Flat parts of the same thickness throughout: rows that follow the outline and all holes, in layers across the
//! thickness. Points where three or five rows meet are few, as each hole needs only some of them.

mod cholesky;
mod field;
mod map;
mod outline;
mod pose;
mod squares;
mod triangles;

use super::mirror;
use super::shapes::{Shapes, across as beside};
use super::{Cells, Numbers, count, spaced, tidy};
use crate::Surface;
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use outline::{Near, Outline};
use pose::Pose;
use squares::Squares;
use std::collections::BTreeMap;
use topo_core::job::{Context, JobError};

type Point = [f64; 2];

/// How far a wall may be from a right angle, as a sine
const SLANT: f64 = 2e-3;
/// Points of the triangles below the cells: more only take time.
const MOST_POINTS: f64 = 1e4;
/// Cells of a layer; the solver could not take more.
const MOST_IN_LAYER: f64 = 1e6;

/// How many of the wanted cells there have to be, as a share
const FEWEST: f64 = 0.9;

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn plus(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

fn times(a: Point, by: f64) -> Point {
    [a[0] * by, a[1] * by]
}

fn less(a: Point, by: f64) -> Point {
    [a[0] / by, a[1] / by]
}

fn along(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn across(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// Of complex numbers
fn product(a: Point, b: Point) -> Point {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn unit(a: Point) -> Point {
    let length = along(a, a).sqrt();
    if length > 0.0 { less(a, length) } else { [1.0, 0.0] }
}

/// The square root with a positive real part, of a complex number of length 1
fn root(a: Point) -> Point {
    let real = (0.5 * (1.0 + a[0]).max(0.0)).sqrt();
    let imaginary = (0.5 * (1.0 - a[0]).max(0.0)).sqrt();
    [real, imaginary.copysign(a[1])]
}

#[derive(Default)]
struct Numbers2(Numbers);

impl Numbers2 {
    fn of(&mut self, [x, y]: Point) -> u32 {
        self.0.of([x, y, 0.0])
    }

    fn points(self) -> Vec<Point> {
        self.0.points.into_iter().map(|[x, y, _]| [x, y]).collect()
    }
}

/// A part of the same outline from one flat face to the other
pub struct Plate {
    /// Across the thickness
    normal: Vec3,
    ends: [f64; 2],
    /// Along the walls, points of the part
    loops: Vec<Vec<u32>>,
    /// Normals of the flat walls, the largest first
    walls: Vec<Vec3>,
}

impl Plate {
    pub fn find(surface: &Surface, shapes: &Shapes) -> Option<Self> {
        let largest = shapes.planes.iter().max_by(|a, b| a.area.total_cmp(&b.area))?;
        let normal = tidy(largest.normal);
        let mut ends = [f64::INFINITY, f64::NEG_INFINITY];
        for p in &surface.points {
            let at = dot(*p, normal);
            ends = [ends[0].min(at), ends[1].max(at)];
        }
        let near = |p: u32, end: f64| (dot(surface.points[p as usize], normal) - end).abs() < 1e-3;
        // Edges around the upper face; one between two of its triangles is met both ways.
        let mut next: BTreeMap<(u32, u32), i32> = BTreeMap::new();
        for t in &surface.triangles {
            let [a, b, c] = t.map(|p| surface.points[p as usize]);
            let doubled = cross(sub(b, a), sub(c, a));
            let up = dot(doubled, normal);
            let lies = |end: f64| t.iter().all(|p| near(*p, end));
            if lies(ends[1]) || lies(ends[0]) {
                if lies(ends[1]) {
                    for i in 0..3 {
                        *next.entry((t[i], t[(i + 1) % 3])).or_default() += 1;
                        *next.entry((t[(i + 1) % 3], t[i])).or_default() -= 1;
                    }
                }
            } else if up.abs() > SLANT * length(doubled) && length(doubled) > 1e-6 {
                return None;
            }
        }
        let mut after: BTreeMap<u32, u32> = BTreeMap::new();
        for ((a, b), _) in next.into_iter().filter(|(_, n)| *n > 0) {
            // Two loops that touch in a point are no plate.
            if after.insert(a, b).is_some() {
                return None;
            }
        }
        let mut loops = vec![];
        while let Some((start, mut p)) = after.pop_first() {
            let mut line = vec![start];
            while p != start {
                line.push(p);
                p = after.remove(&p)?;
            }
            loops.push(line);
        }
        let mut walls: Vec<_> = shapes
            .planes
            .iter()
            .filter(|p| dot(p.normal, normal).abs() < SLANT)
            .collect();
        walls.sort_by(|a, b| b.area.total_cmp(&a.area));
        Some(Self {
            normal,
            ends,
            loops: loops.into_iter().filter(|l| l.len() > 2).collect(),
            walls: walls.into_iter().map(|p| p.normal).collect(),
        })
    }

    /// Two directions along the plate, those with the most mirror planes across them, and where these are.
    fn frame(&self, surface: &Surface, cx: &Context<'_>) -> Result<([Vec3; 2], [Option<f64>; 2]), JobError> {
        const MOST_TRIED: usize = 8;
        let mut tried: Vec<Vec3> = vec![];
        let mut best: Option<([Vec3; 2], [Option<f64>; 2])> = None;
        let any = beside(self.normal);
        let axes = [any, cross(self.normal, any)];
        let others = pose::directions(&self.flat(surface, axes));
        let others = [[1.0, 0.0]].into_iter().chain(others);
        let others = others.map(|[x, y]| add(scale(axes[0], x), scale(axes[1], y)));
        for first in self.walls.iter().copied().chain(others) {
            let first = tidy(super::normalized(sub(
                first,
                scale(self.normal, dot(first, self.normal)),
            )));
            let second = tidy(cross(self.normal, first));
            let is_known = |t: &Vec3| dot(*t, first).abs() > 1.0 - 1e-6 || dot(*t, second).abs() > 1.0 - 1e-6;
            if tried.len() == MOST_TRIED || tried.iter().any(is_known) {
                continue;
            }
            tried.push(first);
            let [a, b, _] = mirror::planes(surface, [first, second, self.normal], cx)?;
            let found = [a, b].map(|plane| plane.map(|p| p.at));
            let count = |mirrors: &[Option<f64>; 2]| mirrors.iter().flatten().count();
            if best.as_ref().is_none_or(|(_, b)| count(b) < count(&found)) {
                best = Some(([first, second], found));
            }
        }
        best.ok_or_else(|| JobError::BadInput("a plate has a direction".into()))
    }

    /// The outline and the holes, with components along two directions
    fn flat(&self, surface: &Surface, axes: [Vec3; 2]) -> Vec<Vec<Point>> {
        let flat = |p: &u32| axes.map(|a| dot(surface.points[*p as usize], a));
        self.loops.iter().map(|l| l.iter().map(flat).collect()).collect()
    }

    /// In `layers` layers, or as many as fit the size. The mesh of a mirrored part is mirrored if possible. None if the
    /// outline is too fine for this size.
    pub fn mesh(
        &self,
        surface: &Surface,
        turn: f64,
        layers: Option<usize>,
        size: f64,
        cx: &Context<'_>,
    ) -> Result<Option<Cells>, JobError> {
        let (axes, mirrors) = self.frame(surface, cx)?;
        let loops = self.flat(surface, axes);
        let pose = Pose::new(&loops);
        let loops = pose.place(&loops);
        let [u, v] = [0, 1].map(|d| scale(axes[pose.from[d]], pose.sign[d]));
        let mirrors = [0, 1].map(|d| mirrors[pose.from[d]].map(|at| at * pose.sign[d] - pose.middle[d]));
        let (normal, ends) = if pose.turned_over {
            (scale(self.normal, -1.0), [-self.ends[1], -self.ends[0]])
        } else {
            (self.normal, self.ends)
        };
        let whole = Outline::new(&loops, turn);
        if whole.area() / (size * size) > MOST_IN_LAYER {
            return bad("the cells are too small for this part");
        }
        let [a, b] = mirrors;
        let mut tries = vec![[a, b], [a, None], [None, b], [None, None]];
        tries.dedup();
        let mut made = None;
        for mirrors in tries {
            made = mirrored(&whole, mirrors, turn, size, cx)?;
            if made.is_some() {
                break;
            }
        }
        let Some(made) = made else { return Ok(None) };
        // An even number, so that a border between cells lies on the plane halfway.
        let layers = layers.unwrap_or_else(|| 2 * count(ends[1] - ends[0], 2.0 * size));
        let n = made.points.len() as u32;
        let mut cells = Cells::default();
        for z in spaced(ends[0], ends[1], layers) {
            let [x0, y0] = pose.middle;
            let at = |[x, y]: &Point| add(add(scale(u, x + x0), scale(v, y + y0)), scale(normal, z));
            cells.points.extend(made.points.iter().map(at));
        }
        for layer in 0..layers as u32 {
            let at = |c: &[u32; 4]| std::array::from_fn(|i| c[i % 4] + n * (layer + (i / 4) as u32));
            cells.cells.extend(made.cells.iter().map(at));
        }
        Ok(Some(cells))
    }
}

/// Meshes one half or quarter and adds its images.
fn mirrored(
    whole: &Outline,
    mirrors: [Option<f64>; 2],
    turn: f64,
    size: f64,
    cx: &Context<'_>,
) -> Result<Option<Squares>, JobError> {
    let mut own = whole.clone();
    for (d, at) in mirrors.into_iter().enumerate().filter_map(|(d, at)| Some((d, at?))) {
        let Some(loops) = own.half(d, at) else { return Ok(None) };
        own = Outline::new(&loops, turn);
    }
    let area = own.area();
    // Where many rows would have to squeeze past a hole, larger cells work, each divided into smaller ones afterwards.
    // Now and then only other triangles below the cells work, or a slightly smaller size.
    const TRIES: [(f64, u32, f64); 10] = [
        (1.0, 1, 1.0),
        (0.8, 1, 1.0),
        (1.0, 2, 1.0),
        (1.0, 3, 1.0),
        (0.8, 3, 1.0),
        (1.0, 4, 1.0),
        (1.0, 5, 1.0),
        (0.63, 1, 1.0),
        (1.0, 1, 0.9),
        (1.0, 1, 0.8),
    ];
    for (finer, parts, smaller) in TRIES {
        cx.check_cancelled()?;
        let wanted = size * f64::from(parts) * smaller;
        let step = finer * wanted.max((1.15 * area / MOST_POINTS).sqrt());
        let Some(mut made) = squares_of(&own, step, wanted, area) else {
            continue;
        };
        // Rows that spread apart have larger cells than wanted; smaller ones elsewhere make up for it.
        let share = made.cells.len() as f64 * wanted * wanted / area;
        if share < FEWEST
            && let Some(more) = squares_of(&own, step, wanted * share.sqrt(), area)
        {
            made = more;
        }
        if parts > 1 {
            made = divided(&made, parts);
            settle(&mut made, &own, step, 20 * parts as usize);
            if !fills(&made, area) {
                continue;
            }
        }
        for (d, at) in mirrors.into_iter().enumerate().filter_map(|(d, at)| Some((d, at?))) {
            unfold(&mut made, d, at);
        }
        return Ok(Some(made));
    }
    Ok(None)
}

fn squares_of(outline: &Outline, step: f64, size: f64, area: f64) -> Option<Squares> {
    let rim = outline.divided(step);
    let reach = field::reach(size).max(2.5 * step);
    let near = Near::new(&rim, reach);
    let mesh = triangles::triangles(&rim, &near, step)?;
    let loops: Vec<_> = rim.loops().collect();
    let field = field::directions(&mesh, &near, &loops, &rim.is_corner, size);
    let map = map::lay_out(&mesh, &field, size)?;
    let mut made = squares::squares(&mesh, &map)?;
    settle(&mut made, outline, step, 20);
    fills(&made, area).then_some(made)
}

/// Each cell in `parts` by `parts` ones
fn divided(made: &Squares, parts: u32) -> Squares {
    let mut numbers = Numbers2::default();
    let mut cells = vec![];
    for cell in &made.cells {
        let [a, b, c, d] = cell.map(|p| made.points[p as usize]);
        let at = |i: u32, j: u32| {
            let [x, y] = [i, j].map(|k| f64::from(k) / f64::from(parts));
            let [low, high] = [(a, b), (d, c)].map(|(from, to)| plus(from, times(minus(to, from), x)));
            plus(low, times(minus(high, low), y))
        };
        for j in 0..parts {
            for i in 0..parts {
                cells.push([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(|[i, j]| numbers.of(at(i, j))));
            }
        }
    }
    Squares {
        points: numbers.points(),
        cells,
    }
}

/// The edges of the cells that only one has
fn rim_of(made: &Squares) -> Option<Vec<[u32; 2]>> {
    let mut edges: BTreeMap<[u32; 2], i32> = BTreeMap::new();
    for cell in &made.cells {
        for i in 0..4 {
            let (a, b) = (cell[i], cell[(i + 1) % 4]);
            // Two cells pass their edge in opposite ways.
            let way = if a < b { 1 } else { 4 };
            *edges.entry([a.min(b), a.max(b)]).or_default() += way;
        }
    }
    let is_fine = edges.values().all(|n| [1, 4, 5].contains(n));
    is_fine.then(|| edges.into_iter().filter(|(_, n)| *n != 5).map(|(e, _)| e).collect())
}

/// Puts the points at the rim on the outline, and evens out the others if that makes the worst cell better.
fn settle(made: &mut Squares, outline: &Outline, step: f64, rounds: usize) {
    let Some(rim) = rim_of(made) else { return };
    let near = Near::new(outline, step);
    let mut held = vec![false; made.points.len()];
    for p in rim.into_flattened() {
        if !std::mem::replace(&mut held[p as usize], true)
            && let Some(place) = near.nearest(made.points[p as usize], step)
        {
            made.points[p as usize] = place.at;
        }
    }
    let edges = super::unique_edges(made.cells.iter().flat_map(|c| (0..4).map(|i| [c[i], c[(i + 1) % 4]])));
    let mut even: Vec<Vec3> = made.points.iter().map(|[x, y]| [*x, *y, 0.0]).collect();
    super::even_out(
        &mut even,
        &edges,
        rounds,
        |from, to| sub(to, from),
        |i, by| if held[i] { [0.0; 3] } else { by },
    );
    let even: Vec<Point> = even.into_iter().map(|[x, y, _]| [x, y]).collect();
    if worst(&even, &made.cells) > worst(&made.points, &made.cells) {
        made.points = even;
    }
}

/// The sine of the worst corner, below 0 if it is turned inside out
fn worst(points: &[Point], cells: &[[u32; 4]]) -> f64 {
    let corner = |c: &[u32; 4], i: usize| {
        let [a, b, d] = [0, 1, 3].map(|k| points[c[(i + k) % 4] as usize]);
        across(unit(minus(b, a)), unit(minus(d, a)))
    };
    let all = cells.iter().flat_map(|c| (0..4).map(move |i| corner(c, i)));
    all.fold(1.0, f64::min)
}

/// Whether the cells cover the region once: neighbors share whole edges, none is turned over, and the areas agree.
fn fills(made: &Squares, area: f64) -> bool {
    let of = |c: &[u32; 4]| {
        let [a, b, c, d] = c.map(|p| made.points[p as usize]);
        0.5 * across(minus(c, a), minus(d, b))
    };
    let own: f64 = made.cells.iter().map(of).sum();
    rim_of(made).is_some()
        && worst(&made.points, &made.cells) > super::WORST
        && (own / area - 1.0).abs() < super::VOLUME
}

/// Adds the image of the cells beyond the line where component `d` is `at`.
fn unfold(made: &mut Squares, d: usize, at: f64) {
    let mut image = vec![];
    for p in 0..made.points.len() {
        let mut there = made.points[p];
        if (there[d] - at).abs() < Numbers::NEAR {
            made.points[p][d] = at;
            image.push(p as u32);
        } else {
            there[d] = 2.0 * at - there[d];
            image.push(made.points.len() as u32);
            made.points.push(there);
        }
    }
    let beyond = |c: &[u32; 4]| [3, 2, 1, 0].map(|i| image[c[i] as usize]);
    let images: Vec<_> = made.cells.iter().map(beyond).collect();
    made.cells.extend(images);
}
