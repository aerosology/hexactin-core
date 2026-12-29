//! Bolts: the holes they go through, the rings on which head and nut push, and the band of the wall that keeps them in
//! place.

use super::shape::Shape;
use super::{Body, Spot};
use crate::Surface;
use crate::memory::push;
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use crate::weld::join;
use std::collections::BTreeSet;
use std::f64::consts::PI;
use topo_core::job::{Context, JobError, try_vec};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    /// 0, 1 or 2 for x, y or z.
    pub axis: usize,
    /// Halfway between both ends.
    pub center: [f64; 3],
    pub radius: f64,
    /// Of the stretch that the bolt has, without one of the whole wall.
    pub ends: [f64; 2],
    /// Those of the whole wall, at an end that is `sunk` with its chamfer or countersink.
    pub wall: [f64; 2],
    /// Whether an end lies inside the hole. A head there sits on the bottom of a [`pocket`](Self::pocket).
    pub sunk: [bool; 2],
    /// The radius and the place along the axis where the hole is widest at each end, by a chamfer, a countersink or a
    /// rounded edge. Without one, its own radius and its end.
    pub rims: [[f64; 2]; 2],
    /// Whether a flat face for a head or a nut lies around each rim.
    pub flat: [bool; 2],
    /// Whether the hole widens in a straight line, by a chamfer or a countersink: a head can sit in a cone, but not in
    /// a rounded edge.
    pub cones: [bool; 2],
}

impl Hole {
    pub fn has_seat(&self, end: usize) -> bool {
        self.flat[end] || self.cones[end]
    }

    /// Without a diameter a head is twice as wide as its hole, and wider than a rounded edge; one that is sunk is as
    /// wide as the countersink.
    fn suggested(&self, end: usize) -> f64 {
        let rim = self.rims[end][0];
        let sunk = rim > SUNK * self.radius * (1.0 + ROUNDING) || !self.flat[end];
        if self.cones[end] && sunk {
            rim
        } else {
            (HEAD * self.radius).max(WIDER * rim)
        }
    }

    pub fn head_radius(&self, end: usize, head: Option<f64>) -> f64 {
        head.map_or_else(|| self.suggested(end), |d| 0.5 * d)
    }

    /// The room for a head this wide at an end inside the hole: from there out, as far as the wall goes.
    pub fn pocket(&self, end: usize, radius: f64) -> Body {
        let [from, to] = [self.ends[end], self.wall[end]].map(|x| {
            let mut p = self.center;
            p[self.axis] = x;
            p
        });
        Body::Cylinder { from, to, radius }
    }
}

type Corners = [Vec3; 3];

pub enum Ring {
    /// Pieces of triangles of the shape, each with the number of its triangle.
    OnFaces(Vec<(u32, Corners)>),
    /// Triangles in the plane across the axis, at an end inside the hole.
    Sunk(Vec<Corners>),
}

pub struct Drilled {
    pub hole: Hole,
    wall: Vec<u32>,
    /// Between the wall and the rim at each end, in order.
    widening: [Vec<u32>; 2],
}

/// Width of a suggested head, in hole widths.
const HEAD: f64 = 2.0;
/// A hole that widens beyond so many times its radius has a countersink, one that widens less a chamfer.
const SUNK: f64 = 1.5;
/// Of a head, relative to the rounded edge it covers.
const WIDER: f64 = 1.25;
/// How wide a hole may get at its ends, in its radii: beyond that it is a funnel.
const AROUND: f64 = 4.0;
/// Below this sine of its slope a triangle counts as along or across the axis. A STEP part has facets of 3° on a
/// rounded edge.
const SLIGHT: f64 = 5e-3;
/// How far a chamfer or countersink may bulge, by its length: its own edges may be rounded a little.
const STRAIGHT: f64 = 0.05;
/// The part of the depth, around its middle, where the wall is held across the axis. Held over its whole depth it could
/// not tilt, and head and nut would have nothing to do.
const BAND: f64 = 0.2;
/// Twice the area of flat face around an end that a head needs, by the radius of the hole squared: less is only
/// rounding.
const LEAST_RING: f64 = 0.01;
/// The share of a circle that an edge around the hole has to enclose at least: eight sides have 90 %.
const WHOLE: f64 = 0.85;
/// In radii of the hole. A file has single precision.
const ROUNDING: f64 = 1e-3;

/// Puts the triangles of walls together into holes, and refuses what is no round hole along x, y or z.
pub fn drilled(
    surface: &Surface,
    shape: &Shape,
    triangles: &[u32],
    stretch: Option<&Spot>,
    cx: &Context<'_>,
) -> Result<Vec<Drilled>, JobError> {
    const NONE: u32 = u32::MAX;
    // Triangles that share a point belong to the same wall.
    let mut at_point = try_vec(NONE, surface.points.len())?;
    let mut groups: Vec<u32> = vec![];
    for (own, t) in (0..).zip(triangles) {
        push(&mut groups, own)?;
        for p in surface.triangles[shape.ids[*t as usize] as usize] {
            let first = &mut at_point[p as usize];
            if *first == NONE {
                *first = own;
            } else {
                join(&mut groups, own, *first);
            }
        }
    }
    drop(at_point);
    let mut holes: Vec<Drilled> = vec![];
    // The smallest number of a group stands for it, so those before are done; from here on they count holes.
    let mut walls: Vec<Vec<u32>> = vec![];
    for own in 0..groups.len() {
        let first = groups[own] as usize;
        groups[own] = if first == own {
            walls.len() as u32
        } else {
            groups[first]
        };
        if first == own {
            push(&mut walls, vec![])?;
        }
        push(&mut walls[groups[own] as usize], triangles[own])?;
    }
    for wall in walls {
        cx.check_cancelled()?;
        let corners = reached(shape, &wall, stretch);
        if corners.is_empty() {
            continue;
        }
        let hole = fit(shape, &wall, &corners, stretch)?;
        let mut drilled = Drilled {
            hole,
            wall,
            widening: [vec![], vec![]],
        };
        let near = |p: &Vec3| drilled.hole.off_axis(*p) <= AROUND * hole.radius;
        let mut around: Vec<(u32, u32)> = vec![];
        for (t, corners) in (0..).zip(&shape.triangles) {
            if corners.iter().any(near) {
                for p in surface.triangles[shape.ids[t as usize] as usize] {
                    push(&mut around, (p, t))?;
                }
            }
        }
        around.sort_unstable();
        let points = Around {
            surface,
            shape,
            triangles: around,
        };
        for end in 0..2 {
            cx.check_cancelled()?;
            if hole.sunk[end] {
                // The pocket has to be open to the outside of a chamfer or countersink.
                let mut whole = Drilled {
                    hole: Hole {
                        ends: hole.wall,
                        rims: hole.wall.map(|at| [hole.radius, at]),
                        ..hole
                    },
                    wall: drilled.wall.clone(),
                    widening: [vec![], vec![]],
                };
                points.widen(&mut whole, end);
                drilled.hole.wall[end] = whole.hole.rims[end][1];
                drilled.hole.flat[end] = !points.is_closed(&whole.hole, end);
            } else {
                points.widen(&mut drilled, end);
            }
        }
        push(&mut holes, drilled)?;
    }
    if holes.is_empty() {
        return bad("its stretch has nothing of the hole");
    }
    Ok(holes)
}

impl Hole {
    fn off_axis(&self, p: Vec3) -> f64 {
        let [u, v] = [(self.axis + 1) % 3, (self.axis + 2) % 3].map(|d| p[d] - self.center[d]);
        (u * u + v * v).sqrt()
    }
}

struct Around<'a> {
    surface: &'a Surface,
    shape: &'a Shape,
    /// By their points: a point of the surface, and a triangle of the shape that has it.
    triangles: Vec<(u32, u32)>,
}

impl Around<'_> {
    fn points(&self, t: u32) -> [u32; 3] {
        self.surface.triangles[self.shape.ids[t as usize] as usize]
    }

    /// All triangles that can be reached from these points over triangles that `belong`.
    fn grow(&self, from: &BTreeSet<u32>, belongs: impl Fn(u32) -> bool) -> BTreeSet<u32> {
        let (mut seen, mut open) = (from.clone(), from.iter().copied().collect::<Vec<_>>());
        let mut found = BTreeSet::new();
        while let Some(point) = open.pop() {
            let first = self.triangles.partition_point(|(p, _)| *p < point);
            for (_, t) in self.triangles[first..].iter().take_while(|(p, _)| *p == point) {
                if !found.contains(t) && belongs(*t) {
                    found.insert(*t);
                    open.extend(self.points(*t).into_iter().filter(|p| seen.insert(*p)));
                }
            }
        }
        found
    }

    /// Finds how wide the hole gets at one end, and whether a flat face lies around it there.
    fn widen(&self, drilled: &mut Drilled, end: usize) {
        let hole = &mut drilled.hole;
        let near = 2.0 * ROUNDING * hole.radius;
        let out = if end == 0 { -1.0 } else { 1.0 };
        let at = |p: u32| self.surface.points[p as usize];
        let on_wall = drilled.wall.iter().flat_map(|t| self.points(*t));
        let mut rim: BTreeSet<u32> = on_wall
            .filter(|p| (at(*p)[hole.axis] - hole.ends[end]).abs() < near)
            .collect();
        let corners = |t: u32| self.shape.triangles[t as usize];
        // What leads outward and faces the axis: neither along it, like the wall, nor across it, like a face around the
        // hole.
        let mut widening = self.grow(&rim, |own| {
            let t = corners(own);
            let middle = scale(add(add(t[0], t[1]), t[2]), 1.0 / 3.0);
            let mut from_axis = sub(middle, hole.center);
            from_axis[hole.axis] = 0.0;
            let normal = normal(t);
            let least = SLIGHT * length(normal);
            // Between uneven points the wall itself may lean a little.
            drilled.wall.binary_search(&own).is_err()
                && out * normal[hole.axis] > least
                && dot(normal, from_axis) < -least * length(from_axis)
        });
        // Without an area a triangle faces nowhere, but it may close the gap between others.
        let reached: BTreeSet<u32> = widening.iter().flat_map(|t| self.points(*t)).collect();
        let sliver = |t: &u32| {
            let [a, b, c] = corners(*t);
            let longest = length(sub(b, a)).max(length(sub(c, b))).max(length(sub(a, c)));
            length(normal([a, b, c])) <= ROUNDING * hole.radius * longest
                && self.points(*t).iter().all(|p| reached.contains(p))
                && drilled.wall.binary_search(t).is_err()
        };
        widening.extend(self.triangles.iter().map(|(_, t)| *t).filter(sliver));
        if widening.is_empty() {
            // In a curved face only a piece of the edge of the hole lies at this height.
            let wall = drilled.wall.iter().copied().collect();
            let edge = self
                .open(&wall)
                .into_iter()
                .filter(|(a, b)| rim.contains(a) && rim.contains(b));
            if self.share(hole, edge, hole.radius) < WHOLE {
                return;
            }
        } else {
            let Some((edge, place)) = self.edge(hole, &widening, &rim) else {
                return;
            };
            let [across, along] = [place[0] - hole.radius, place[1] - hole.ends[end]];
            let size = (across * across + along * along).sqrt();
            let mut points = widening.iter().flat_map(|t| self.points(*t)).map(at);
            hole.cones[end] = points.all(|p| {
                let [r, h] = [hole.off_axis(p) - hole.radius, p[hole.axis] - hole.ends[end]];
                (r * along - h * across).abs() <= STRAIGHT * size * size
            });
            hole.rims[end] = place;
            rim = edge;
            drilled.widening[end] = widening.into_iter().collect();
        }
        let hole = &drilled.hole;
        let radius = (HEAD * hole.radius).max(WIDER * hole.rims[end][0]);
        let flat = self.grow(&rim, |t| across_at(hole, end, radius, corners(t)));
        let own = flat.iter().filter(|t| drilled.widening[end].binary_search(t).is_err());
        let ring = |t: &u32| {
            let ring = under(hole, radius, corners(*t));
            fan(&ring).map(|t| length(normal(t))).sum::<f64>()
        };
        let twice: f64 = own.map(ring).sum();
        drilled.hole.flat[end] = twice > LEAST_RING * hole.radius * hole.radius;
    }

    /// Whether faces that lead inward from the edge of this end close the hole or make it narrower, so that no head gets
    /// in there.
    fn is_closed(&self, hole: &Hole, end: usize) -> bool {
        let [radius, at] = hole.rims[end];
        let near = 10.0 * ROUNDING * hole.radius;
        let points = self.triangles.iter().map(|(p, _)| *p);
        let rim: BTreeSet<u32> = points
            .filter(|p| {
                let p = self.surface.points[*p as usize];
                (p[hole.axis] - at).abs() <= near && hole.off_axis(p) <= radius + near
            })
            .collect();
        let along = |t: u32| normal(self.shape.triangles[t as usize])[hole.axis] * if end == 0 { 1.0 } else { -1.0 };
        let inward = self.grow(&rim, |t| {
            let corners = self.shape.triangles[t as usize];
            // The wall itself may lean a little, but it does not get closer to the axis.
            along(t) > SLIGHT * length(normal(corners))
                && corners.iter().all(|p| hole.off_axis(*p) <= radius + near)
                && corners.iter().any(|p| hole.off_axis(*p) < radius - near)
        });
        inward.into_iter().map(along).sum::<f64>() > LEAST_RING * hole.radius * hole.radius
    }

    /// The sides that no other of these triangles shares, in the direction of their triangle.
    fn open(&self, triangles: &BTreeSet<u32>) -> Vec<(u32, u32)> {
        let sides = |t: &u32| {
            let [a, b, c] = self.points(*t);
            [(a, b), (b, c), (c, a)]
        };
        let all: BTreeSet<(u32, u32)> = triangles.iter().flat_map(sides).collect();
        all.iter().filter(|(a, b)| !all.contains(&(*b, *a))).copied().collect()
    }

    /// How much of the circle with this radius around the axis these sides enclose.
    fn share(&self, hole: &Hole, sides: impl Iterator<Item = (u32, u32)>, radius: f64) -> f64 {
        let from_axis = |p: u32| sub(self.surface.points[p as usize], hole.center);
        let twice: f64 = sides.map(|(a, b)| cross(from_axis(a), from_axis(b))[hole.axis]).sum();
        0.5 * twice.abs() / (PI * radius * radius)
    }

    /// The outer edge of what widens a hole, if it is a circle around the axis: its points, its radius and its place
    /// along the axis.
    fn edge(&self, hole: &Hole, widening: &BTreeSet<u32>, inner: &BTreeSet<u32>) -> Option<(BTreeSet<u32>, [f64; 2])> {
        let mut outer = self.open(widening);
        outer.retain(|(a, b)| !(inner.contains(a) && inner.contains(b)));
        let points: BTreeSet<u32> = outer.iter().map(|(a, _)| *a).collect();
        let place = |p: &u32| {
            let p = self.surface.points[*p as usize];
            [hole.off_axis(p), p[hole.axis]]
        };
        let [radius, along] = points.iter().map(place).max_by(|a, b| a[0].total_cmp(&b[0]))?;
        let near = 2.0 * ROUNDING * radius;
        // A point halfway between two on the circle lies a little inside: with 16 sides 1.9 % of the radius.
        let round = points
            .iter()
            .map(place)
            .all(|[r, h]| (r - radius).abs() < 10.0 * near && (h - along).abs() < near);
        let whole = (WHOLE..1.01).contains(&self.share(hole, outer.into_iter(), radius));
        (round && whole && radius > hole.radius && radius <= AROUND * hole.radius).then_some((points, [radius, along]))
    }
}

impl Hole {
    /// The bottom of the [`pocket`](Self::pocket) for a head this wide.
    fn floor(&self, end: usize, radius: f64) -> Vec<Corners> {
        let [u, v] = [(self.axis + 1) % 3, (self.axis + 2) % 3];
        // As a polygon with the area of the circle
        let place = |[x, y]: [f64; 2], radius: f64| {
            let mut p = self.center;
            p[self.axis] = self.ends[end];
            p[u] += CORNER * radius * x;
            p[v] += CORNER * radius * y;
            p
        };
        let mut side = [1.0, 0.0];
        let mut all = Vec::with_capacity(2 * SIDES);
        for _ in 0..SIDES {
            let next = [
                side[0] * TURN[0] - side[1] * TURN[1],
                side[0] * TURN[1] + side[1] * TURN[0],
            ];
            let [a, b] = [side, next].map(|s| place(s, self.radius));
            let [c, d] = [side, next].map(|s| place(s, radius));
            all.extend([[a, c, d], [a, d, b]]);
            side = next;
        }
        all
    }
}

fn normal([a, b, c]: Corners) -> Vec3 {
    cross(sub(b, a), sub(c, a))
}

/// The triangles that a stretch has something of.
fn reached(shape: &Shape, wall: &[u32], stretch: Option<&Spot>) -> Vec<Corners> {
    let mut all: Vec<Corners> = wall.iter().map(|t| shape.triangles[*t as usize]).collect();
    if let Some(Spot::Stretch { from, to }) = stretch {
        let way = sub(*to, *from);
        let long = length(way);
        let at = |p: &Vec3| dot(sub(*p, *from), way) / long;
        let ends = |t: &Corners| {
            t.iter()
                .map(at)
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], x| [a.min(x), b.max(x)])
        };
        let [low, high] = all
            .iter()
            .map(ends)
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], [c, d]| {
                [a.min(c), b.max(d)]
            });
        // One that only touches it is not part of it.
        let least = ROUNDING * (high - low);
        all.retain(|t| {
            let [low, high] = ends(t);
            high > least && low < long - least
        });
    }
    all
}

/// The hole around a wall, of which only what the stretch has, `reached`, has to be whole and round.
fn fit(shape: &Shape, wall: &[u32], reached: &[Corners], stretch: Option<&Spot>) -> Result<Hole, JobError> {
    let no_hole = || bad("its faces are not the whole wall of a round hole along x, y or z");
    let all = || wall.iter().map(|t| shape.triangles[*t as usize]);
    let twice: f64 = all().map(|t| length(normal(t))).sum();
    let along = [0, 1, 2].map(|d| all().map(|t| normal(t)[d].abs()).sum::<f64>());
    let axis = (0..3).fold(0, |a, d| if along[d] < along[a] { d } else { a });
    // Triangles between points on a cylinder may be tilted a little. Where the points lie is checked exactly below.
    if along[axis] > 0.1 * twice {
        return no_hole();
    }
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    let mut whole_wall = [f64::INFINITY, f64::NEG_INFINITY];
    for p in all().flatten() {
        whole_wall = [whole_wall[0].min(p[axis]), whole_wall[1].max(p[axis])];
    }
    let cut = match stretch {
        Some(Spot::Stretch { from, to }) => {
            let across = [u, v].map(|d| (to[d] - from[d]).abs());
            if across[0].max(across[1]) > SLIGHT * (to[axis] - from[axis]).abs() {
                return bad("its stretch has to lie along the hole");
            }
            [from[axis].min(to[axis]), from[axis].max(to[axis])]
        }
        _ => whole_wall,
    };
    let corners = || reached.iter().copied();
    let points = || corners().flatten();
    let count = 3.0 * reached.len() as f64;
    let mean = scale(points().fold([0.0; 3], add), 1.0 / count);

    // The circle x² + y² = 2ax + 2by + c with the least error, around the mean of the points: there the sums of x and y
    // vanish.
    let mut sums = [0.0; 6];
    for p in points() {
        let (x, y) = (p[u] - mean[u], p[v] - mean[v]);
        let square = x * x + y * y;
        for (sum, x) in sums
            .iter_mut()
            .zip([x * x, x * y, y * y, x * square, y * square, square])
        {
            *sum += x;
        }
    }
    let [xx, xy, yy, xs, ys, square] = sums;
    let determinant = xx * yy - xy * xy;
    if determinant <= 1e-6 * square * square {
        return no_hole();
    }
    let (a, b) = (
        0.5 * (xs * yy - ys * xy) / determinant,
        0.5 * (ys * xx - xs * xy) / determinant,
    );
    let radius = (square / count + a * a + b * b).sqrt();
    let mut center = mean;
    (center[u], center[v]) = (mean[u] + a, mean[v] + b);
    for p in points() {
        let from = [p[u] - center[u], p[v] - center[v]];
        if ((from[0] * from[0] + from[1] * from[1]).sqrt() / radius - 1.0).abs() > 10.0 * ROUNDING {
            return no_hole();
        }
    }
    // An end as good as at that of the hole is there.
    let near = 10.0 * ROUNDING * radius;
    let sunk = [cut[0] > whole_wall[0] + near, cut[1] < whole_wall[1] - near];
    let ends = [0, 1].map(|end| if sunk[end] { cut[end] } else { whole_wall[end] });
    center[axis] = 0.5 * (ends[0] + ends[1]);
    // The wall of a hole faces its axis.
    let faces_axis = |t: Corners| {
        let mut to_axis = sub(center, scale(add(add(t[0], t[1]), t[2]), 1.0 / 3.0));
        to_axis[axis] = 0.0;
        dot(normal(t), to_axis) >= 0.0
    };
    // A polygon with eight sides has 97.4 % of the circle, one with six 95.5 %: that is a hole for a key.
    let whole = 2.0 * PI * radius * (ends[1] - ends[0]);
    let twice = if sunk == [false; 2] {
        twice
    } else {
        let there = |t: Corners| {
            let piece = cut_at(&cut_at(&t, axis, ends[0], 1.0), axis, ends[1], -1.0);
            fan(&piece).map(|t| length(normal(t))).sum::<f64>()
        };
        corners().map(there).sum()
    };
    if !corners().all(faces_axis) || 0.5 * twice < 0.97 * whole {
        return no_hole();
    }
    Ok(Hole {
        axis,
        center,
        radius,
        ends,
        wall: whole_wall,
        sunk,
        rims: ends.map(|end| [radius, end]),
        flat: sunk,
        cones: [false; 2],
    })
}

/// Whether a triangle lies across the axis at a rim of the hole, as far as this radius reaches, and faces outward
/// there. The bottom of a blind hole faces the other way.
fn across_at(hole: &Hole, end: usize, radius: f64, corners: Corners) -> bool {
    let Hole { axis, rims, .. } = *hole;
    let outward = normal(corners)[axis];
    let near = ROUNDING * hole.radius;
    let there = |p: &Vec3| (p[axis] - rims[end][1]).abs() <= near;
    let [below, above] = [-1.0, 1.0].map(|side| corners.iter().all(|p| side * (p[axis] - rims[end][1]) > near));
    // Cutting is slow, and most triangles of a part are elsewhere.
    if outward == 0.0 || (outward > 0.0) != (end == 1) || below || above {
        return false;
    }
    let piece = under(hole, radius, corners);
    !piece.is_empty() && piece.iter().all(there)
}

/// The part of a triangle at most this far from the axis.
fn under(hole: &Hole, radius: f64, corners: Corners) -> Vec<Vec3> {
    let Hole { axis, center, .. } = *hole;
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    let mut piece = corners.to_vec();
    let mut side = [1.0, 0.0];
    for _ in 0..SIDES {
        piece = cut(&piece, |p| {
            APOTHEM * radius - (p[u] - center[u]) * side[0] - (p[v] - center[v]) * side[1]
        });
        side = [
            side[0] * TURN[0] - side[1] * TURN[1],
            side[0] * TURN[1] + side[1] * TURN[0],
        ];
    }
    piece
}

/// A head or a spot is cut out as a polygon with so many sides and the area of the circle.
pub const SIDES: usize = 96;
/// Cosine and sine of the angle between two sides, as numbers because these functions differ between machines.
pub const TURN: [f64; 2] = [0.997_858_923_238_603_5, 0.065_403_129_230_143_07];
pub const APOTHEM: f64 = 0.999_821_484_552_400_6;
/// The distance of a corner of that polygon from its center, by the radius of the circle: `APOTHEM` / cos(π / `SIDES`).
const CORNER: f64 = 1.000_357_088_265_564_4;

/// What is left of a convex polygon where `inside`, which must be linear, is not below 0.
pub fn cut(corners: &[Vec3], inside: impl Fn(Vec3) -> f64) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(corners.len() + 1);
    for (i, p) in corners.iter().enumerate() {
        let q = corners[(i + 1) % corners.len()];
        let (a, b) = (inside(*p), inside(q));
        if a >= 0.0 {
            out.push(*p);
        }
        if a > 0.0 && b < 0.0 || a < 0.0 && b > 0.0 {
            out.push(add(*p, scale(sub(q, *p), a / (a - b))));
        }
    }
    if out.len() < 3 { vec![] } else { out }
}

/// What is left of a convex polygon above (`side` 1) or below (-1) this place along an axis.
fn cut_at(corners: &[Vec3], axis: usize, at: f64, side: f64) -> Vec<Vec3> {
    cut(corners, |p| side * (p[axis] - at))
}

pub fn fan(corners: &[Vec3]) -> impl Iterator<Item = Corners> + '_ {
    (2..corners.len()).map(move |i| [corners[0], corners[i - 1], corners[i]])
}

impl Drilled {
    /// Where a head of this diameter pushes at one end: on what lies flat at the height of the rim, or in the
    /// countersink if it is not wider than that.
    pub fn ring(&self, shape: &Shape, end: usize, head: Option<f64>) -> Result<Ring, JobError> {
        let hole = &self.hole;
        let radius = hole.head_radius(end, head);
        let widens = |to: f64| radius > to * (1.0 + ROUNDING);
        let rim = hole.rims[end][0];
        if !widens(hole.radius) || !hole.cones[end] && !widens(rim) {
            return bad("the head must be wider than the hole, also where its edge is rounded");
        }
        if hole.sunk[end] {
            return Ok(Ring::Sunk(hole.floor(end, radius)));
        }
        let widening = &self.widening[end];
        let mut ring = vec![];
        if hole.cones[end] && (!widens(rim) || !hole.flat[end]) {
            for t in widening {
                for piece in fan(&under(hole, radius, shape.triangles[*t as usize])) {
                    push(&mut ring, (*t, piece))?;
                }
            }
        } else {
            for (t, corners) in (0..).zip(&shape.triangles) {
                if across_at(hole, end, radius, *corners) && widening.binary_search(&t).is_err() {
                    for piece in fan(&under(hole, radius, *corners)) {
                        push(&mut ring, (t, piece))?;
                    }
                }
            }
        }
        Ok(Ring::OnFaces(ring))
    }

    /// The band of the wall that is held across the axis, as pieces like those of a ring.
    pub fn band(&self, shape: &Shape) -> Result<Vec<(u32, Corners)>, JobError> {
        let Hole { axis, center, ends, .. } = self.hole;
        let half = 0.5 * BAND * (ends[1] - ends[0]);
        let mut band = vec![];
        for t in &self.wall {
            let below = cut(&shape.triangles[*t as usize], |p| center[axis] + half - p[axis]);
            for piece in fan(&cut(&below, |p| p[axis] - center[axis] + half)) {
                push(&mut band, (*t, piece))?;
            }
        }
        Ok(band)
    }
}

/// `stretch`: of the holes, where a bolt has only that. Needs a [`Spot::Stretch`].
pub fn holes(
    surface: &Surface,
    triangles: &[u32],
    stretch: Option<&Spot>,
    cx: &Context<'_>,
) -> Result<Vec<Hole>, JobError> {
    let shape = Shape::new(surface, cx)?;
    let mut order = try_vec(0, shape.ids.len())?;
    for (at, id) in (0u32..).zip(&shape.ids) {
        order[*id as usize] = at;
    }
    let mut own = vec![];
    for t in triangles {
        match order.get(*t as usize) {
            Some(at) => push(&mut own, *at)?,
            None => return bad(format!("the part has no triangle {t}")),
        }
    }
    own.sort_unstable();
    own.dedup();
    let found = drilled(surface, &shape, &own, stretch, cx)?;
    if let Some(at) = found.iter().position(|d| !(d.hole.has_seat(0) || d.hole.has_seat(1))) {
        return Err(no_seat(&found[at].hole));
    }
    Ok(found.into_iter().map(|d| d.hole).collect())
}

pub fn no_seat(hole: &Hole) -> JobError {
    JobError::BadInput(format!(
        "around the ends of the hole along {} there is neither a flat face across it nor a countersink with an even edge, on which a head could push",
        ["x", "y", "z"][hole.axis]
    ))
}
