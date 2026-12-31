//! The wall of a round tube with holes across it. It is meshed unrolled, x around the tube at its outer side and y along
//! it, and then rolled up in layers.

use super::mirror;
use super::shapes::{Cylinder, Shapes};
use super::{
    Cells, Numbers, around, between, block_width, border, count, divided, even_out, far, in_cells, ringed, rows,
    unique_edges,
};
use crate::Surface;
use crate::angle::{angle_of, arcsin, cos, sin};
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::f64::consts::PI;
use topo_core::job::Context;

pub struct Tube<'a> {
    axis: Vec3,
    /// A point of the axis
    center: Vec3,
    inner: f64,
    outer: f64,
    bores: Vec<&'a Cylinder>,
}

/// A hole in the wall: its place in the unrolled wall, its radius, and the block of rings around it.
#[derive(Clone, Copy)]
struct Hole {
    x: f64,
    y: f64,
    radius: f64,
    /// Half the width of the block
    wide: f64,
    low: f64,
    high: f64,
}

/// A row line may be this much of a cell away from another one before they count as one.
const CLOSE: f64 = 0.35;

impl<'a> Tube<'a> {
    /// None if the part is no tube with holes across its wall; an error if it is one that cannot be meshed.
    pub fn find(shapes: &'a Shapes) -> Option<Result<Self, String>> {
        let main = shapes
            .cylinders
            .iter()
            .reduce(|a, b| if b.area > a.area { b } else { a })?;
        let (mut radii, mut bores) = (vec![], vec![]);
        for c in &shapes.cylinders {
            let from_axis = length(cross(sub(c.center, main.center), main.axis));
            if dot(c.axis, main.axis).abs() > 0.9999 && from_axis < 0.02 * main.radius {
                radii.push(c.radius);
            } else {
                bores.push(c);
            }
        }
        radii.sort_by(f64::total_cmp);
        radii.dedup_by(|b, a| *b - *a < 0.01 * *a);
        let square = |p: &super::shapes::Plane| dot(p.normal, main.axis).abs() > 1.0 - 1e-3;
        let &[inner, outer] = &radii[..] else { return None };
        // Holes along the tube, as in a flange, make it something else.
        let along = |c: &&Cylinder| dot(c.axis, main.axis).abs() > 0.9999;
        if bores.is_empty() || bores.iter().any(along) || !shapes.planes.iter().all(square) {
            return None;
        }
        for bore in &bores {
            let normal = cross(bore.axis, main.axis);
            if dot(bore.axis, main.axis).abs() > 0.01
                || dot(sub(bore.center, main.center), normal).abs() > 0.02 * bore.radius
            {
                return Some(Err("a hole does not cross the axis of the tube at a right angle".into()));
            }
            if bore.radius > 0.8 * inner {
                return Some(Err("a hole is about as wide as the tube".into()));
            }
        }
        Some(Ok(Self {
            axis: main.axis,
            center: main.center,
            inner,
            outer,
            bores,
        }))
    }

    /// With `mirrored` lines follow the mirror planes of the part.
    pub fn mesh(&self, surface: &Surface, mirrored: bool, size: f64, cx: &Context<'_>) -> Result<Cells, String> {
        let Self {
            axis,
            center,
            inner,
            outer,
            ..
        } = *self;
        let turn = 2.0 * PI * outer;
        // The first hole lies at the angle 0.
        let u = super::normalized(self.towards(self.bores[0])[0]);
        let v = cross(axis, u);
        let mirrors = if mirrored {
            mirror::planes(surface, [u, v, axis], cx).map_err(|e| e.to_string())?
        } else {
            [None; 3]
        };
        let along = surface.points.iter().map(|p| dot(sub(*p, center), axis));
        let [y0, y1] = along.fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], y| [a.min(y), b.max(y)]);
        let holes = self.holes(u, v, [y0, y1], size)?;

        let near = |a: f64, b: f64| in_cells((b - a).abs(), size) <= CLOSE;
        let start = holes[0].x - holes[0].wide;
        let from_start = |x: f64| {
            let x = (x - start).rem_euclid(turn);
            start + if near(x, turn) { 0.0 } else { x }
        };
        // Those at `mirrors` stay where they are.
        let lines = |all: Vec<f64>, mirrors: &[f64]| {
            let mut lines = mirrors.to_vec();
            lines.extend(all.into_iter().filter(|x| !mirrors.iter().any(|m| near(*m, *x))));
            lines.sort_by(f64::total_cmp);
            let is_mirror = |x: f64| mirrors.contains(&x);
            lines.dedup_by(|b, a| near(*a, *b) && !is_mirror(*b));
            lines
        };
        let mirrors_along: Vec<f64> = mirrors[2].iter().map(|m| m.at - dot(center, axis)).collect();
        // The plane across `v` goes through the first hole.
        let quarters = [(1, 0.0), (1, 0.5), (0, 0.25), (0, 0.75)].into_iter();
        let mirrors_around: Vec<f64> = quarters
            .filter(|(m, _)| mirrors[*m].is_some())
            .map(|(_, share)| from_start(share * turn))
            .collect();
        let mut xs = lines(
            holes
                .iter()
                .flat_map(|h| [from_start(h.x - h.wide), from_start(h.x + h.wide)])
                .collect(),
            &mirrors_around,
        );
        let start = xs[0];
        xs.push(start + turn);
        let mut ys = lines(
            [y0].into_iter()
                .chain(holes.iter().flat_map(|h| [h.low, h.high]))
                .collect(),
            &mirrors_along,
        );
        if near(ys[ys.len() - 1], y1) && ys.len() > 1 {
            ys.pop();
        }
        ys.push(y1);
        let nearest = |lines: &[f64], x: f64| {
            (0..lines.len()).fold(0, |m, i| {
                if (lines[i] - x).abs() < (lines[m] - x).abs() {
                    i
                } else {
                    m
                }
            })
        };
        // Numbers of the lines on its four sides, and x turned to where these are
        let blocks: Vec<(Hole, [usize; 4])> = holes
            .iter()
            .map(|h| {
                let left = from_start(h.x - h.wide);
                let x = left + h.wide;
                let sides = [
                    nearest(&xs, left),
                    nearest(&xs, left + 2.0 * h.wide),
                    nearest(&ys, h.low),
                    nearest(&ys, h.high),
                ];
                (Hole { x, ..*h }, sides)
            })
            .collect();
        if blocks.iter().any(|(h, [a, b, c, d])| {
            xs[*a] >= h.x - h.radius || xs[*b] <= h.x + h.radius || ys[*c] >= h.y - h.radius || ys[*d] <= h.y + h.radius
        }) {
            return Err("holes are too close to each other for cells of this size".into());
        }

        // Cells between the lines: first those around the tube, then those along it.
        let columns = xs.len() - 1;
        let stretches = |lines: &[f64]| {
            lines
                .windows(2)
                .map(|l| in_cells(l[1] - l[0], size))
                .collect::<Vec<_>>()
        };
        let (wide, long) = (stretches(&xs), stretches(&ys));
        let mirrored = |l: &[f64], first: usize| -> Vec<[usize; 2]> {
            let last = l.len();
            let same = (0..last / 2).all(|i| (l[i] - l[last - 1 - i]).abs() < 1e-3);
            (0..if same { last / 2 } else { 0 })
                .map(|i| [first + i, first + last - 1 - i])
                .collect()
        };
        // Around the tube the mirror plane goes through the first hole, whose block comes first.
        let first = blocks[0].1[1];
        let mut equal = mirrored(&long, columns);
        equal.extend(mirrored(&wide[..first], 0));
        equal.extend(mirrored(&wide[first..], first));
        let sums: Vec<_> = blocks
            .iter()
            .map(|(_, [a, b, c, d])| [(*a..*b).collect(), (columns + c..columns + d).collect()])
            .collect();
        let lengths = [wide, long].concat();
        let counts = rows::divide(&lengths, &equal, &sums).ok_or("the rows cannot be divided so that they match")?;
        let (gx, gy) = (divided(&xs, &counts[..columns]), divided(&ys, &counts[columns..]));
        // Of line `i` in the divided ones
        let place = |counts: &[usize], i: usize| counts[..i].iter().sum::<usize>();
        let blocks: Vec<(Hole, [usize; 4])> = blocks
            .into_iter()
            .map(|(h, [a, b, c, d])| {
                let (x, y) = counts.split_at(columns);
                (h, [place(x, a), place(x, b), place(y, c), place(y, d)])
            })
            .collect();

        let mut numbers = Numbers::default();
        let mut number = |p: [f64; 2]| {
            let x = if p[0] > start + turn - 0.5 * Numbers::NEAR {
                p[0] - turn
            } else {
                p[0]
            };
            numbers.of([x, p[1], 0.0])
        };
        let mut quads: Vec<[u32; 4]> = vec![];
        let mut on_hole = vec![];
        for i in 0..gx.len() - 1 {
            for j in 0..gy.len() - 1 {
                if !blocks
                    .iter()
                    .any(|(_, [a, b, c, d])| (*a..*b).contains(&i) && (*c..*d).contains(&j))
                {
                    let [p, q, r, s] =
                        [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(|[i, j]| number([gx[i], gy[j]]));
                    quads.push([p, q, r, s]);
                }
            }
        }
        for (h, [a, b, c, d]) in &blocks {
            let edge = border(&gx[*a..=*b], &gy[*c..=*d]);
            let round = |i: usize| {
                let angle = around(i, edge.len() / 4);
                [
                    h.x + outer * arcsin(h.radius * cos(angle) / outer),
                    h.y + h.radius * sin(angle),
                ]
            };
            let ring: Vec<_> = (0..edge.len()).map(round).collect();
            let gap = ring.iter().zip(&edge).map(|(a, b)| far(*a, *b)).sum::<f64>() / edge.len() as f64;
            let count = count(gap, size);
            let rings: Vec<Vec<_>> = (0..=count)
                .map(|k| {
                    ring.iter()
                        .zip(&edge)
                        .map(|(a, b)| between(*a, *b, k as f64 / count as f64))
                        .collect()
                })
                .collect();
            on_hole.extend(ring.iter().map(|p| number(*p)));
            quads.extend(ringed(&rings).map(|quad| quad.map(&mut number)));
        }
        let mut flat = numbers.points;

        let mut held = vec![[false; 2]; flat.len()];
        on_hole.iter().for_each(|n| held[*n as usize] = [true; 2]);
        for (held, p) in held.iter_mut().zip(&flat) {
            let on = |lines: &[f64], x: f64| lines.iter().any(|l| (l - x).abs() < Numbers::NEAR);
            held[0] |= on(&mirrors_around, p[0]);
            held[1] |= on(&[y0, y1], p[1]) || on(&mirrors_along, p[1]);
        }
        // The short way around the tube
        let short = |x: f64| x - turn * (x / turn).round();
        let edges = unique_edges(quads.iter().flat_map(|q| [0, 1, 2, 3].map(|i| [q[i], q[(i + 1) % 4]])));
        even_out(
            &mut flat,
            &edges,
            60,
            |from, to| [short(to[0] - from[0]), to[1] - from[1], 0.0],
            |i, by| {
                [
                    if held[i][0] { 0.0 } else { by[0] },
                    if held[i][1] { 0.0 } else { by[1] },
                    0.0,
                ]
            },
        );

        let layers = count(outer - inner, size);
        let mut made = Cells::default();
        for radius in super::spaced(inner, outer, layers) {
            for p in &flat {
                let mut angle = p[0] / outer;
                for (h, _) in &blocks {
                    angle += h.lean(short(p[0] - h.x) / outer, p[1], radius, outer);
                }
                let out = add(scale(u, cos(angle)), scale(v, sin(angle)));
                made.points
                    .push(add(add(center, scale(axis, p[1])), scale(out, radius)));
            }
        }
        let each = flat.len() as u32;
        for layer in 0..layers as u32 {
            for q in &quads {
                let cell = std::array::from_fn(|i| q[i % 4] + each * (layer + (i / 4) as u32));
                made.cells.push(cell);
            }
        }
        Ok(made)
    }

    /// Directions from the axis to the holes that a bore makes in the wall, two if it goes through both sides at once.
    fn towards(&self, bore: &Cylinder) -> Vec<Vec3> {
        let off = sub(bore.center, self.center);
        let off = sub(off, scale(self.axis, dot(off, self.axis)));
        if length(off) > 0.5 * self.inner {
            vec![off]
        } else {
            vec![bore.axis, scale(bore.axis, -1.0)]
        }
    }

    fn holes(&self, u: Vec3, v: Vec3, [y0, y1]: [f64; 2], size: f64) -> Result<Vec<Hole>, String> {
        let turn = 2.0 * PI * self.outer;
        let short = |x: f64| (x - turn * (x / turn).round()).abs();
        // x, y and radius. A bore through both sides of the tube makes two.
        let mut places: Vec<[f64; 3]> = vec![];
        for bore in &self.bores {
            let y = dot(sub(bore.center, self.center), self.axis);
            for way in self.towards(bore) {
                let x = self.outer * angle_of(dot(way, u), dot(way, v));
                let r = bore.radius;
                // Its wall may consist of several faces.
                if !places
                    .iter()
                    .any(|p| short(p[0] - x) < 0.1 * r && (p[1] - y).abs() < 0.1 * r)
                {
                    places.push([x, y, r]);
                }
            }
        }
        let mut holes = vec![];
        for (i, [x, y, r]) in places.iter().copied().enumerate() {
            // Half the way to the holes beside, below and above, and the way to the ends
            let (mut beside, mut below, mut above) = (f64::INFINITY, y - r - y0, y1 - y - r);
            for (_, [other, at, radius]) in places.iter().enumerate().filter(|(j, _)| *j != i) {
                let (dx, dy) = (short(other - x), at - y);
                if dx < r + radius + size {
                    let room = (dy.abs() - r - radius) / 2.0;
                    if dy > 0.0 {
                        above = above.min(room)
                    } else {
                        below = below.min(room)
                    }
                }
                if dy.abs() < r + radius + size {
                    beside = beside.min((dx - r - radius) / 2.0);
                }
            }
            // Holes on a slant need room in one of both directions only.
            if in_cells(below.min(above).min(beside), size) <= 0.15 {
                return Err("holes are too close to each other or to an end for cells of this size".into());
            }
            holes.push(Hole {
                x,
                y,
                radius: r,
                wide: r + block_width(beside, size),
                low: y - r - block_width(below, size),
                high: y + r + block_width(above, size),
            });
        }
        Ok(holes)
    }
}

impl Hole {
    /// Close to a hole the lines through the wall run along its bore, farther away along the radius of the tube: the
    /// angle by which they lean at `radius`. `angle` is that from the hole at the outer side.
    fn lean(&self, angle: f64, y: f64, radius: f64, outer: f64) -> f64 {
        if angle.abs() >= PI / 2.0 {
            return 0.0;
        }
        let r = self.radius;
        let side = outer * sin(angle);
        let dy = y - self.y;
        let off = ((side * side + dy * dy).sqrt() - r).max(0.0);
        let most = outer * (arcsin(r / radius) - arcsin(r / outer));
        let reach = (0.5 * r).max(1.3 * most);
        let side = side.clamp(-r, r);
        topo_core::math::exp(-(off / reach) * (off / reach)) * (arcsin(side / radius) - arcsin(side / outer))
    }
}
