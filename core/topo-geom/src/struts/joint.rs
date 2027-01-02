//! A joint as a few smooth faces that follow the formula of [`Shape`], from the circles in which its struts begin to the borders between them.
//!
//! Everything is a function of the direction, seen from the middle of the joint. For each arm these directions are mapped to a plane in which the
//! arm lies at infinity, so that straight lines there lead from a border to the circle without crossing each other.

use super::borders::{Borders, Even};
use super::flat::{Flat, angle, minus, size, towards, turn, turned};
use super::near::{Near, leaves};
use super::shape::smooth_step;
use super::shares::{across, square_to, unit};
use crate::angle::{cos, sin};
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};

/// How far before its circle a joint begins to become the strut, in diameters of the strut, and the least way there from the borders
const BECOMES: f64 = 0.5;
const LEAST_WAY: f64 = 0.6;
/// Less than this way does where two joints are close to each other, but not less than so much, in radii of the strut: to a circle, and to a section,
/// where nothing has to change on the way.
const LEAST_TO_CIRCLE: f64 = 0.18;
const LEAST_TO_CUT: f64 = 0.05;
/// Cosines of the longest borders, of 100, 50 and 34 degrees: shorter ones for struts at a small angle
const LONGEST: [f64; 3] = [-0.17, 0.64, 0.83];
/// Sine of the angle at which lines may meet a border or a circle
const LEAST_ANGLE: f64 = 0.1;
/// Places along a border to compare lines at
const PLACES: usize = 13;

/// One strut of a joint
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arm {
    pub rod: usize,
    /// 1 if the joint is at its second end
    pub end: usize,
    /// How far from that end the circle is at least, and at most
    pub from: f64,
    pub most: f64,
    /// Of the circle. Without it the faces end in the section `from` the end, as the formula has it: the next joint is too close for a circle.
    pub radius: Option<f64>,
}

/// A joint, or what several joints close to each other share
#[derive(Clone, Debug)]
pub struct Joint {
    pub middle: Vec3,
    pub arms: Vec<Arm>,
    /// Whether it lies in zones that stay solid, or at them
    pub in_zone: bool,
}

/// An edge by its number, and whether it runs the other way around
pub type Side = (usize, bool);

/// A face with its poles, those along the second parameter side by side. Its normal looks outwards.
#[derive(Clone, Debug)]
pub struct Face {
    pub count: [usize; 2],
    pub poles: Vec<Vec3>,
    /// Along the first parameter at the start of the second one, along the second one at the end of the first, and those across from them
    pub sides: [Side; 4],
}

/// Closed except for the circles of its arms
#[derive(Clone, Debug, Default)]
pub struct Faces {
    /// Poles
    pub edges: Vec<Vec<Vec3>>,
    pub faces: Vec<Face>,
    /// For each arm: how far from the end of its strut the circle is, and its edges, counterclockwise as seen from the other end of the strut
    pub circles: Vec<(f64, Vec<Side>)>,
}

/// An arm of a joint with its circle. On the way there the formula becomes exactly the strut.
pub struct Reach<'a> {
    near: &'a Near<'a>,
    /// On the axis, and the way out
    start: Vec3,
    pub way: Vec3,
    /// Beside it, right-handed with it
    axes: [Vec3; 2],
    /// Of the strut
    radius: f64,
    /// Of the circle, from the start
    pub circle: f64,
    over: f64,
    /// Ends in a section instead of a circle
    is_cut: bool,
}

impl Reach<'_> {
    fn share(&self, p: Vec3) -> (f64, f64, Vec3) {
        let off = sub(p, self.start);
        let along = dot(off, self.way);
        let beside = sub(off, scale(self.way, along));
        if self.is_cut {
            return (0.0, length(beside), beside);
        }
        let share = smooth_step((along - self.circle + self.over) / self.over);
        (share, length(beside), beside)
    }

    pub fn outside(&self, p: Vec3) -> f64 {
        let (share, far, _) = self.share(p);
        if share >= 1.0 {
            return far - self.radius;
        }
        let own = self.near.outside(p);
        if share > 0.0 {
            own + share * (far - self.radius - own)
        } else {
            own
        }
    }

    pub fn normal(&self, p: Vec3) -> Vec3 {
        let (share, far, beside) = self.share(p);
        let out = scale(beside, 1.0 / far.max(f64::MIN_POSITIVE));
        if share >= 1.0 {
            return out;
        }
        if share <= 0.0 {
            return self.near.normal(p);
        }
        // How the share grows counts as well, for as much as both differ: with differences, as it is rare.
        let step = 1e-5 * self.radius;
        unit([0, 1, 2].map(|d| {
            let [before, after] = [-step, step].map(|by| {
                let mut at = p;
                at[d] += by;
                self.outside(at)
            });
            after - before
        }))
    }
}

/// The plane of an arm
pub struct Plane {
    pole: Vec3,
    axes: [Vec3; 2],
}

impl Plane {
    pub fn of(&self, way: Vec3) -> Flat {
        let far = 1.0 - dot(way, self.pole);
        self.axes.map(|axis| dot(way, axis) / far)
    }

    pub fn back(&self, [x, y]: Flat) -> Vec3 {
        let square = x * x + y * y;
        let beside = add(scale(self.axes[0], 2.0 * x), scale(self.axes[1], 2.0 * y));
        scale(add(beside, scale(self.pole, square - 1.0)), 1.0 / (1.0 + square))
    }
}

/// How well lines from a border to a part of a circle meet both, as the sine of the angles. Counterclockwise around the arm it is positive.
fn straightness(border: &[Flat; PLACES], circle: &[Flat; PLACES], each: &mut dyn FnMut(f64)) {
    let slope = |line: &[Flat; PLACES], k: usize| minus(line[(k + 1).min(PLACES - 1)], line[k.max(1) - 1]);
    for k in 0..PLACES {
        let across = minus(circle[k], border[k]);
        let (a, b) = (slope(border, k), slope(circle, k));
        for t in [0.0, 0.1, 0.3, 0.6, 1.0] {
            let along = [0, 1].map(|d| (1.0 - t) * a[d] + t * b[d]);
            each(turn(across, along) / (size(across) * size(along)).max(f64::MIN_POSITIVE));
        }
    }
}

/// The corners on the circle of an arm, as directions beside its axis, so that the lines from the borders cross them as straight as they can
fn corners(borders: &[[Flat; PLACES]], circle: &dyn Fn(Flat) -> Flat) -> (Vec<Flat>, f64) {
    let count = borders.len();
    let part = |from: Flat, to: Flat| -> [Flat; PLACES] {
        let step = angle(from, to) / (PLACES - 1) as f64;
        let [c, s] = [cos(step), sin(step)];
        let mut at = from;
        std::array::from_fn(|_| {
            let here = at;
            at = [c * at[0] - s * at[1], s * at[0] + c * at[1]];
            circle(here)
        })
    };
    let all_angles = |ring: &[Flat], each: &mut dyn FnMut(f64)| {
        for h in 0..count {
            let (from, to) = (ring[h], ring[(h + 1) % count]);
            if turn(from, to) <= 0.0 {
                each(-1.0);
            }
            straightness(&borders[h], &part(from, to), each);
        }
    };
    let least = |ring: &[Flat]| {
        let mut least = 1.0f64;
        all_angles(ring, &mut |angle| least = least.min(angle));
        least
    };
    // Counts the small ones most.
    let price = |ring: &[Flat]| {
        let mut sum = 0.0;
        all_angles(ring, &mut |angle| sum += topo_core::math::exp(-12.0 * angle));
        sum
    };
    let starts: Vec<Flat> = borders.iter().map(|b| b[0]).collect();
    let mean = starts.iter().fold([0.0; 2], |sum, p| [sum[0] + p[0], sum[1] + p[1]]);
    let mean = mean.map(|x| x / count as f64);
    let direction = |p: Flat| towards(p, p, 0.0);
    // Away from the middle, and straight away from the borders on both sides
    let first: Vec<Flat> = starts.iter().map(|p| direction(minus(*p, mean))).collect();
    let second = (0..count).map(|h| {
        let (before, after) = (&borders[(h + count - 1) % count], &borders[h]);
        let a = direction(minus(before[PLACES - 1], before[PLACES - 2]));
        let b = direction(minus(after[1], after[0]));
        direction([a[1] + b[1], -a[0] - b[0]])
    });
    let third: Vec<Flat> = starts.iter().map(|p| direction(*p)).collect();
    let mut ring = first;
    for other in [second.collect(), third] {
        if price(&other) < price(&ring) {
            ring = other;
        }
    }
    let mut now = price(&ring);
    let mut step = 0.3;
    while step > 0.02 {
        let mut moved = false;
        for kind in 0..3 * count + 1 {
            for by in [step, -step] {
                let mut next = ring.clone();
                let (h, beside) = (kind / 3, (kind / 3 + 1) % count);
                if kind == 3 * count {
                    next.iter_mut().for_each(|p| *p = turned(*p, by));
                } else {
                    next[h] = turned(next[h], by);
                    if !kind.is_multiple_of(3) {
                        next[beside] = turned(next[beside], if kind % 3 == 1 { by } else { -by });
                    }
                }
                let price = price(&next);
                if price < 0.999 * now {
                    (ring, now, moved) = (next, price, true);
                }
            }
        }
        if !moved {
            step *= 0.5;
        }
    }
    let least = least(&ring);
    (ring, least)
}

/// A joint divided into faces that have no poles yet
pub struct Laid<'a> {
    pub joint: &'a Joint,
    pub widest: f64,
    pub reaches: Vec<Reach<'a>>,
    pub borders: Borders,
    pub planes: Vec<Plane>,
    /// Corners on each circle
    pub rings: Vec<Vec<Flat>>,
    /// Along the lines from the borders of each arm to its circle
    pub away: Vec<Even>,
    /// The least sine of an angle at which a line meets a border or a circle
    least: f64,
}

impl Joint {
    /// `None` if faces like this do not fit it, for example since not all of it can be seen from its middle.
    pub fn faces(&self, near: &Near<'_>) -> Option<Faces> {
        // A single arm at a zone has no such borders.
        let is_single = self.in_zone && self.arms.len() == 1;
        let mut layouts = LONGEST
            .iter()
            .take(if is_single { 1 } else { LONGEST.len() })
            .filter_map(|longest| {
                let layout = self.layout(near, *longest)?;
                (layout.least > LEAST_ANGLE).then_some(layout)
            });
        layouts.find_map(|layout| layout.faces(near))
    }

    fn layout<'a>(&'a self, near: &'a Near<'a>, longest: f64) -> Option<Laid<'a>> {
        let rods = &near.shape.rods;
        let reaches = self.arms.iter().map(|arm| {
            let rod = &rods[arm.rod];
            let (start, way) = if arm.end == 0 {
                (rod.from, rod.way)
            } else {
                (rod.to(), scale(rod.way, -1.0))
            };
            Reach {
                near,
                start,
                way,
                axes: across(way),
                radius: arm.radius.unwrap_or(rod.radius),
                circle: arm.from,
                over: 2.0 * BECOMES * rod.radius,
                is_cut: arm.radius.is_none(),
            }
        });
        let mut reaches: Vec<Reach<'_>> = reaches.collect();
        let widest = self
            .arms
            .iter()
            .map(|arm| rods[arm.rod].ends[arm.end])
            .fold(0.0, f64::max);
        let to_circle = |reach: &Reach<'_>| unit(sub(add(reach.start, scale(reach.way, reach.circle)), self.middle));
        let ways: Vec<Vec3> = reaches.iter().map(to_circle).collect();
        let borders = self.borders(near, &ways, longest, widest)?;
        let mut planes = vec![];
        let (mut rings, mut least) = (vec![], 1.0f64);
        for ((reach, arm), own) in reaches.iter_mut().zip(&self.arms).zip(&borders.loops) {
            let mut lines = vec![];
            for side in own {
                let mut line = [[0.0; 3]; PLACES];
                for (k, way) in line.iter_mut().enumerate() {
                    *way = borders.at(near, self, widest, *side, k as f64 / (PLACES - 1) as f64)?;
                }
                lines.push(line);
            }
            // The circle has to be far enough from the borders for the joint to become the strut on the way.
            let outside = |p: Vec3| near.outside(p);
            let mut farthest = f64::NEG_INFINITY;
            for way in lines.iter().flatten() {
                let far = leaves(&outside, self.middle, *way, 1.3 * widest)?;
                let along = dot(sub(add(self.middle, scale(*way, far)), reach.start), reach.way);
                farthest = farthest.max(along);
            }
            let least_way = 2.0 * LEAST_WAY * reach.radius;
            reach.circle = reach.circle.max(farthest + least_way).min(arm.most);
            reach.over *= ((reach.circle - farthest) / least_way).min(1.0);
            let needed = if reach.is_cut { LEAST_TO_CUT } else { LEAST_TO_CIRCLE };
            if reach.circle - farthest < needed * reach.radius {
                return None;
            }
            let pole = to_circle(reach);
            let plane = Plane {
                pole,
                axes: across(pole),
            };
            let first = unit(square_to(plane.axes[0], reach.way));
            reach.axes = [first, cross(reach.way, first)];
            let drawn: Vec<[Flat; PLACES]> = lines.iter().map(|line| line.map(|way| plane.of(way))).collect();
            // `corners` wants a place in any case. Without one here there is none for a pole either.
            let on_circle = |beside: Flat| {
                let p = reach.on_circle(beside).unwrap_or(self.middle);
                plane.of(unit(sub(p, self.middle)))
            };
            let (ring, straight) = corners(&drawn, &on_circle);
            least = least.min(straight);
            rings.push(ring);
            planes.push(plane);
        }
        let mut of = Laid {
            joint: self,
            widest,
            reaches,
            borders,
            planes,
            rings,
            away: vec![],
            least,
        };
        of.away = (0..self.arms.len())
            .map(|arm| of.even(near, arm))
            .collect::<Option<_>>()?;
        Some(of)
    }
}

impl Reach<'_> {
    /// At the end of the faces, in this direction beside the axis
    pub fn on_circle(&self, [x, y]: Flat) -> Option<Vec3> {
        let beside = add(scale(self.axes[0], x), scale(self.axes[1], y));
        let center = add(self.start, scale(self.way, self.circle));
        let far = if self.is_cut {
            leaves(&|p| self.near.outside(p), center, beside, 1.3 * self.radius)?
        } else {
            self.radius
        };
        Some(add(center, scale(beside, far)))
    }
}
