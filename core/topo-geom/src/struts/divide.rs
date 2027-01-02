//! Where a strut is nothing but a cylinder, and what it meets in between.

use super::exact::Exact;
use super::form::Form;
use super::near::{Near, SUNK, leaves};
use super::shape::{Image, Rod, Shape, images};
use super::shares::across;
use crate::angle::{cos, sin};
use crate::vector::{Vec3, add, dot, scale, sub};

// In diameters of the strut itself
/// Between places along a strut where it is compared with the formula, and at how many places around it
const STEP: f64 = 0.05;
const AROUND: usize = 16;
/// Shorter stretches with nothing but the strut do not count.
const SHORTEST: f64 = 0.1;
/// Between two joints without such a stretch the strut becomes a cylinder all the same, if they are at least so far apart.
const APART: f64 = 0.6;
/// How much longer what leads through a face becomes: the joint before it has to end somewhere, and beyond the face nothing counts.
const THROUGH: f64 = 4.0;

// In diameters of the thinnest strut
/// A strut is nothing but a cylinder where the formula is so close to it.
const CLOSE: f64 = 0.002;
/// What is farther away than this adds nothing.
const REACH: f64 = 2.5;

/// A share of a body from which on it counts at a place
const LEAST: f64 = 0.005;

/// What a strut ends in, or what it goes through
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Center {
    /// Where struts meet outside of all zones
    Node(Vec3),
    /// The surface of a zone, with its slope
    Zone(Vec3, Vec3),
    /// Beyond a face of the part
    Beyond,
}

/// A stretch of a strut that belongs to a joint, as distances from its first end. Without a center other struts pass by there.
#[derive(Clone, Debug)]
pub struct Knot {
    pub from: f64,
    pub to: f64,
    pub centers: Vec<Center>,
}

/// A stretch of a strut that is nothing but a cylinder, or a place between two joints without one
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub from: f64,
    pub to: f64,
    pub is_round: bool,
}

/// A strut: its knots, and between each two of them a run, unless they lie on both sides of a zone
#[derive(Clone, Debug, Default)]
pub struct Divided {
    pub knots: Vec<Knot>,
    pub runs: Vec<Option<Run>>,
    /// Knots without a center, and what passes by there: another strut and the place along it
    pub beside: Vec<(usize, usize, f64)>,
}

/// The whole part, seen from its middle
pub struct Part {
    pub all: Vec<Image>,
    pub shape: Shape,
    /// What stays solid: zones in the formula
    pub solid: Vec<Exact>,
    /// So many rods of the computed share are struts, the others lead through faces.
    pub struts: usize,
    pub share: usize,
    pub planes: [bool; 3],
    pub thinnest: f64,
}

fn nearest(zones: &[Exact], p: Vec3) -> (f64, Vec3) {
    let all = zones.iter().map(|zone| zone.outside(p, 0.0));
    all.fold((f64::INFINITY, [0.0; 3]), |a, b| if b.0 < a.0 { b } else { a })
}

impl Part {
    /// `zones`: those of the form, as far as they go on beyond the sides of the part
    pub fn new(form: &Form, zones: &[Vec<Exact>]) -> Self {
        let thinnest = form.rods.iter().fold(f64::INFINITY, |a, rod| a.min(2.0 * rod.radius));
        let solid: Vec<Exact> = zones.iter().step_by(2).flatten().cloned().collect();
        let is_in_zone = |p: Vec3| solid.iter().any(|zone| zone.outside(p, 0.0).0 < 0.0);
        let mut rods = form.rods.clone();
        // What leads through a face within a zone changes nothing there, and zones go on beyond the part themselves.
        let mut through = rods.split_off(form.struts);
        through.retain(|rod| !(is_in_zone(rod.from) && is_in_zone(rod.to())));
        for rod in through.iter_mut().filter(|rod| !is_in_zone(rod.to())) {
            rod.long += THROUGH * 2.0 * rod.radius;
        }
        rods.extend(through);
        let all = images(&rods, form.planes);
        Self {
            shape: Shape::new(&all, form.struts, thinnest, &|p| nearest(&solid, p)),
            struts: form.struts,
            share: rods.len(),
            planes: form.planes,
            solid,
            all,
            thinnest,
        }
    }

    pub fn near(&self, p: Vec3, within: f64) -> Near<'_> {
        Near::new(
            &self.shape,
            &self.solid,
            p,
            within + REACH * self.thinnest,
            SUNK * self.thinnest,
            self.thinnest,
        )
    }

    pub fn rod(&self, r: usize) -> &Rod {
        &self.shape.rods[r]
    }

    /// The image of a strut across more planes of symmetry; itself if it lies in them
    pub fn image_of(&self, r: usize, across: usize) -> usize {
        let Image { of, across: own, rod } = &self.all[r];
        let end = rod.to();
        let in_plane = (0..3)
            .filter(|d| rod.from[*d] == 0.0 && end[*d] == 0.0)
            .map(|d| 1 << d)
            .sum::<usize>();
        let across = (own ^ across) & !in_plane;
        let is_it = |image: &Image| image.of == *of && image.across == across;
        self.all.iter().position(is_it).unwrap_or(r)
    }

    pub fn to_zones(&self, p: Vec3) -> (f64, Vec3) {
        nearest(&self.solid, p)
    }

    pub fn on_axis(&self, r: usize, along: f64) -> Vec3 {
        let rod = self.rod(r);
        add(rod.from, scale(rod.way, along))
    }

    /// Directions around a strut, as long as its radius
    fn round(&self, r: usize) -> [Vec3; AROUND] {
        let rod = self.rod(r);
        let [x, y] = across(rod.way);
        std::array::from_fn(|k| {
            let angle = std::f64::consts::TAU * k as f64 / AROUND as f64;
            scale(add(scale(x, cos(angle)), scale(y, sin(angle))), rod.radius)
        })
    }

    /// Where a strut ends or goes through the surface of a zone, in order
    fn centers(&self, r: usize) -> Vec<(f64, Center)> {
        let rod = self.rod(r);
        let count = (rod.long / (2.0 * STEP * rod.radius)).ceil().max(1.0) as usize;
        let place = |k: usize| rod.long * k as f64 / count as f64;
        let is_in = |t: f64| self.to_zones(self.on_axis(r, t)).0 < 0.0;
        let mut centers = vec![];
        let mut before = is_in(0.0);
        if !before {
            centers.push((0.0, Center::Node(rod.from)));
        }
        for k in 1..=count {
            let now = is_in(place(k));
            if now != before {
                let (mut low, mut high) = (place(k - 1), place(k));
                for _ in 0..40 {
                    let middle = 0.5 * (low + high);
                    if is_in(middle) == before {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                let p = self.on_axis(r, low);
                centers.push((low, Center::Zone(p, self.to_zones(p).1)));
            }
            before = now;
        }
        if !before {
            let is_through = self.all[r].of >= self.struts;
            centers.push((
                rod.long,
                if is_through {
                    Center::Beyond
                } else {
                    Center::Node(rod.to())
                },
            ));
        }
        centers
    }

    /// Between two centers of a strut, the place where its surface can be seen the best from both
    fn between(&self, r: usize, from: f64, to: f64) -> Option<f64> {
        let rod = self.rod(r);
        let round = self.round(r);
        let near = self.near(self.on_axis(r, 0.5 * (from + to)), to - from + rod.widest());
        let outside = |p: Vec3| near.outside(p);
        let count = ((to - from) / (STEP * rod.radius)).ceil().max(4.0);
        let step = (to - from) / count;
        let place = |k: usize| from + step * k as f64;
        let radii = |k: usize| -> Option<Vec<f64>> {
            let far = |way: &Vec3| {
                leaves(
                    &outside,
                    self.on_axis(r, place(k)),
                    scale(*way, 1.0 / rod.radius),
                    rod.radius,
                )
            };
            round.iter().map(far).collect()
        };
        let all: Vec<Option<Vec<f64>>> = (0..=count as usize).map(radii).collect();
        let sight = |k: usize| -> Option<f64> {
            let [before, here, after] = [k - 1, k, k + 1].map(|k| all[k].as_ref());
            let all = before?.iter().zip(here?).zip(after?).map(|((a, radius), b)| {
                let slope = (b - a) / (2.0 * step);
                (radius / (place(k) - from) - slope).min(radius / (to - place(k)) + slope)
            });
            Some(all.fold(f64::INFINITY, f64::min))
        };
        let all = (1..count as usize).filter_map(|k| Some((sight(k)?, place(k))));
        all.max_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, t)| t)
    }

    pub fn divided(&self, r: usize) -> Divided {
        const GROUP: usize = 20;
        let rod = self.rod(r);
        let thick = 2.0 * rod.radius;
        let round = self.round(r);
        let count = (rod.long / (STEP * thick)).ceil().max(1.0) as usize;
        let place = |k: usize| rod.long * k as f64 / count as f64;
        // Stretches where it is more than a cylinder
        let mut other: Vec<[f64; 2]> = vec![];
        let mut causes: Vec<(f64, usize, f64)> = vec![];
        for first in (0..=count).step_by(GROUP) {
            let within = GROUP as f64 * STEP * thick + rod.widest();
            let near = self.near(self.on_axis(r, place((first + GROUP / 2).min(count))), within);
            for k in first..(first + GROUP).min(count + 1) {
                let mut is_other = false;
                let mut passing: Vec<usize> = vec![];
                for p in round.map(|out| add(self.on_axis(r, place(k)), out)) {
                    if near.outside(p).abs() <= CLOSE * self.thinnest {
                        continue;
                    }
                    is_other = true;
                    for n in near.rods.iter().filter(|n| **n != r) {
                        let own = self.rod(*n);
                        if self.shape.part_of(own.outside(p).0) > LEAST && !passing.contains(n) {
                            passing.push(*n);
                            causes.push((place(k), *n, dot(sub(p, own.from), own.way).clamp(0.0, own.long)));
                        }
                    }
                }
                if !is_other {
                    continue;
                }
                let (from, to) = (place(k.saturating_sub(1)), place((k + 1).min(count)));
                match other.last_mut() {
                    Some([_, last]) if from - *last < SHORTEST * thick => *last = to,
                    _ => other.push([from, to]),
                }
            }
        }
        let centers = self.centers(r);
        let mut of = Divided::default();
        let mut knot = Knot {
            from: 0.0,
            to: rod.long,
            centers: vec![],
        };
        let mut cut = |knot: &mut Knot, from: f64, to: f64, run: Option<Run>| {
            knot.to = from;
            let next = Knot {
                from: to,
                to: rod.long,
                centers: vec![],
            };
            of.knots.push(std::mem::replace(knot, next));
            of.runs.push(run);
        };
        for (n, (at, center)) in centers.iter().enumerate() {
            knot.centers.push(*center);
            let Some((next, _)) = centers.get(n + 1) else { break };
            if self.to_zones(self.on_axis(r, 0.5 * (at + next))).0 < 0.0 {
                cut(&mut knot, 0.5 * (at + next), 0.5 * (at + next), None);
                continue;
            }
            let mut runs = vec![];
            let mut from = *at;
            for [low, high] in other.iter().copied().chain([[*next; 2]]) {
                let to = low.min(*next);
                if to - from > SHORTEST * thick {
                    runs.push(Run {
                        from,
                        to,
                        is_round: true,
                    });
                }
                from = from.max(high);
            }
            if runs.is_empty() && next - at > APART * thick {
                runs.extend(self.between(r, *at, *next).map(|t| Run {
                    from: t,
                    to: t,
                    is_round: false,
                }));
            }
            runs.iter().for_each(|run| cut(&mut knot, run.from, run.to, Some(*run)));
        }
        of.knots.push(knot);
        for (k, knot) in of.knots.iter().enumerate().filter(|(_, knot)| knot.centers.is_empty()) {
            let here = causes.iter().filter(|(t, ..)| knot.from <= *t && *t <= knot.to);
            of.beside.extend(here.map(|(_, other, at)| (k, *other, *at)));
        }
        of
    }
}
