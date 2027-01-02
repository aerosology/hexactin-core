//! The formula of a part made of struts close to one place, with the zones there.

use super::exact::Exact;
use super::joint::Arm;
use super::shape::{Acute, AtZone, Shape};
use super::shares::unit;
use crate::vector::{Vec3, add, length, scale, sub};

/// How far below the surface of a zone the faces of a joint end, in diameters of the thinnest strut: the zone itself closes the gap.
pub const SUNK: f64 = 0.01;
/// Where a joint goes over an edge of a zone, it goes around it with this radius, in diameters of the thinnest strut.
const EDGE: f64 = 0.35;

/// The formula close to one place
pub struct Near<'a> {
    pub shape: &'a Shape,
    pub rods: Vec<usize>,
    acute: Vec<Acute>,
    at_zone: Vec<&'a AtZone>,
    zones: Vec<&'a Exact>,
    /// So much smaller the zones are here.
    pub sunk: f64,
    /// Of the thinnest strut
    pub thinnest: f64,
}

impl<'a> Near<'a> {
    pub fn new(shape: &'a Shape, zones: &'a [Exact], p: Vec3, reach: f64, sunk: f64, thinnest: f64) -> Self {
        let rods: Vec<usize> = (0..shape.rods.len())
            .filter(|r| shape.rods[*r].outside(p).0 < reach)
            .collect();
        let acute = shape
            .acute
            .iter()
            .filter(|(both, _)| both.iter().all(|r| rods.contains(r)));
        Self {
            shape,
            acute: acute.copied().collect(),
            at_zone: shape.at_zone.iter().filter(|at| rods.contains(&at.rod)).collect(),
            rods,
            zones: zones.iter().filter(|zone| zone.outside(p, 0.0).0 < reach).collect(),
            sunk,
            thinnest,
        }
    }

    /// How far it is from the zones, whose edges are rounded, and the slope of that
    pub fn to_zones(&self, p: Vec3) -> (f64, Vec3) {
        let all = self.zones.iter().map(|zone| zone.outside(p, EDGE * self.thinnest));
        all.fold((f64::INFINITY, [0.0; 3]), |a, b| if b.0 < a.0 { b } else { a })
    }

    /// Whether one of these struts is the nearest
    pub fn is_at(&self, p: Vec3, arms: &[Arm]) -> bool {
        let off = |r: &usize| self.shape.rods[*r].outside(p).0;
        let nearest = self.rods.iter().min_by(|a, b| off(a).total_cmp(&off(b)));
        let rods = &self.shape.rods;
        // What leads on through a face begins where an arm ends.
        let goes_on = |r: usize, arm: &Arm| {
            let end = if arm.end == 0 {
                rods[arm.rod].from
            } else {
                rods[arm.rod].to()
            };
            let begins = |p: Vec3| length(sub(p, end)) < 1e-9 * self.thinnest;
            arm.rod == r || begins(rods[r].from) || begins(rods[r].to())
        };
        nearest.is_some_and(|r| arms.iter().any(|arm| goes_on(*r, arm)))
    }

    pub fn outside(&self, p: Vec3) -> f64 {
        let shape = self.shape;
        let rods = self.rods.iter().map(|r| shape.part_of(shape.rods[*r].outside(p).0));
        let sum = rods.fold(0.0, |a, b| a + b);
        shape.distance_of(sum + self.throats(p) + self.part_of_zones(p))
    }

    fn throats(&self, p: Vec3) -> f64 {
        let (acute, at_zone) = (self.acute.iter(), self.at_zone.iter());
        let sum = acute.fold(0.0, |sum, both| sum + self.shape.throat_of(*both, p));
        if self.at_zone.is_empty() || self.zones.is_empty() {
            return sum;
        }
        let zones = self.to_zones(p).0 + self.sunk;
        at_zone.fold(sum, |sum, at| sum + self.shape.throat_at_zone(at, zones, p))
    }

    fn part_of_zones(&self, p: Vec3) -> f64 {
        if self.zones.is_empty() {
            return 0.0;
        }
        self.shape.part_of(self.to_zones(p).0 + self.sunk)
    }

    pub fn normal(&self, p: Vec3) -> Vec3 {
        let shape = self.shape;
        let mut slope = [0.0; 3];
        for r in &self.rods {
            let (off, way) = shape.rods[*r].outside(p);
            slope = add(slope, scale(way, shape.part_of(off)));
        }
        if !self.zones.is_empty() {
            slope = add(slope, scale(self.to_zones(p).1, self.part_of_zones(p)));
        }
        if !self.acute.is_empty() || !self.at_zone.is_empty() {
            let step = 1e-5 * self.thinnest;
            for d in 0..3 {
                let [before, after] = [-step, step].map(|by| {
                    let mut at = p;
                    at[d] += by;
                    self.throats(at)
                });
                slope[d] -= shape.round * (after - before) / (2.0 * step);
            }
        }
        unit(slope)
    }
}

/// Where a ray leaves the solid for the first time. `guess`: about how far that is
pub fn leaves(outside: &dyn Fn(Vec3) -> f64, from: Vec3, way: Vec3, guess: f64) -> Option<f64> {
    let value = |t: f64| outside(add(from, scale(way, t)));
    let (mut low, mut high) = (0.02 * guess, 0.02 * guess);
    let (mut below, mut above) = (value(low), 0.0);
    if below > 0.0 {
        return None;
    }
    while above <= 0.0 {
        // No distance changes faster than the place.
        high = low + (-below).max(0.02 * guess);
        above = value(high);
        if above <= 0.0 {
            (low, below) = (high, above);
            if low > 12.0 * guess {
                return None;
            }
        }
    }
    // Regula falsi, which halves the weight of an end that stays
    let mut last = 0;
    for _ in 0..80 {
        let middle = (low * above - high * below) / (above - below);
        if high - low < 1e-13 * guess || !(middle > low && middle < high) {
            break;
        }
        let at = value(middle);
        if at > 0.0 {
            (high, above) = (middle, at);
            if last == 1 {
                below *= 0.5;
            }
            last = 1;
        } else {
            (low, below) = (middle, at);
            if last == -1 {
                above *= 0.5;
            }
            last = -1;
        }
        if at.abs() < 1e-14 * guess {
            return Some(middle);
        }
    }
    Some(0.5 * (low + high))
}
