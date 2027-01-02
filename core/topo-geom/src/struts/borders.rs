//! The borders between the struts of a joint, and where it meets a zone.

use super::flat::{Flat, minus, size, towards, turned};
use super::joint::{Arm, Joint, Side};
use super::near::{Near, leaves};
use super::shares::{Arc, Shares, across, shares, unit};
use crate::vector::{Vec3, add, dot, length, scale, sub};

/// Cosine between the way into a zone and the slope on its other side
const OTHER_SIDE: f64 = 0.3;

/// The lowest directions that do not end in a zone, around the way into it
struct Rim<'a> {
    near: &'a Near<'a>,
    middle: Vec3,
    inward: Vec3,
    frame: [Vec3; 2],
    /// Radius of the thickest arm
    size: f64,
    arms: &'a [Arm],
}

impl Rim<'_> {
    fn is_below(&self, way: Vec3) -> bool {
        let outside = |p: Vec3| self.near.outside(p);
        let Some(far) = leaves(&outside, self.middle, way, 1.3 * self.size) else {
            return true;
        };
        let p = add(self.middle, scale(way, far));
        let (off, slope) = self.near.to_zones(p);
        // A ray that crosses the zone may meet a strut on its other side, or one that ends there on its own.
        -off > 0.5 * self.near.sunk
            || dot(slope, self.inward) > OTHER_SIDE
            || far * dot(way, self.inward) > self.size + self.near.thinnest
            || !self.near.is_at(p, self.arms)
    }

    fn flat(&self, way: Vec3) -> Flat {
        self.frame.map(|side| dot(way, side))
    }

    fn stretch(&self, from: Flat, to: Flat) -> Option<Border> {
        let steps = steps(&|t| {
            let way = self.at(towards(from, to, t))?;
            on_surface(self.near, self.middle, way, self.size)
        });
        Some(Border::Rim([from, to], Even::new(&steps?)?))
    }

    /// Around the way into the zone, in this direction beside it
    fn at(&self, [x, y]: Flat) -> Option<Vec3> {
        let beside = unit(add(scale(self.frame[0], x), scale(self.frame[1], y)));
        // `t` is the tangent of half the angle.
        let way = |t: f64| unit(add(scale(self.inward, 1.0 - t * t), scale(beside, 2.0 * t)));
        let mut low = 0.2;
        if !self.is_below(way(low)) {
            return None;
        }
        let mut high = 1.15 * low;
        while self.is_below(way(high)) {
            low = high;
            high *= 1.15;
            if high > 12.0 {
                return None;
            }
        }
        for _ in 0..44 {
            let middle = 0.5 * (low + high);
            if self.is_below(way(middle)) {
                low = middle;
            } else {
                high = middle;
            }
        }
        Some(way(high))
    }
}

/// So many places decide how long a curve is up to each of them.
pub const PARTS: usize = 32;

/// Makes the parameter of a curve grow evenly with its length. Where a joint reaches far between two struts, or bends around an edge of a zone, a
/// small change of the direction is a long way.
#[derive(Clone, Debug)]
pub struct Even {
    /// Share of the length up to some places, their own parameter, and how fast that grows there with the share
    places: Vec<[f64; 3]>,
}

impl Even {
    /// From the lengths between places with evenly growing parameters. `None` if there is no length
    pub fn new(steps: &[f64; PARTS]) -> Option<Self> {
        let speed = |k: usize| 0.5 * (steps[k.max(1) - 1] + steps[k.min(PARTS - 1)]);
        let mut lengths = vec![0.0];
        for k in 0..PARTS {
            lengths.push(lengths[k] + 0.5 * (speed(k) + speed(k + 1)));
        }
        let whole = lengths[PARTS];
        let even = |k: usize| k as f64 / PARTS as f64;
        let places = (0..=PARTS).map(|k| [lengths[k] / whole, even(k), whole / (PARTS as f64 * speed(k))]);
        (whole > 0.0).then(|| Self {
            places: places.collect(),
        })
    }

    pub fn at(&self, t: f64) -> f64 {
        let last = self.places.len() - 2;
        let k = self.places.partition_point(|[long, ..]| *long <= t).clamp(1, last + 1) - 1;
        let [[a, from, slope], [b, to, other]] = [self.places[k], self.places[k + 1]];
        let (x, long) = ((t - a) / (b - a), b - a);
        from * (1.0 + 2.0 * x) * (1.0 - x) * (1.0 - x)
            + to * (3.0 - 2.0 * x) * x * x
            + long * x * (1.0 - x) * (slope * (1.0 - x) - other * x)
    }
}

/// The lengths between places on the surface
pub fn steps(place: &dyn Fn(f64) -> Option<Vec3>) -> Option<[f64; PARTS]> {
    let all = (0..=PARTS).map(|k| place(k as f64 / PARTS as f64));
    let all: Vec<Vec3> = all.collect::<Option<_>>()?;
    Some(std::array::from_fn(|k| length(sub(all[k + 1], all[k]))))
}

/// The surface in this direction from the middle of a joint, whose thickest arm has this radius
pub fn on_surface(near: &Near<'_>, middle: Vec3, way: Vec3, widest: f64) -> Option<Vec3> {
    let far = leaves(&|p| near.outside(p), middle, way, 1.3 * widest)?;
    Some(add(middle, scale(way, far)))
}

/// A part of the border around an arm, as directions
#[derive(Clone, Debug)]
pub enum Border {
    Arc(Arc, Even),
    /// Of a rim, from one direction beside the way into the zone to another
    Rim([Flat; 2], Even),
}

/// Borders, the loop of them around each arm, and those at a zone in their order around it
pub struct Borders {
    pub all: Vec<Border>,
    pub loops: Vec<Vec<Side>>,
    pub rim: Vec<Side>,
}

impl Borders {
    pub fn at(&self, near: &Near<'_>, joint: &Joint, widest: f64, (n, back): Side, t: f64) -> Option<Vec3> {
        let t = if back { 1.0 - t } else { t };
        match &self.all[n] {
            Border::Arc(arc, even) => Some(arc.at(even.at(t))),
            Border::Rim([from, to], even) => joint.rim(near, widest).at(towards(*from, *to, even.at(t))),
        }
    }
}

impl Joint {
    /// `longest`: the cosine of it. `widest`: radius of the thickest arm
    pub fn borders(&self, near: &Near<'_>, ways: &[Vec3], longest: f64, widest: f64) -> Option<Borders> {
        let even = |arc: Arc| {
            let steps = steps(&|t| on_surface(near, self.middle, arc.at(t), widest));
            Some(Border::Arc(arc, Even::new(&steps?)?))
        };
        if !self.in_zone {
            let Shares { arcs, loops } = shares(ways, longest)?;
            return Some(Borders {
                all: arcs.into_iter().map(even).collect::<Option<_>>()?,
                loops,
                rim: vec![],
            });
        }
        let rim = self.rim(near, widest);
        if let [way] = ways {
            // Counterclockwise as seen from the arm, which looks against the way into the zone
            let beside = rim.flat(*way);
            let first = if size(beside) > 1e-6 {
                towards(beside, beside, 0.0)
            } else {
                [1.0, 0.0]
            };
            let corner = |k: usize| (0..k).fold(turned(first, std::f64::consts::FRAC_PI_4), |[x, y], _| [y, -x]);
            let all = (0..4).map(|k| rim.stretch(corner(k), corner(k + 1)));
            let all: Vec<Border> = all.collect::<Option<_>>()?;
            let sides: Vec<Side> = (0..4).map(|k| (k, false)).collect();
            return Some(Borders {
                all,
                loops: vec![sides.clone()],
                rim: sides,
            });
        }
        let Shares { arcs, loops } = shares(ways, longest)?;
        // Of each arc what is not in the zone
        let mut all = vec![];
        for arc in &arcs {
            const STEPS: usize = 24;
            let is_free: Vec<bool> = (0..=STEPS)
                .map(|k| !rim.is_below(arc.at(k as f64 / STEPS as f64)))
                .collect();
            let Some(first) = is_free.iter().position(|free| *free) else {
                all.push(None);
                continue;
            };
            let last = is_free.iter().rposition(|free| *free)?;
            if is_free[first..=last].contains(&false) {
                return None;
            }
            let edge = |free: usize, below: usize| {
                let (mut free, mut below) = (free as f64 / STEPS as f64, below as f64 / STEPS as f64);
                for _ in 0..44 {
                    let middle = 0.5 * (free + below);
                    if rim.is_below(arc.at(middle)) {
                        below = middle
                    } else {
                        free = middle
                    }
                }
                arc.at(free)
            };
            all.push(Some(Arc {
                from: if first == 0 { arc.from } else { edge(first, first - 1) },
                to: if last == STEPS { arc.to } else { edge(last, last + 1) },
            }));
        }
        let mut borders: Vec<Border> = vec![];
        let mut number: Vec<Option<usize>> = vec![];
        for arc in &all {
            number.push(arc.map(|_| borders.len()));
            if let Some(arc) = arc {
                borders.push(even(*arc)?);
            }
        }
        let (mut new, mut around) = (vec![], vec![]);
        for (own, way) in loops.iter().zip(ways) {
            let ends = |(a, back): Side| all[a].map(|Arc { from, to }| if back { [to, from] } else { [from, to] });
            let kept: Vec<Side> = own.iter().filter(|(a, _)| all[*a].is_some()).copied().collect();
            // Where one does not go on in the next
            let gaps: Vec<usize> = (0..kept.len())
                .filter(|k| ends(kept[*k]).map(|e| e[1]) != ends(kept[(*k + 1) % kept.len()]).map(|e| e[0]))
                .collect();
            let side = |(a, back): Side| Some((number[a]?, back));
            let [gap] = gaps[..] else {
                if gaps.is_empty() && kept.len() == own.len() {
                    new.push(kept.into_iter().map(side).collect::<Option<_>>()?);
                    continue;
                }
                return None;
            };
            let mut ring: Vec<Side> = (1..=kept.len())
                .map(|k| side(kept[(gap + k) % kept.len()]))
                .collect::<Option<_>>()?;
            // Back along the zone, in the sense that goes around the arm
            let [from, to] = [ends(kept[gap])?[1], ends(kept[(gap + 1) % kept.len()])?[0]].map(|p| {
                let beside = rim.flat(p);
                towards(beside, beside, 0.0)
            });
            let middle = towards(from, to, 0.5);
            let straight = [middle[0], middle[1]];
            let is_ours = |beside: Flat| {
                let at = rim.at(beside)?;
                let nearest = ways.iter().map(|other| dot(*other, at)).fold(-1.0, f64::max);
                Some(dot(*way, at) >= nearest)
            };
            let middle = if size([from[0] + to[0], from[1] + to[1]]) > 0.05 && is_ours(straight)? {
                straight
            } else {
                // More than half around
                let other = [-straight[0], -straight[1]];
                let beside = rim.flat(*way);
                let own = towards(beside, beside, 0.0);
                if is_ours(other)? {
                    other
                } else if is_ours(own)? {
                    own
                } else {
                    return None;
                }
            };
            for part in [[from, middle], [middle, to]] {
                ring.push((borders.len(), false));
                around.push((borders.len(), false));
                borders.push(rim.stretch(part[0], part[1])?);
            }
            new.push(ring);
        }
        // In one line around the zone
        let ends = |(n, _): Side| match &borders[n] {
            Border::Rim(ends, _) => *ends,
            Border::Arc(..) => [[0.0; 2]; 2],
        };
        let mut ordered: Vec<Side> = vec![];
        while !around.is_empty() {
            let at = ordered.last().map(|side| ends(*side)[1]);
            let next = around
                .iter()
                .position(|side| at.is_none_or(|at| size(minus(ends(*side)[0], at)) < 1e-6))?;
            let pair: Vec<Side> = around.drain(next..next + 2).collect();
            ordered.extend(pair);
        }
        Some(Borders {
            all: borders,
            loops: new,
            rim: ordered,
        })
    }

    fn way_of(&self, near: &Near<'_>, arm: &Arm) -> Vec3 {
        scale(near.shape.rods[arm.rod].way, if arm.end == 0 { 1.0 } else { -1.0 })
    }

    fn rim<'a>(&'a self, near: &'a Near<'a>, widest: f64) -> Rim<'a> {
        let ways = self.arms.iter().map(|arm| self.way_of(near, arm));
        // Between the way straight into the zone and that of the struts
        let out = add(unit(near.to_zones(self.middle).1), unit(ways.fold([0.0; 3], add)));
        let inward = scale(unit(out), -1.0);
        Rim {
            near,
            middle: self.middle,
            inward,
            frame: across(inward),
            size: widest,
            arms: &self.arms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_steps_of_the_parameter_are_even_steps_of_the_length() {
        // A parabola, with a parameter that leaves most of its length to the last places
        let place = |t: f64| [t + t * t * t, t * t * t * t * t * t, 0.0];
        let even = Even::new(&steps(&|t| Some(place(t))).unwrap()).unwrap();
        assert_eq!([0.0, 1.0].map(|t| even.at(t)), [0.0, 1.0]);
        let own: Vec<f64> = (0..10)
            .map(|k| {
                length(sub(
                    place(even.at(0.1 * f64::from(k + 1))),
                    place(even.at(0.1 * f64::from(k))),
                ))
            })
            .collect();
        let mean = own.iter().sum::<f64>() / 10.0;
        assert!(own.iter().all(|step| (step / mean - 1.0).abs() < 0.03), "{own:?}");
        assert!(Even::new(&[0.0; PARTS]).is_none());
    }
}
