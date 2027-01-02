//! The formula of a part made of struts: round bars that flow into each other where they meet.

use crate::vector::{Vec3, add, dot, length, scale, sub};
use topo_core::math::{exp, ln};

/// How far the surface goes around a corner, in diameters of the thinnest strut
pub const ROUND: f64 = 0.35;
/// How long the way is on which the middle of a bar comes to its end, in its diameters. A sudden end would be a jump of the curvature.
const SOFT: f64 = 0.4;
/// Radius of the throat between struts that meet at an acute angle, in diameters of the thinnest strut. Without it the throat would get sharper
/// with the angle, 0.04 at 24 degrees. There 0.25 is still too sharp: the stress stays as high as without it, and only 0.5 takes the peak away.
const THROAT: f64 = 0.5;
/// Cosines of the angles between two struts from which on the throat begins to count, and from which on it counts in full: 75 and 55 degrees
const ACUTE: [f64; 2] = [0.26, 0.57];
/// Sine of the angle on both sides of the place where the throat touches the strut in which one goes over into the other
const TURN: f64 = 0.64;

/// A cylinder, wider at its ends
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rod {
    pub from: Vec3,
    /// Of length 1
    pub way: Vec3,
    pub long: f64,
    /// In the middle
    pub radius: f64,
    /// At both ends, where a joint is thicker than its struts
    pub ends: [f64; 2],
}

/// 0 up to -`half`, x from `half` on, and smooth up to its curvature between, with the slope
fn from_zero(x: f64, half: f64) -> (f64, f64) {
    if x >= half {
        return (x, 1.0);
    }
    let up = (x + half).max(0.0);
    let all = 16.0 * half * half * half;
    (
        up * up * up * (3.0 * half - x) / all,
        up * up * (3.0 * (3.0 * half - x) - up) / all,
    )
}

/// From 0 to 1, with no slope and no curvature at both ends
pub fn smooth_step(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (10.0 - x * (15.0 - 6.0 * x))
}

impl Rod {
    pub fn new(from: Vec3, to: Vec3, radius: f64, ends: [f64; 2]) -> Self {
        let way = sub(to, from);
        let long = length(way);
        Self {
            from,
            way: scale(way, 1.0 / long.max(f64::MIN_POSITIVE)),
            long,
            radius,
            ends,
        }
    }

    pub fn to(&self) -> Vec3 {
        add(self.from, scale(self.way, self.long))
    }

    pub fn widest(&self) -> f64 {
        self.ends.iter().fold(self.radius, |a, b| a.max(*b))
    }

    /// Nearly the distance from its surface, negative inside, and its slope
    pub fn outside(&self, p: Vec3) -> (f64, Vec3) {
        let off = sub(p, self.from);
        let soft = (2.0 * SOFT * self.radius).min(0.5 * self.long);
        let (low, slope) = from_zero(dot(off, self.way), soft);
        let (left, other) = from_zero(self.long - low, soft);
        let (at, slope) = (self.long - left, slope * other);
        let (mut radius, mut wider) = (self.radius, 0.0);
        for (at, end, sign) in [(at, self.ends[0], -1.0), (left, self.ends[1], 1.0)] {
            // It thins out within three of its radii, smoothly into the strut.
            let part = (1.0 - at / (3.0 * end).max(f64::MIN_POSITIVE)).max(0.0);
            let more = (end - self.radius) * part;
            if self.radius + more * part > radius {
                radius = self.radius + more * part;
                wider = sign * 2.0 * more / (3.0 * end);
            }
        }
        let beside = sub(off, scale(self.way, at));
        let far = length(beside);
        let out = scale(beside, 1.0 / far.max(f64::MIN_POSITIVE));
        let along = slope * (dot(out, self.way) + wider);
        (far - radius, sub(out, scale(self.way, along)))
    }
}

/// A bar of the whole part: the image of one of the computed share across some planes of symmetry, one bit for each
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Image {
    pub of: usize,
    pub across: usize,
    pub rod: Rod,
}

/// Across these planes, one bit for each
pub fn turned(p: Vec3, across: usize) -> Vec3 {
    [0, 1, 2].map(|d| if across >> d & 1 == 1 { -p[d] } else { p[d] })
}

/// Of each bar itself and all its images. Those of the computed share come first, in their order.
pub fn images(rods: &[Rod], planes: [bool; 3]) -> Vec<Image> {
    let mut all = vec![];
    for across in (0..8).filter(|across| (0..3).all(|d| planes[d] || across >> d & 1 == 0)) {
        for (of, rod) in rods.iter().enumerate() {
            let end = rod.to();
            // One in the plane is its own image.
            if (0..3).all(|d| across >> d & 1 == 0 || rod.from[d] != 0.0 || end[d] != 0.0) {
                let rod = Rod {
                    from: turned(rod.from, across),
                    way: turned(rod.way, across),
                    ..*rod
                };
                all.push(Image { of, across, rod });
            }
        }
    }
    all
}

/// Two bars that meet at an acute angle, and how much their throat counts
pub type Acute = ([usize; 2], f64);

/// Bars, which are joined where an end of one is exactly that of another
pub struct Shape {
    pub rods: Vec<Rod>,
    pub acute: Vec<Acute>,
    /// Distances that differ by this differ by a factor of e in what they add to [`part_of`](Self::part_of).
    pub round: f64,
    throat: f64,
}

impl Shape {
    pub fn new(rods: Vec<Rod>, thinnest: f64) -> Self {
        let mut acute = vec![];
        for (i, a) in rods.iter().enumerate() {
            for (j, b) in rods.iter().enumerate().take(i) {
                for (p, out) in [(a.from, 1.0), (a.to(), -1.0)] {
                    for (q, other) in [(b.from, 1.0), (b.to(), -1.0)] {
                        let cosine = out * other * dot(a.way, b.way);
                        let much = smooth_step((cosine - ACUTE[0]) / (ACUTE[1] - ACUTE[0]));
                        if much > 0.0 && length(sub(p, q)) < 1e-9 * thinnest {
                            acute.push(([i, j], much));
                        }
                    }
                }
            }
        }
        Self {
            rods,
            acute,
            round: 0.5 * ROUND * thinnest,
            throat: THROAT * thinnest,
        }
    }

    /// The parts of all bodies are added. What is this far from nothing but one body has its distance.
    pub fn part_of(&self, off: f64) -> f64 {
        exp((-off / self.round).min(40.0))
    }

    pub fn distance_of(&self, sum: f64) -> f64 {
        -ln(sum.max(f64::MIN_POSITIVE)) * self.round
    }

    /// What two bars that meet at an acute angle add to their own parts. Without it a place where both are as near is rounded with a radius that
    /// shrinks with the angle; with it a ball fits in there.
    pub fn throat_of(&self, ([i, j], much): Acute, p: Vec3) -> f64 {
        let [(a, along), (b, other)] = [i, j].map(|n| self.rods[n].outside(p));
        let both = self.part_of(a) + self.part_of(b);
        if both < 1e-12 {
            return 0.0;
        }
        let cosine = dot(along, other) / (length(along) * length(other)).max(f64::MIN_POSITIVE);
        // Of half the angle between their surfaces, as they are here
        let [sine, cosine, much] = [
            (0.5 * (1.0 + cosine)).max(0.0025).sqrt(),
            (0.5 * (1.0 - cosine)).max(0.0025).sqrt(),
            much * smooth_step(0.5 * (1.0 - cosine)),
        ];
        // From the middle of the ball, which touches both
        let inward = (self.throat - 0.5 * (a + b)) / sine;
        let across = (a - b).abs() / (2.0 * cosine);
        let far = (inward * inward + across * across).sqrt();
        // Sine and cosine of the angle from where the ball touches the nearer bar
        let beyond = (across * sine - inward * cosine) / far.max(f64::MIN_POSITIVE);
        let straight = (across * cosine + inward * sine) / far.max(f64::MIN_POSITIVE);
        let share = if straight < 0.0 {
            straight
        } else {
            let turned = from_zero(beyond, TURN).0;
            (1.0 - turned * turned).max(0.0).sqrt()
        };
        let ball = self.throat - far * share;
        let deeper = much * (self.distance_of(both) - ball) / self.round;
        both * (exp(deeper.clamp(-40.0, 40.0)) - 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angle::{cos, sin};

    #[test]
    fn slopes_are_those_of_the_distances_also_at_wider_ends() {
        let rod = Rod::new([1.0, 2.0, 0.0], [1.0, 5.0, 4.0], 0.5, [0.7, 0.5]);
        for n in 0..500 {
            let p = [5, 7, 11].map(|m| f64::from(n * m % 41) / 41.0 * 7.0 - 1.0);
            let (_, slope) = rod.outside(p);
            for d in 0..3 {
                let [before, after] = [-1e-6, 1e-6].map(|by| {
                    let mut at = p;
                    at[d] += by;
                    rod.outside(at).0
                });
                assert!((slope[d] - (after - before) / 2e-6).abs() < 1e-5, "{p:?}");
            }
        }
    }

    /// In the plane of two struts, where they part: the surface in the middle between them, and beside it
    #[test]
    fn a_ball_fits_between_struts_at_any_acute_angle() {
        for scale in [1.0, 1e-3] {
            for degrees in [15.0, 24.0, 40.0, 55.0] {
                let half = f64::to_radians(0.5 * degrees);
                let rods = [1.0, -1.0].map(|side| {
                    let to = [8.0 * cos(half), 8.0 * side * sin(half), 0.0].map(|x| x * scale);
                    Rod::new([0.0; 3], to, 0.5 * scale, [0.5 * scale; 2])
                });
                let shape = Shape::new(rods.to_vec(), scale);
                let outside = |x: f64, y: f64| {
                    let p = [x * scale, y * scale, 0.0];
                    let all = rods.iter().map(|rod| shape.part_of(rod.outside(p).0)).sum::<f64>();
                    shape.distance_of(all + shape.throat_of(shape.acute[0], p))
                };
                let edge = |y: f64| {
                    let (mut inside, mut out) = (0.0, 7.9);
                    for _ in 0..60 {
                        let middle = 0.5 * (inside + out);
                        *(if outside(middle, y) < 0.0 {
                            &mut inside
                        } else {
                            &mut out
                        }) = middle;
                    }
                    inside
                };
                let rise = edge(0.1) - edge(0.0);
                let radius = (0.01 + rise * rise) / (2.0 * rise);
                assert!(radius > 0.45, "{degrees}: {radius}");
            }
        }
    }

    #[test]
    fn a_strut_in_a_plane_of_symmetry_is_its_own_image() {
        let rod = |to: Vec3| Rod::new([0.0, 1.0, 1.0], to, 0.5, [0.5; 2]);
        let all = images(&[rod([0.0, 3.0, 1.0]), rod([2.0, 3.0, 1.0])], [true, true, false]);
        let of = |n: usize| {
            all.iter()
                .filter(|image| image.of == n)
                .map(|image| image.across)
                .collect::<Vec<_>>()
        };
        assert_eq!((of(0), of(1)), (vec![0, 2], vec![0, 1, 2, 3]));
    }
}
