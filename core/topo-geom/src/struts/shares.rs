//! The directions around a joint, shared among its arms: each belongs to the arm that is the nearest.

use crate::vector::{Vec3, add, cross, dot, length, scale, sub};

/// Cosine of 12 degrees: corners closer to each other become one.
const SAME: f64 = 0.978;

/// A part of a border between two arms, on a great circle
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arc {
    pub from: Vec3,
    pub to: Vec3,
}

/// Each arc by its number, and whether it runs the other way around
pub type Loop = Vec<(usize, bool)>;

#[derive(Clone, Debug, Default)]
pub struct Shares {
    pub arcs: Vec<Arc>,
    /// Around each arm, counterclockwise as seen from its end
    pub loops: Vec<Loop>,
}

pub fn unit(a: Vec3) -> Vec3 {
    scale(a, 1.0 / length(a).max(f64::MIN_POSITIVE))
}

/// Two directions that make a right-handed frame with this one
pub fn across(way: Vec3) -> [Vec3; 2] {
    let mut least = [0.0; 3];
    let steepest = |d: &usize, e: &usize| way[*d].abs().total_cmp(&way[*e].abs());
    least[(0..3).min_by(steepest).unwrap_or(0)] = 1.0;
    let side = unit(cross(way, least));
    [side, cross(way, side)]
}

/// What of a direction does not point along the normal
pub fn square_to(way: Vec3, normal: Vec3) -> Vec3 {
    sub(way, scale(normal, dot(way, normal)))
}

impl Arc {
    pub fn at(&self, t: f64) -> Vec3 {
        unit(add(scale(self.from, 1.0 - t), scale(self.to, t)))
    }
}

/// Divides an arc until none of its parts is longer than an angle with this cosine.
fn divide(from: Vec3, to: Vec3, longest: f64, arcs: &mut Vec<Arc>) {
    if dot(from, to) >= longest {
        arcs.push(Arc { from, to });
        return;
    }
    let middle = unit(add(from, to));
    divide(from, middle, longest, arcs);
    divide(middle, to, longest, arcs);
}

/// `longest`: the cosine of the longest arc. `None` if the arms lie so that their shares have no simple borders.
pub fn shares(arms: &[Vec3], longest: f64) -> Option<Shares> {
    let mut of = Shares::default();
    // For each pair of arms the arcs between them, from one corner to the other
    let mut borders: Vec<([usize; 2], Vec<usize>)> = vec![];
    if let [a, b] = arms {
        let out = unit(sub(*a, *b));
        let normal = cross(*a, *b);
        let normal = if length(normal) > 1e-3 {
            unit(normal)
        } else {
            across(*a)[0]
        };
        let beside = cross(out, normal);
        let corners = [normal, beside, scale(normal, -1.0), scale(beside, -1.0)];
        for k in 0..4 {
            divide(corners[k], corners[(k + 1) % 4], longest.max(-0.1), &mut of.arcs);
        }
        borders.push(([0, 1], (0..of.arcs.len()).collect()));
    } else {
        // Corners are as near to three arms and not nearer to any other.
        let mut corners: Vec<(Vec3, Vec<Vec3>, Vec<usize>)> = vec![];
        for i in 0..arms.len() {
            for j in 0..i {
                for k in 0..j {
                    let normal = cross(sub(arms[j], arms[i]), sub(arms[k], arms[i]));
                    if length(normal) < 1e-9 {
                        continue;
                    }
                    for corner in [unit(normal), scale(unit(normal), -1.0)] {
                        let near = dot(corner, arms[i]);
                        if arms.iter().any(|arm| dot(corner, *arm) > near + 1e-3) {
                            continue;
                        }
                        let own = (0..arms.len()).filter(|n| dot(corner, arms[*n]) > near - 2e-3);
                        let known = corners.iter_mut().find(|(at, ..)| dot(*at, corner) > SAME);
                        if let Some((_, all, near)) = known {
                            all.push(corner);
                            near.extend(own);
                        } else {
                            corners.push((corner, vec![corner], own.collect()));
                        }
                    }
                }
            }
        }
        for (at, all, _) in &mut corners {
            *at = unit(all.iter().fold([0.0; 3], |sum, p| add(sum, *p)));
        }
        for i in 0..arms.len() {
            for j in i + 1..arms.len() {
                let both = corners
                    .iter()
                    .filter(|(.., near)| near.contains(&i) && near.contains(&j));
                let mut ends: Vec<Vec3> = both.map(|(at, ..)| *at).collect();
                if ends.len() < 2 {
                    continue;
                }
                // Around the circle on which both are as near. One that several corners became may lie on it beside their border.
                let out = unit(sub(arms[i], arms[j]));
                let first = unit(square_to(ends[0], out));
                let around = |p: &Vec3| {
                    let p = unit(square_to(*p, out));
                    let (x, y) = (dot(p, first), dot(p, cross(out, first)));
                    if y >= 0.0 { 1.0 - x } else { 3.0 + x }
                };
                ends[1..].sort_by(|a, b| around(a).total_cmp(&around(b)));
                let parts = (0..ends.len()).map(|k| {
                    let (from, to) = (ends[k], ends[(k + 1) % ends.len()]);
                    let between = add(from, to);
                    let middle = if length(between) < 0.2 {
                        cross(out, from)
                    } else if dot(cross(from, to), out) > 0.0 {
                        between
                    } else {
                        scale(between, -1.0)
                    };
                    let middle = unit(square_to(middle, out));
                    let others = (0..arms.len()).filter(|n| *n != i && *n != j);
                    let room = dot(arms[i], middle) - others.map(|n| dot(arms[n], middle)).fold(-9.0, f64::max);
                    (room, from, middle, to)
                });
                let Some((room, from, middle, to)) = parts.max_by(|a, b| a.0.total_cmp(&b.0)) else {
                    continue;
                };
                if room < 0.0 {
                    continue;
                }
                let first = of.arcs.len();
                let half = dot(from, middle);
                if half > 0.0 && 2.0 * half * half - 1.0 >= longest {
                    of.arcs.push(Arc { from, to });
                } else {
                    divide(from, middle, longest, &mut of.arcs);
                    divide(middle, to, longest, &mut of.arcs);
                }
                borders.push(([i, j], (first..of.arcs.len()).collect()));
            }
        }
    }
    for (n, arm) in arms.iter().enumerate() {
        let [x, y] = across(*arm);
        let mut own: Vec<(usize, bool)> = vec![];
        for (_, arcs) in borders.iter().filter(|(both, _)| both.contains(&n)) {
            own.extend(arcs.iter().map(|a| {
                let Arc { from, to } = of.arcs[*a];
                let [p, q] = [from, to].map(|p| [dot(p, x), dot(p, y)]);
                (*a, p[0] * q[1] - p[1] * q[0] < 0.0)
            }));
        }
        let ends = |(a, back): (usize, bool)| {
            let Arc { from, to } = of.arcs[a];
            if back { [to, from] } else { [from, to] }
        };
        let mut ring = vec![own.pop()?];
        while !own.is_empty() {
            let [_, at] = ends(ring[ring.len() - 1]);
            let next = own.iter().position(|arc| ends(*arc)[0] == at)?;
            ring.push(own.swap_remove(next));
        }
        if ends(ring[0])[0] != ends(ring[ring.len() - 1])[1] {
            return None;
        }
        of.loops.push(ring);
    }
    Some(of)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_direction_belongs_to_the_nearest_arm() {
        let sets: [&[Vec3]; 6] = [
            // Two corners of the last two and the first two become one, which is on the circle between the last two as well.
            &[
                [0.738, 0.674, 0.0],
                [-0.152, -0.988, 0.0],
                [-0.042, -0.638, 0.769],
                [-0.042, -0.638, -0.769],
            ],
            &[[1.0, 0.0, 0.0], [-0.2, 1.0, 0.1]],
            &[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            &[[1.0, 0.0, 0.0], [-0.3, 1.0, 0.0], [0.1, -0.4, 1.0]],
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            &[
                [1.0, 0.1, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.3],
                [0.0, -1.0, 0.0],
                [0.1, 0.0, 1.0],
                [0.0, 0.2, -1.0],
            ],
        ];
        for arms in sets {
            let arms: Vec<Vec3> = arms.iter().map(|arm| unit(*arm)).collect();
            for longest in [-0.17, 0.64] {
                let of = shares(&arms, longest).unwrap();
                let mut times = vec![0; of.arcs.len()];
                for (arm, ring) in arms.iter().zip(&of.loops) {
                    for (a, back) in ring {
                        times[*a] += 1;
                        let (p, q) = (of.arcs[*a].from, of.arcs[*a].to);
                        let turn = dot(cross(p, q), *arm);
                        assert_eq!(turn < 0.0, *back);
                        for t in [0.0, 0.3, 0.5, 1.0] {
                            let at = of.arcs[*a].at(t);
                            let nearest = arms.iter().map(|other| dot(*other, at)).fold(-1.0, f64::max);
                            assert!(dot(*arm, at) > nearest - 0.1, "{arm:?} {at:?}");
                        }
                    }
                }
                assert!(times.iter().all(|n| *n == 2), "{times:?}");
            }
        }
    }
}
