//! Struts that lie within each other without a joint in common, or so close to it that they are hardly two. The frame counts twice what they share, and
//! does not know that the part holds them together there.

use super::frame::{Case, Layout};
use super::shape::turned;
use super::space::Space;
use crate::vector::{Vec3, add, dot, length, scale, sub};

/// Cosine of the least angle at which struts should meet, 20 degrees: at a smaller one they lie within each other for more than three diameters.
const SHARPEST: f64 = 0.94;
/// How long a strut should be at least, in its diameters. Where it still touches a solid zone or a plate does not count.
const SHORTEST: f64 = 1.5;
/// Steps to where a strut comes clear of them, and the least one, in its diameters
const STEPS: usize = 32;
const LEAST_STEP: f64 = 0.01;
/// Between two struts without a joint in common, in diameters of the thinnest one that is allowed
const ROOM: f64 = 0.5;
/// What each such place costs, as a share of the volume of a good design, and how much more if nothing is left of what should be there
const EACH: f64 = 0.02;
const MORE: f64 = 0.1;

/// Two struts that are too close to each other
pub struct Passing {
    pub bars: [usize; 2],
    /// The nearest places along them, from 0 to 1
    pub at: [f64; 2],
}

/// How far two lines are from each other, and the nearest places along them, from 0 to 1
fn apart([a, b]: [Vec3; 2], [c, d]: [Vec3; 2]) -> (f64, [f64; 2]) {
    let (way, other, off) = (sub(b, a), sub(d, c), sub(a, c));
    let (long, far, both) = (dot(way, way), dot(other, other), dot(way, other));
    let share = |x: f64, all: f64| (x / all.max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
    let square = long * far - both * both;
    let mut t = if square > 1e-12 * long * far {
        share(both * dot(other, off) - far * dot(way, off), square)
    } else {
        0.0
    };
    let u = share(both * t + dot(other, off), far);
    t = share(both * u - dot(way, off), long);
    let between = sub(add(off, scale(way, t)), scale(other, u));
    (length(between), [t, u])
}

/// The length of a strut between the places where it comes clear of what stays solid at its ends
fn clear(space: &Space, [from, to]: [Vec3; 2], thick: f64) -> f64 {
    let long = length(sub(to, from));
    let solid = || {
        space
            .solid
            .iter()
            .map(|zone| &**zone)
            .chain(space.plates.iter().map(|plate| &plate.region))
    };
    let mut rest = long;
    for (start, way) in [(from, sub(to, from)), (to, sub(from, to))] {
        let mut along = 0.0;
        for _ in 0..STEPS {
            let p = add(start, scale(way, along / long));
            let touching = 0.5 * thick - solid().map(|region| region.outside(p).0).fold(f64::INFINITY, f64::min);
            if touching <= 0.0 || along >= long {
                break;
            }
            // No distance changes faster than the way there.
            along += touching.max(LEAST_STEP * thick);
        }
        rest -= along;
    }
    rest.max(0.0)
}

/// What of the least is missing, from 0 to 1. `None` if nothing is
fn missing(is: f64, least: f64) -> Option<f64> {
    (is < least).then(|| (1.0 - is / least).min(1.0))
}

/// Calls `found` with how much is missing, and with the two struts where these have no joint in common. `least`: the least diameter
fn each(case: &Case, layout: &Layout, least: f64, mut found: impl FnMut(f64, Option<Passing>)) {
    let place = |j: usize| layout.joints[j];
    let turns = |j: usize, across: usize| (0..3).any(|d| across >> d & 1 == 1 && place(j)[d] != 0.0);
    for (n, (own, thick)) in layout.bars.iter().zip(&layout.diameters).enumerate() {
        let line = own.map(place);
        if let Some(much) = missing(clear(&case.space, line, *thick), SHORTEST * thick) {
            found(much, None);
        }
        for (m, (other, second)) in layout.bars.iter().zip(&layout.diameters).enumerate().take(n + 1) {
            for across in 0..8 {
                let is_image = (0..3).all(|d| {
                    let bit = across & 1 << d;
                    // In a plane a strut is its own image.
                    bit == 0 || case.planes[d] && other.iter().any(|j| turns(*j, bit))
                });
                if !is_image || (m == n && across == 0) {
                    continue;
                }
                let image = other.map(|j| turned(place(j), across));
                let corner = (0..4)
                    .map(|k| [k / 2, k % 2])
                    .find(|[a, b]| own[*a] == other[*b] && !turns(other[*b], across));
                if let Some([a, b]) = corner {
                    let ways = [sub(line[1 - a], line[a]), sub(image[1 - b], image[b])];
                    let cosine = dot(ways[0], ways[1]) / (length(ways[0]) * length(ways[1])).max(f64::MIN_POSITIVE);
                    if let Some(much) = missing(1.0 - cosine, 1.0 - SHARPEST) {
                        found(much, None);
                    }
                    continue;
                }
                let (far, at) = apart(line, image);
                if let Some(much) = missing(far, 0.5 * (thick + second) + ROOM * least) {
                    found(much, (across == 0).then_some(Passing { bars: [n, m], at }));
                }
            }
        }
    }
}

/// What all such places cost, as a share of the volume of a good design
pub fn price(case: &Case, layout: &Layout, least: f64) -> f64 {
    let mut sum = 0.0;
    each(case, layout, least, |much, _| sum += EACH + MORE * much);
    sum
}

/// Those that could have a joint in common instead
pub fn passing(case: &Case, layout: &Layout, least: f64) -> Vec<Passing> {
    let mut all = vec![];
    each(case, layout, least, |_, both| all.extend(both));
    all
}

impl Layout {
    /// With a joint in common where the two are the nearest to each other. `None` if they have different pads there, or if one of them would leave a
    /// plane of symmetry, which is where its mirror image joins it
    pub fn joined(&self, Passing { bars, at }: &Passing, planes: [bool; 3]) -> Option<Self> {
        let mut layout = self.clone();
        let is_in = |j: usize, d: usize| planes[d] && self.joints[j][d] == 0.0;
        let leaves = |from: &[usize], to: usize| (0..3).any(|d| from.iter().all(|j| is_in(*j, d)) && !is_in(to, d));
        // An end that is close to that place becomes the joint.
        let ends = [0, 1].map(|k| {
            let (own, t) = (self.bars[bars[k]], at[k]);
            let long = length(sub(self.joints[own[1]], self.joints[own[0]]));
            let end = own[usize::from(t > 0.5)];
            (t.min(1.0 - t) * long < SHORTEST * self.diameters[bars[k]]).then_some(end)
        });
        let places = [0, 1].map(|k| {
            let [a, b] = self.bars[bars[k]].map(|j| self.joints[j]);
            add(a, scale(sub(b, a), at[k]))
        });
        match ends {
            [None, None] => {
                let mut place = scale(add(places[0], places[1]), 0.5);
                for (d, x) in place.iter_mut().enumerate() {
                    if bars.iter().any(|bar| self.bars[*bar].iter().all(|j| is_in(*j, d))) {
                        *x = 0.0;
                    }
                }
                let joint = layout.divide(bars[0], place);
                let second = layout.divide(bars[1], places[1]);
                layout.replace(second, joint);
            }
            [Some(joint), None] | [None, Some(joint)] => {
                let other = usize::from(ends[0].is_some());
                if leaves(&self.bars[bars[other]], joint) {
                    return None;
                }
                let second = layout.divide(bars[other], places[other]);
                layout.replace(second, joint);
            }
            [Some(a), Some(b)] => match [a, b].map(|j| self.pads[j]) {
                [a_pad, b_pad] if (b_pad.is_none() || a_pad == b_pad) && !leaves(&[b], a) => layout.replace(b, a),
                [a_pad, b_pad] if (a_pad.is_none() || a_pad == b_pad) && !leaves(&[a], b) => layout.replace(a, b),
                _ => return None,
            },
        }
        Some(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::super::region::Region;
    use super::super::search::tests::case;
    use super::*;
    use crate::place::Body;
    use std::sync::Arc;

    fn layout(joints: &[Vec3], bars: &[[usize; 2]]) -> Layout {
        let mut layout = Layout {
            joints: joints.to_vec(),
            pads: vec![None; joints.len()],
            ..Layout::default()
        };
        bars.iter().for_each(|ends| layout.add_bar(*ends, 1.0, true));
        layout
    }

    #[test]
    fn the_nearest_places_of_two_lines() {
        let line = [[0.0; 3], [10.0, 0.0, 0.0]];
        assert_eq!(apart(line, [[4.0, 3.0, -1.0], [4.0, 3.0, 3.0]]), (3.0, [0.4, 0.25]));
        assert_eq!(apart(line, [[13.0, 4.0, 0.0], [13.0, 9.0, 0.0]]), (5.0, [1.0, 0.0]));
        assert_eq!(apart(line, [[2.0, 2.0, 0.0], [7.0, 2.0, 0.0]]).0, 2.0, "side by side");
        assert_eq!(apart(line, [[2.0, 2.0, 0.0]; 2]), (2.0, [0.2, 0.0]), "a point");
    }

    #[test]
    fn struts_cost_something_where_they_are_too_close_also_to_an_image() {
        let joints = [
            [1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [1.0, 5.0, 0.0],
            [10.0, 1.0, 0.0],
            [6.0, 0.9, -4.0],
            [6.0, 0.9, 8.0],
            [0.0, 9.0, 9.0],
            [2.0, 9.0, 0.0],
            [1.0, 9.0, 1.0],
            [6.0, 0.6, -4.0],
            [6.0, 0.6, 8.0],
        ];
        let price = |bars: &[[usize; 2]], planes: [bool; 3]| {
            let of = layout(&joints, bars);
            let mut small = of.clone();
            small.joints.iter_mut().flatten().for_each(|x| *x *= 1e-3);
            small.diameters.iter_mut().for_each(|d| *d *= 1e-3);
            let [a, b] = [(&of, 1.0), (&small, 1e-3)].map(|(of, least)| super::price(&case(planes), of, least));
            assert!((a - b).abs() < 1e-12);
            a
        };
        let none = [false; 3];
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} instead of {b}");
        assert_eq!(price(&[[0, 1], [0, 2]], none), 0.0);
        // At 6 degrees
        let cosine = 9.0 / 82f64.sqrt();
        near(
            price(&[[0, 1], [0, 3]], none),
            EACH + MORE * (1.0 - (1.0 - cosine) / 0.06),
        );
        // 0.9 from each other, where 1.5 is needed
        near(price(&[[0, 1], [4, 5]], none), EACH + MORE * 0.4);
        near(price(&[[2, 8]], none), 0.0);
        near(price(&[[7, 8]], none), EACH + MORE * (1.0 - 2f64.sqrt() / 1.5));
        // Its image is 2 away, and with a joint in the plane it is at 25 degrees.
        assert_eq!(price(&[[0, 2]], [true, false, false]), 0.0);
        assert_eq!(price(&[[6, 7]], [true, false, false]), 0.0);
        assert_eq!(price(&[[4, 5]], [false, true, false]), 0.0);
        near(price(&[[9, 10]], [false, true, false]), EACH + MORE * 0.2);
    }

    #[test]
    fn what_touches_a_solid_zone_is_not_part_of_the_length_of_a_strut() {
        let mut case = case([false; 3]);
        let block = Body::Box {
            min: [-9.0, -9.0, -9.0],
            max: [3.0, 9.0, 0.0],
        };
        case.space.solid.push(Arc::new(Region::Body(block)));
        let clear = |from: Vec3, to: Vec3| super::clear(&case.space, [from, to], 1.0);
        let near = |a: f64, b: f64| assert!((a - b).abs() < 0.03, "{a} instead of {b}");
        near(clear([0.0; 3], [0.0, 0.0, 8.0]), 7.5);
        near(clear([0.0, 0.0, 8.0], [0.0; 3]), 7.5);
        // At 30 degrees to the top
        near(clear([-6.0, 0.0, 0.0], [-6.0 + 75f64.sqrt(), 0.0, 5.0]), 9.0);
        // Along the top until its side
        near(clear([0.0, 0.0, 0.1], [10.0, 0.0, 0.1]), 6.5 + 0.5 - 0.24f64.sqrt());
        assert_eq!(clear([-5.0, 0.0, -2.0], [2.0, 0.0, -1.0]), 0.0);
        near(clear([9.0, 0.0, 0.0], [5.0, 0.0, 0.0]), 4.0);
    }

    #[test]
    fn struts_get_a_joint_where_they_pass_each_other() {
        let joints = [
            [0.0; 3],
            [10.0, 0.0, 0.0],
            [5.0, 0.4, -5.0],
            [5.0, 0.4, 5.0],
            [5.0, 0.4, 0.0],
            [10.5, 0.5, 0.0],
            [10.5, 8.0, 0.0],
        ];
        let joined = |bars: &[[usize; 2]]| {
            let of = layout(&joints, bars);
            let all = passing(&case([false; 3]), &of, 1.0);
            assert_eq!(all.len(), 1);
            of.joined(&all[0], [false; 3]).unwrap()
        };
        let both = joined(&[[0, 1], [2, 3]]);
        assert_eq!((both.bars.len(), both.joints[7]), (4, [5.0, 0.2, 0.0]));
        assert!(both.bars.iter().all(|ends| ends.contains(&7)));
        let end = joined(&[[0, 1], [4, 3]]);
        assert_eq!(
            (end.bars.len(), end.bars.iter().filter(|ends| ends.contains(&4)).count()),
            (3, 3)
        );
        let ends = joined(&[[0, 1], [5, 6]]);
        assert_eq!(ends.bars.len(), 2);
        assert!(ends.bars.iter().all(|ends| ends.contains(&5) || ends.contains(&1)));
        assert!(passing(&case([false; 3]), &both, 1.0).is_empty());

        let mut feet = layout(&joints, &[[0, 1], [5, 6]]);
        let on = |feet: &Layout| feet.joined(&passing(&case([false; 3]), feet, 1.0)[0], [false; 3]);
        (feet.pads[1], feet.pads[5]) = (Some(0), Some(0));
        let count = on(&feet).unwrap().bars.iter().filter(|ends| ends.contains(&5)).count();
        assert!(count == 2 || count == 0);
        feet.pads[5] = Some(1);
        assert!(on(&feet).is_none(), "different pads");
    }

    #[test]
    fn a_strut_in_a_plane_of_symmetry_stays_there() {
        let joints = [
            [0.0; 3],
            [0.0, 10.0, 0.0],
            [0.6, 5.0, -5.0],
            [0.6, 5.0, 5.0],
            [0.6, 5.0, 0.0],
            [0.4, 10.5, 0.0],
            [5.0, 10.5, 0.0],
        ];
        let planes = [true, false, false];
        let joined = |bars: &[[usize; 2]]| {
            let of = layout(&joints, bars);
            let all = passing(&case(planes), &of, 1.0);
            of.joined(all.iter().find(|both| both.bars[0] != both.bars[1]).unwrap(), planes)
        };
        let cross = joined(&[[0, 1], [2, 3]]).unwrap();
        assert_eq!((cross.bars.len(), cross.joints[7]), (4, [0.0, 5.0, 0.0]));
        assert!(joined(&[[0, 1], [4, 3]]).is_none(), "its end is beside the plane");
        for bars in [[[0, 1], [5, 6]], [[5, 6], [0, 1]]] {
            let ends = joined(&bars).unwrap();
            assert!(ends.bars.iter().all(|ends| ends.contains(&1)), "{:?}", ends.bars);
        }
    }
}
