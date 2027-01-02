//! A part made of struts for a CAD file: its straight round bars, of which the file can have true cylinders, and few triangles for the rest.

use crate::Surface;
use crate::fewer::fewer;
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::collections::HashMap;
use topo_core::job::{Context, JobError};

// All in diameters of the strut
/// How far the surface may be from a bar. Its points are nearer to a round one, see `CELLS` in `solid.rs`.
const OFF: f64 = 0.02;
/// What lies within this distance from the axis must be the bar.
const NEAR: f64 = 1.5;
/// Between the last place that is not round and the cut, and between the cut and the end of the bar
const MARGIN: f64 = 0.2;
/// Length of the shortest bar
const SHORT: f64 = 1.0;

pub struct Strut {
    pub ends: [Vec3; 2],
    pub diameter: f64,
}

/// Flat pieces between two circles, in the order around the axis that is counterclockwise as seen from the second circle. Each has two
/// triangles: a point on the first circle, the next one and the one above that; then the first again, that one and the one before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    pub first_triangle: u32,
    pub sides: u32,
}

/// How many sides a bar may have
const SIDES: [usize; 8] = [12, 16, 24, 32, 48, 64, 96, 128];

/// Cosine and sine of even steps around a circle, from 0 on. Only with roots, which are the same everywhere.
fn circle(sides: usize) -> Vec<[f64; 2]> {
    let (mut count, mut step) = if sides.is_multiple_of(3) {
        (6, [0.5, 0.75f64.sqrt()])
    } else {
        (4, [0.0, 1.0])
    };
    while count < sides {
        step = [(0.5 * (1.0 + step[0])).sqrt(), (0.5 * (1.0 - step[0])).sqrt()];
        count *= 2;
    }
    let mut all = vec![[1.0, 0.0]];
    while all.len() < count {
        let [c, s] = all[all.len() - 1];
        all.push([c * step[0] - s * step[1], s * step[0] + c * step[1]]);
    }
    all
}

/// Grows with the angle, from 0 to 4 for a whole turn.
fn turn([x, y]: [f64; 2]) -> f64 {
    let part = y / (x.abs() + y.abs());
    match (x < 0.0, y < 0.0) {
        (true, _) => 2.0 - part,
        (false, true) => 4.0 + part,
        (false, false) => part,
    }
}

struct Axis {
    from: Vec3,
    way: Vec3,
    across: [Vec3; 2],
}

impl Axis {
    fn of(strut: &Strut) -> Self {
        let way = sub(strut.ends[1], strut.ends[0]);
        let way = scale(way, 1.0 / length(way));
        let mut least = [0.0; 3];
        let steepest = |d: &usize, e: &usize| way[*d].abs().total_cmp(&way[*e].abs());
        least[(0..3).min_by(steepest).unwrap_or(0)] = 1.0;
        let side = cross(way, least);
        let side = scale(side, 1.0 / length(side));
        Self {
            from: strut.ends[0],
            way,
            across: [side, cross(way, side)],
        }
    }

    /// Along it, and across it
    fn place(&self, p: Vec3) -> (f64, [f64; 2]) {
        let off = sub(p, self.from);
        (dot(off, self.way), self.across.map(|side| dot(off, side)))
    }

    fn point(&self, along: f64, [x, y]: [f64; 2]) -> Vec3 {
        let beside = add(scale(self.across[0], x), scale(self.across[1], y));
        add(self.from, add(scale(self.way, along), beside))
    }
}

/// The surface without a bar, which has an open border at each end of it
struct Cut {
    surface: Surface,
    /// Side by side
    rings: [Vec<u32>; 2],
}

/// The longest stretch of a strut with nothing but the bar around its axis
fn stretch(places: &[(f64, [f64; 2])], long: f64, diameter: f64) -> Option<[f64; 2]> {
    let is_other = |[x, y]: [f64; 2]| {
        let off = (x * x + y * y).sqrt();
        off < NEAR * diameter && (off - 0.5 * diameter).abs() > OFF * diameter
    };
    let others = places
        .iter()
        .filter(|(t, across)| (0.0..long).contains(t) && is_other(*across));
    let mut others: Vec<f64> = others.map(|(t, _)| *t).chain([0.0, long]).collect();
    others.sort_unstable_by(f64::total_cmp);
    let [from, to] = others
        .array_windows()
        .max_by(|[a, b], [c, d]| (b - a).total_cmp(&(d - c)))?;
    let mut ends = [from + MARGIN * diameter, to - MARGIN * diameter];
    if ends[1] - ends[0] < (SHORT + 2.0 * MARGIN) * diameter {
        return None;
    }
    // No point lies in a cut.
    for (end, by) in ends.iter_mut().zip([1e-3, -1e-3]) {
        while places.iter().any(|(t, _)| (t - *end).abs() < 1e-5 * diameter) {
            *end += by * diameter;
        }
    }
    Some(ends)
}

/// None where the strut has no stretch that is long and round enough.
fn cut(surface: &Surface, strut: &Strut, circle: &[[f64; 2]]) -> Option<Cut> {
    let diameter = strut.diameter;
    let axis = Axis::of(strut);
    let places: Vec<(f64, [f64; 2])> = surface.points.iter().map(|p| axis.place(*p)).collect();
    let ends = stretch(&places, length(sub(strut.ends[1], strut.ends[0])), diameter)?;
    let is_near = |p: &u32| {
        let [x, y] = places[*p as usize].1;
        x * x + y * y < (NEAR * diameter) * (NEAR * diameter)
    };
    let mut points = surface.points.clone();
    let mut triangles = vec![];
    let mut between: [HashMap<[u32; 2], u32>; 2] = Default::default();
    // The next point around each cut
    let mut next: [HashMap<u32, u32>; 2] = Default::default();
    for corners in &surface.triangles {
        let along = corners.map(|p| places[p as usize].0);
        let beyond = [along.map(|t| t < ends[0]), along.map(|t| t > ends[1])];
        if beyond.contains(&[true; 3]) || !corners.iter().all(is_near) {
            triangles.push(*corners);
            continue;
        }
        for (e, beyond) in beyond.iter().enumerate() {
            let count = beyond.iter().filter(|is| **is).count();
            if count == 0 {
                continue;
            }
            let mut on_edge = |p: u32, q: u32| {
                *between[e].entry([p.min(q), p.max(q)]).or_insert_with(|| {
                    let [p, q] = [p.min(q) as usize, p.max(q) as usize];
                    let share = (ends[e] - places[p].0) / (places[q].0 - places[p].0);
                    points.push(add(points[p], scale(sub(points[q], points[p]), share)));
                    points.len() as u32 - 1
                })
            };
            let alone = (0..3).find(|i| beyond[*i] == (count == 1))?;
            let [p, q, r] = [0, 1, 2].map(|i| corners[(alone + i) % 3]);
            let (to_q, to_r) = (on_edge(p, q), on_edge(p, r));
            if count == 1 {
                triangles.push([p, to_q, to_r]);
                next[e].insert(to_q, to_r);
            } else {
                triangles.extend([[to_q, q, r], [to_q, r, to_r]]);
                next[e].insert(to_r, to_q);
            }
        }
    }
    let mut rings: [Vec<u32>; 2] = Default::default();
    for e in 0..2 {
        let border = border(&next[e], &|p| turn(axis.place(points[p as usize]).1))?;
        let along = ends[e] + [MARGIN, -MARGIN][e] * diameter;
        let first = points.len() as u32;
        points.extend(
            circle
                .iter()
                .map(|at| axis.point(along, at.map(|x| 0.5 * diameter * x))),
        );
        rings[e] = (first..points.len() as u32).collect();
        let ring: Vec<(f64, u32)> = circle
            .iter()
            .map(|at| turn(*at))
            .zip(rings[e].iter().copied())
            .collect();
        let strip = strip(&border, &ring);
        triangles.extend(
            strip
                .iter()
                .map(|[p, q, r]| if e == 0 { [*p, *q, *r] } else { [*p, *r, *q] }),
        );
    }
    Some(Cut {
        surface: Surface { points, triangles },
        rings,
    })
}

/// The points around a cut with their angles, which grow. None if it is not a single loop around the axis.
fn border(next: &HashMap<u32, u32>, angle: &dyn Fn(u32) -> f64) -> Option<Vec<(f64, u32)>> {
    let first = *next.keys().min()?;
    let mut all = vec![(angle(first), first)];
    let mut at = first;
    while let Some(p) = next.get(&at).filter(|p| **p != first) {
        all.push((angle(*p), *p));
        at = *p;
        if all.len() > next.len() {
            return None;
        }
    }
    let falls = |all: &[(f64, u32)]| all.array_windows().filter(|[p, q]| q.0 <= p.0).count();
    if falls(&all) > 1 {
        all.reverse();
    }
    let least = (0..all.len()).min_by(|i, j| all[*i].0.total_cmp(&all[*j].0))?;
    all.rotate_left(least);
    (all.len() == next.len() && falls(&all) == 0).then_some(all)
}

/// Triangles between two loops side by side, by the angles of their points; counterclockwise as seen from outside if `b` is farther along the axis.
fn strip(a: &[(f64, u32)], b: &[(f64, u32)]) -> Vec<[u32; 3]> {
    // Once around, and the first one again
    let at = |all: &[(f64, u32)], i: usize| {
        let (angle, p) = all[i % all.len()];
        if i <= all.len() {
            (angle + if i == all.len() { 4.0 } else { 0.0 }, p)
        } else {
            (f64::INFINITY, p)
        }
    };
    let (mut i, mut j) = (0, 0);
    let mut triangles = vec![];
    while i < a.len() || j < b.len() {
        let (p, q) = (at(a, i).1, at(b, j).1);
        if at(a, i + 1).0 <= at(b, j + 1).0 {
            i += 1;
            triangles.push([p, at(a, i).1, q]);
        } else {
            j += 1;
            triangles.push([p, at(b, j).1, q]);
        }
    }
    triangles
}

/// `surface` is that of `Design::solid`, nothing of which moves by more than `deviation`. The bars are at the end, with the exact diameter of their
/// strut.
pub fn with_bars(
    surface: &Surface,
    struts: &[Strut],
    deviation: f64,
    cx: &Context<'_>,
) -> Result<(Surface, Vec<Bar>), JobError> {
    if !(deviation > 0.0 && deviation.is_finite()) {
        return bad("the deviation has to be above zero");
    }
    if struts.is_empty() {
        return bad("there are no struts");
    }
    if surface
        .triangles
        .as_flattened()
        .iter()
        .any(|p| *p as usize >= surface.points.len())
    {
        return bad("a triangle has a corner that is not there");
    }
    let mut open = surface.clone();
    let mut rings = vec![];
    for strut in struts {
        cx.check_cancelled()?;
        let radius = 0.5 * strut.diameter;
        if !(radius > 0.0 && radius.is_finite() && length(sub(strut.ends[1], strut.ends[0])) > 0.0) {
            return bad("a strut has no thickness or no length");
        }
        // The middle of a flat side lies within the circle.
        let sides = SIDES
            .iter()
            .find(|n| radius * (1.0 - circle(2 * **n)[1][0]) <= deviation);
        if let Some(cut) = cut(&open, strut, &circle(*sides.unwrap_or(&128))) {
            open = cut.surface;
            rings.push(cut.rings);
        }
    }
    let mut fixed = vec![false; open.points.len()];
    for p in rings.as_flattened().iter().flatten() {
        fixed[*p as usize] = true;
    }
    let (mut all, numbers) = fewer(&open, &fixed, deviation, cx)?;
    let mut bars = vec![];
    for [low, high] in &rings {
        bars.push(Bar {
            first_triangle: all.triangles.len() as u32,
            sides: low.len() as u32,
        });
        for i in 0..low.len() {
            let j = (i + 1) % low.len();
            for corners in [[low[i], low[j], high[j]], [low[i], high[j], high[i]]] {
                let corners = corners.map(|p| numbers[p as usize]);
                let [Some(p), Some(q), Some(r)] = corners else {
                    return bad("the surface is not that of these struts");
                };
                all.triangles.push([p, q, r]);
            }
        }
    }
    Ok((all, bars))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fewer::distance;
    use crate::iso::iso_surface_of;
    use crate::surface::{measure, sides_by_edge};
    use topo_core::discretization::Grid;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    /// Three struts of diameter 1 from the origin, and a ball around the middle of the first
    struct Joint {
        scale: f64,
        cells: f64,
        ball: f64,
    }

    const PLAIN: Joint = Joint {
        scale: 1.0,
        cells: 5.0,
        ball: 0.0,
    };
    const ENDS: [Vec3; 3] = [[6.0, 0.5, 0.2], [-3.1, 5.0, 0.4], [-2.0, -3.3, 4.1]];

    impl Joint {
        fn distance(&self, p: Vec3) -> f64 {
            let rods = ENDS.iter().map(|end| {
                let at = (dot(p, *end) / dot(*end, *end)).clamp(0.0, 1.0);
                length(sub(p, scale(*end, at))) - 0.5
            });
            // Smooth where they meet, as in `solid.rs`
            let sum: f64 = rods.map(|off| topo_core::math::exp(-off / 0.1)).sum();
            let ball = length(sub(p, scale(ENDS[0], 0.5))) - self.ball;
            (-0.1 * topo_core::math::ln(sum.max(f64::MIN_POSITIVE))).min(if self.ball > 0.0 {
                ball
            } else {
                f64::INFINITY
            })
        }

        fn surface(&self, cx: &Context<'_>) -> Surface {
            let size = 1.0 / self.cells;
            let grid = Grid {
                cells: [14.0, 14.0, 12.0].map(|l| (l / size) as usize),
                size: [size; 3],
                origin: [-7.0, -7.0, -6.0],
            };
            let [nx, ny, _] = grid.cells.map(|c| c + 1);
            let mut surface = iso_surface_of(&grid, 1.0, cx, &mut |k, values| {
                for (n, to) in values.iter_mut().enumerate() {
                    let at = [n % nx, n / nx % ny, k];
                    let p = [0, 1, 2].map(|d| grid.origin[d] + size * at[d] as f64);
                    *to = (1.0 - 0.5 * self.distance(p) / size).clamp(0.0, 2.0);
                }
            })
            .unwrap();
            surface.points.iter_mut().for_each(|p| *p = scale(*p, self.scale));
            surface
        }

        fn made(&self, deviation: f64) -> (Surface, Surface, Vec<Bar>) {
            let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
            let cx = Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            };
            let before = self.surface(&cx);
            let strut = |end: &Vec3| Strut {
                ends: [[0.0; 3], scale(*end, self.scale)],
                diameter: self.scale,
            };
            let struts: Vec<Strut> = ENDS.iter().map(strut).collect();
            let (after, bars) = with_bars(&before, &struts, deviation * self.scale, &cx).unwrap();
            (before, after, bars)
        }
    }

    #[test]
    fn a_joint_keeps_its_shape_with_a_tenth_of_the_triangles() {
        let (before, after, bars) = PLAIN.made(0.03);
        assert_eq!(bars.len(), 3);
        assert!(
            after.triangles.len() * 10 < before.triangles.len(),
            "{}",
            after.triangles.len()
        );
        let sides = sides_by_edge(&after.triangles).unwrap();
        assert!(sides.chunks(2).all(|pair| pair.len() == 2 && pair[0].0 == pair[1].0));
        let volume = |surface: &Surface| measure(surface).1;
        assert!(
            (volume(&after) / volume(&before) - 1.0).abs() < 0.03,
            "{} {}",
            volume(&after),
            volume(&before)
        );
        for corners in &after.triangles {
            let [a, b, c] = corners.map(|p| after.points[p as usize]);
            for p in [a, b, c, scale(add(add(a, b), c), 1.0 / 3.0)] {
                // The cells of the surface add their own error.
                assert!(PLAIN.distance(p).abs() < 0.06, "{p:?}: {}", PLAIN.distance(p));
            }
        }
        // Without those of the bars, which are exact
        let joint = &after.triangles[..bars[0].first_triangle as usize];
        let on_bar = after.triangles[bars[0].first_triangle as usize..].as_flattened();
        for p in joint.as_flattened().iter().filter(|p| !on_bar.contains(p)) {
            let p = after.points[*p as usize];
            let to = |corners: &[u32; 3]| distance(p, corners.map(|q| before.points[q as usize]));
            let off = before.triangles.iter().map(to).fold(f64::INFINITY, f64::min);
            assert!(off <= 0.03 * (1.0 + 1e-9), "{p:?}: {off}");
        }
    }

    #[test]
    fn a_bar_lies_on_the_circles_of_its_strut() {
        let (_, after, bars) = PLAIN.made(0.03);
        for (bar, end) in bars.iter().zip(ENDS) {
            assert_eq!(bar.sides, 12);
            let first = bar.first_triangle as usize;
            let way = scale(end, 1.0 / length(end));
            for corners in &after.triangles[first..first + 2 * bar.sides as usize] {
                for p in corners.map(|p| after.points[p as usize]) {
                    assert!((length(sub(p, scale(way, dot(p, way)))) - 0.5).abs() < 1e-12);
                }
            }
            let [a, b, c] = after.triangles[first].map(|p| after.points[p as usize]);
            assert!(length(cross(sub(c, b), way)) < 1e-12 && dot(sub(c, b), way) > 1.0);
            assert!(dot(cross(sub(b, a), sub(c, a)), sub(a, scale(way, dot(a, way)))) > 0.0);
        }
    }

    #[test]
    fn neither_units_nor_finer_cells_change_what_is_found() {
        let (_, after, bars) = PLAIN.made(0.03);
        for scale in [1.0 / 1024.0, 4096.0] {
            let (_, scaled, same) = Joint { scale, ..PLAIN }.made(0.03);
            assert_eq!((scaled.triangles, same), (after.triangles.clone(), bars.clone()));
        }
        let (before, finer, same) = Joint { cells: 10.0, ..PLAIN }.made(0.03);
        assert_eq!(same.len(), bars.len());
        assert!(before.triangles.len() > 15 * finer.triangles.len());
        let share = finer.triangles.len() as f64 / after.triangles.len() as f64;
        assert!((share - 1.0).abs() < 0.2, "{share}");
    }

    #[test]
    fn a_bar_ends_where_its_strut_is_no_longer_round() {
        let (_, after, bars) = Joint { ball: 1.0, ..PLAIN }.made(0.03);
        let first = after.triangles[bars[0].first_triangle as usize];
        let along = first.map(|p| length(after.points[p as usize]));
        // The ball reaches from 2 to 4 on this strut of length 6.
        let is_beside = along.iter().all(|t| *t < 2.2) || along.iter().all(|t| *t > 3.8);
        assert!(bars.len() == 3 && is_beside, "{along:?}");
        let (_, _, bars) = Joint { ball: 2.4, ..PLAIN }.made(0.03);
        assert_eq!(bars.len(), 2);
    }
}
