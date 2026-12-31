//! Makes a closed surface that stays closed in a file, where points too close to tell apart fall together. The twin of
//! `module/src/result-tidy.ts`.

use crate::cut::{Vec3, compact, cross, dot, minus, root};
use std::collections::HashMap;
use std::f64::consts::TAU;
use topo_geom::Surface;

/// Share of the diagonal; points closer than a quarter of it become one. Four times the raster of `weld.rs` in `topo-geom`.
const RASTER: f64 = 4e-6;
/// How far edges in one place are moved apart.
const APART: f64 = 1e-5;

type Triangle = [usize; 3];

fn plus(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn unit(a: Vec3) -> Vec3 {
    let length = dot(a, a).sqrt();
    let by = 1.0 / if length == 0.0 { 1.0 } else { length };
    a.map(|x| x * by)
}

/// For each point the first one in its place, and the diagonal of all.
fn places_of(points: &[Vec3]) -> (Vec<usize>, f64) {
    let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in points {
        for d in 0..3 {
            min[d] = min[d].min(p[d]);
            max[d] = max[d].max(p[d]);
        }
    }
    let extent = minus(max, min);
    let diagonal = dot(extent, extent).sqrt();
    let raster = RASTER * diagonal;
    let mut first: Vec<usize> = (0..points.len()).collect();
    // Close points are separated by at most one of the four rasters along each axis, so in one of them they share a cell.
    for shift in [0.0, 0.25, 0.5, 0.75] {
        let mut cells = HashMap::new();
        for (i, p) in points.iter().enumerate() {
            let cell: [i64; 3] = std::array::from_fn(|d| ((p[d] - min[d]) / raster + shift).floor() as i64);
            let other = *cells.entry(cell).or_insert(i);
            let (a, b) = (root(&mut first, i), root(&mut first, other));
            first[a.max(b)] = a.min(b);
        }
    }
    let places = (0..points.len()).map(|p| root(&mut first, p)).collect();
    (places, diagonal)
}

/// Two triangles in one place that face opposite ways enclose nothing and go.
fn without_folds(corners: impl Iterator<Item = Triangle>) -> Vec<Triangle> {
    let mut numbers = HashMap::new();
    let mut there: Vec<Vec<Triangle>> = vec![];
    for [a, b, c] in corners.filter(|[a, b, c]| a != b && b != c && c != a) {
        let least = a.min(b).min(c);
        let turned = if least == a {
            [a, b, c]
        } else if least == b {
            [b, c, a]
        } else {
            [c, a, b]
        };
        let mut key = turned;
        key.sort_unstable();
        let number = *numbers.entry(key).or_insert(there.len());
        if number == there.len() {
            there.push(vec![]);
        }
        let same = &mut there[number];
        match same.iter().position(|[_, second, _]| *second == turned[2]) {
            Some(opposite) => {
                same.remove(opposite);
            }
            None => same.push(turned),
        }
    }
    there.concat()
}

#[derive(Clone, Copy, PartialEq)]
struct Side {
    triangle: usize,
    from: usize,
    to: usize,
    opposite: usize,
}

fn sides_of([a, b, c]: Triangle, triangle: usize) -> [Side; 3] {
    [[a, b, c], [b, c, a], [c, a, b]].map(|[from, to, opposite]| Side {
        triangle,
        from,
        to,
        opposite,
    })
}

/// By edge, in the order in which the edges were met.
#[derive(Default)]
struct Sides {
    numbers: HashMap<[usize; 2], usize>,
    all: Vec<Vec<Side>>,
}

impl Sides {
    fn new(triangles: &[Triangle]) -> Self {
        let mut sides = Self::default();
        for (t, triangle) in triangles.iter().enumerate() {
            sides.add(*triangle, t);
        }
        sides
    }

    fn on(&self, a: usize, b: usize) -> &[Side] {
        self.numbers.get(&[a.min(b), a.max(b)]).map_or(&[], |n| &self.all[*n])
    }

    fn add(&mut self, triangle: Triangle, t: usize) {
        for side in sides_of(triangle, t) {
            let key = [side.from.min(side.to), side.from.max(side.to)];
            let number = *self.numbers.entry(key).or_insert(self.all.len());
            if number == self.all.len() {
                self.all.push(vec![]);
            }
            self.all[number].push(side);
        }
    }

    fn remove(&mut self, triangle: Triangle, t: usize) {
        for Side { from, to, .. } in sides_of(triangle, t) {
            if let Some(number) = self.numbers.get(&[from.min(to), from.max(to)]) {
                self.all[*number].retain(|side| side.triangle != t);
            }
        }
    }
}

/// The corner on the longest side of a triangle flatter than `least` divides its neighbor there: both become two others,
/// where that makes them less flat.
fn without_needles(points: &[Vec3], mut now: Vec<Triangle>, least: f64) -> Vec<Triangle> {
    let mut sides = Sides::new(&now);
    let squared = |a: usize, b: usize| {
        let between = minus(points[b], points[a]);
        dot(between, between)
    };
    let height = |[a, b, c]: Triangle| {
        let normal = cross(minus(points[b], points[a]), minus(points[c], points[a]));
        (dot(normal, normal) / squared(a, b).max(squared(b, c)).max(squared(c, a))).sqrt()
    };
    let mut flat: Vec<usize> = (0..now.len()).filter(|t| height(now[*t]) < least).collect();
    let mut turns = 10 * flat.len();
    // The flattest triangle of the two becomes less flat each time, so this ends.
    while let Some(t) = flat.pop() {
        let needle = now[t];
        if height(needle) >= least {
            continue;
        }
        let [first, second, third] = sides_of(needle, t);
        let longer = |r: Side, s: Side| {
            if squared(s.from, s.to) > squared(r.from, r.to) {
                s
            } else {
                r
            }
        };
        let long = longer(longer(first, second), third);
        let beside = sides.on(long.from, long.to);
        let Some(other) = beside.iter().find(|side| side.triangle != t).copied() else {
            continue;
        };
        if beside.len() != 2 || !sides.on(long.opposite, other.opposite).is_empty() {
            continue;
        }
        let neighbor = now[other.triangle];
        let one = [long.opposite, long.from, other.opposite];
        let two = [other.opposite, long.to, long.opposite];
        // Two flat ones on one line first change places to reach a neighbor that is not flat.
        if height(one).min(height(two)) <= height(needle) {
            if height(neighbor) >= least || turns == 0 {
                continue;
            }
            turns -= 1;
        }
        sides.remove(needle, t);
        sides.remove(neighbor, other.triangle);
        now[t] = one;
        now[other.triangle] = two;
        sides.add(one, t);
        sides.add(two, other.triangle);
        flat.extend([t, other.triangle]);
    }
    now
}

/// More than two triangles meet where the surface touches itself along an edge. Each two with the part between them get a
/// point of their own there, moved by `distance` into the part. Adds these points to `points`.
fn divided_where_it_touches(points: &mut Vec<Vec3>, triangles: &[Triangle], distance: f64) -> Vec<Triangle> {
    /// Of a side: its direction around the edge, as an angle and as an arrow
    struct Around {
        side: Side,
        at: f64,
        arm: Vec3,
    }
    // By triangle and the corner from which the side runs
    let mut middles = HashMap::new();
    for sides in Sides::new(triangles).all.iter().filter(|sides| sides.len() > 2) {
        // Counterclockwise around the edge. The part lies between a triangle that runs the other way and the next one that
        // runs like the first.
        let first = sides[0];
        let (a, b) = (points[first.from], points[first.to]);
        let along = unit(minus(b, a));
        let arm = |p: usize| {
            let to = minus(points[p], a);
            let up = dot(to, along);
            unit(minus(to, along.map(|x| x * up)))
        };
        let start = arm(first.opposite);
        let beside = cross(along, start);
        let mut around: Vec<Around> = sides
            .iter()
            .map(|side| {
                let arm = arm(side.opposite);
                let angle = dot(arm, beside).atan2(dot(arm, start));
                let at = if *side == first { 0.0 } else { (angle + TAU) % TAU };
                Around { side: *side, at, arm }
            })
            .collect();
        around.sort_by(|s, t| s.at.total_cmp(&t.at));
        let mut is_free: Vec<bool> = around.iter().map(|one| one.side.from == first.from).collect();
        // Each a step further than the last: thin parts may point the same way.
        let mut moved = 0.0;
        for (i, one) in around.iter().enumerate().filter(|(_, one)| one.side.from != first.from) {
            let Some(next) = (i..around.len()).chain(0..i).find(|n| is_free[*n]) else {
                continue;
            };
            is_free[next] = false;
            let other = &around[next];
            // Halves the angle between the two, also beyond half a turn.
            let half = ((other.at - one.at + TAU) % TAU) / 2.0;
            let (cos, sin) = (half.cos(), half.sin());
            let inside = plus(one.arm.map(|x| x * cos), cross(along, one.arm).map(|x| x * sin));
            moved += distance;
            let middle = plus(plus(a, b).map(|x| x * 0.5), inside.map(|x| x * moved));
            for side in [one.side, other.side] {
                middles.insert((side.triangle, side.from), points.len());
            }
            points.push(middle);
        }
    }

    let mut all = vec![];
    for (t, triangle) in triangles.iter().enumerate() {
        let mut outline = vec![];
        let mut start = None;
        for p in triangle {
            outline.push(*p);
            if let Some(middle) = middles.get(&(t, *p)) {
                start.get_or_insert(outline.len());
                outline.push(*middle);
            }
        }
        let Some(start) = start else {
            all.push(*triangle);
            continue;
        };
        outline.rotate_left(start);
        all.extend(outline[1..].windows(2).map(|pair| [outline[0], pair[0], pair[1]]));
    }
    all
}

/// The chosen triangles, still closed: every edge has two triangles, no two points share a place, few are flat. Empty when
/// they enclose nothing.
pub fn tidy(surface: &Surface, chosen: impl Iterator<Item = usize>) -> Surface {
    let mut numbers = HashMap::new();
    let mut points: Vec<Vec3> = vec![];
    let mut number = |p: u32| {
        *numbers.entry(p).or_insert_with(|| {
            points.push(surface.points[p as usize]);
            points.len() - 1
        })
    };
    let corners: Vec<Triangle> = chosen.map(|t| surface.triangles[t].map(&mut number)).collect();
    let (places, diagonal) = places_of(&points);
    let joined = without_folds(corners.into_iter().map(|triangle| triangle.map(|p| places[p])));
    let even = without_needles(&points, joined, RASTER / 4.0 * diagonal);
    let triangles = divided_where_it_touches(&mut points, &even, APART * diagonal);
    compact(&points, &triangles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cut::bodies_of;

    /// Of length 1, on counterclockwise triangles, each with its own points.
    fn prisms(bases: &[[[f64; 2]; 3]]) -> Surface {
        let sides = [
            [0, 2, 1],
            [3, 4, 5],
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [2, 0, 3],
            [2, 3, 5],
        ];
        let points = bases
            .iter()
            .flat_map(|base| [0.0, 1.0].into_iter().flat_map(|z| base.map(|[x, y]| [x, y, z])));
        let triangles = (0..bases.len() as u32).flat_map(|b| sides.map(|t| t.map(|p| 6 * b + p)));
        Surface {
            points: points.collect(),
            triangles: triangles.collect(),
        }
    }

    fn all(surface: &Surface) -> Surface {
        tidy(surface, 0..surface.triangles.len())
    }

    fn triangles_per_edge(surface: &Surface) -> Vec<usize> {
        let triangles: Vec<Triangle> = surface.triangles.iter().map(|t| t.map(|p| p as usize)).collect();
        let mut counts: Vec<usize> = Sides::new(&triangles).all.iter().map(Vec::len).collect();
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    fn volume(surface: &Surface) -> f64 {
        bodies_of(surface).iter().map(|b| b.volume).sum()
    }

    #[test]
    fn bodies_that_touch_along_an_edge_come_apart() {
        let two: &[[[f64; 2]; 3]] = &[[[0., 0.], [1., 0.], [0., 1.]], [[0., 0.], [-1., 0.], [0., -1.]]];
        let three: &[[[f64; 2]; 3]] = &[
            [[0., 0.], [1., 0.], [1., 0.5]],
            [[0., 0.], [0., 1.], [-1., 1.]],
            [[0., 0.], [-1., -1.], [0., -1.]],
        ];
        for bases in [two, three] {
            let touching = prisms(bases);
            let apart = all(&touching);
            assert_eq!(triangles_per_edge(&apart), [2]);
            // Every body loses a little there and reaches into no other.
            let share = volume(&apart) / volume(&touching);
            assert!(share < 1.0 && share > 0.999, "{share}");
        }
    }

    #[test]
    fn needles_and_folds_go() {
        let mut solid = prisms(&[[[0., 0.], [1., 0.], [0., 1.]]]);
        let clean = all(&solid);
        solid.triangles.extend([[0, 1, 5], [5, 1, 0]]);
        assert_eq!(all(&solid), clean);
        // A point on an edge between two sides gives the side there a triangle on one line.
        solid.triangles.truncate(8);
        solid.points.push([0.5, 0.0, 0.0]);
        solid.triangles.splice(..1, [[0, 2, 6], [6, 2, 1], [0, 6, 1]]);
        let even = all(&solid);
        assert_eq!(triangles_per_edge(&even), [2]);
        let least = even.triangles.iter().map(|t| {
            let [a, b, c] = t.map(|p| even.points[p as usize]);
            let across = cross(minus(b, a), minus(c, a));
            dot(across, across).sqrt()
        });
        assert!(least.fold(f64::INFINITY, f64::min) > 0.1);
    }

    #[test]
    fn nothing_enclosed_is_empty() {
        let flat = Surface {
            points: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1e-9, 1e-9]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        };
        assert!(all(&flat).triangles.is_empty());
    }
}
