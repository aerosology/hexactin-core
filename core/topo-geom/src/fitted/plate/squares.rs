//! Reads the cells off a map: each unit square of its grid is one.

use super::map::{Map, turned};
use super::triangles::Triangles;
use super::{Numbers2, Point, across, minus, plus, times};

pub struct Squares {
    pub points: Vec<Point>,
    /// Counterclockwise
    pub cells: Vec<[u32; 4]>,
}

/// The shares of the corners of a triangle in `p`
fn shares([a, b, c]: [Point; 3], p: Point) -> [f64; 3] {
    let whole = across(minus(b, a), minus(c, a));
    let v = across(minus(p, a), minus(c, a)) / whole;
    let w = across(minus(b, a), minus(p, a)) / whole;
    [1.0 - v - w, v, w]
}

/// From `from` in triangle `t` straight to `to` in the grid; where that is in the region.
fn walk(mesh: &Triangles, map: &Map, mut t: usize, mut from: Point, mut to: Point) -> Option<Point> {
    const ON: f64 = 1e-7;
    let mut came = 3;
    for _ in 0..mesh.corners.len() {
        let at = map.at[t];
        let shares = shares(at, to);
        if shares.iter().all(|s| *s > -ON) {
            let corners = mesh.at(t);
            return Some((0..3).fold([0.0; 2], |sum, i| plus(sum, times(corners[i], shares[i]))));
        }
        let way = minus(to, from);
        let out = (0..3).filter(|i| *i != came && shares[*i] < 0.0).filter_map(|i| {
            let [a, b] = [at[(i + 1) % 3], at[(i + 2) % 3]];
            let slope = across(way, minus(b, a));
            (slope.abs() > 1e-14).then(|| (across(minus(a, from), minus(b, a)) / slope, i))
        });
        let (_, i) = out.min_by(|a, b| a.0.total_cmp(&b.0))?;
        let (next, j) = mesh.beyond(t, i)?;
        // Both triangles have the corner after `i`; it tells the shift.
        let turns = map.turns[t][i];
        let shift = minus(map.at[next][(j + 2) % 3], turned(turns, at[(i + 1) % 3]));
        [from, to] = [from, to].map(|p| plus(turned(turns, p), shift));
        (t, came) = (next, j);
    }
    None
}

pub fn squares(mesh: &Triangles, map: &Map) -> Option<Squares> {
    let mut numbers = Numbers2::default();
    let mut cells: Vec<[u32; 4]> = vec![];
    for (t, at) in map.at.iter().enumerate() {
        let ends = |d: usize| {
            let [low, high] = [f64::min, f64::max].map(|pick| pick(at[0][d], pick(at[1][d], at[2][d])));
            (low - 0.5).floor() as i64..(high + 0.5).ceil() as i64
        };
        for i in ends(0) {
            for j in ends(1) {
                let middle = [i as f64 + 0.5, j as f64 + 0.5];
                if shares(*at, middle).iter().any(|s| *s < -1e-10) {
                    continue;
                }
                let mut cell = [0; 4];
                for (corner, by) in cell
                    .iter_mut()
                    .zip([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
                {
                    *corner = numbers.of(walk(mesh, map, t, middle, plus(middle, by))?);
                }
                cells.push(cell);
            }
        }
    }
    // A middle on an edge was found from both sides.
    let sorted = |cell: &[u32; 4]| {
        let mut own = *cell;
        own.sort_unstable();
        own
    };
    cells.sort_by_key(sorted);
    cells.dedup_by_key(|c| sorted(c));
    Some(Squares {
        points: numbers.points(),
        cells,
    })
}
