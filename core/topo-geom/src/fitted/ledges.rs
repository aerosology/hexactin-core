//! Ledges about one cell wide: the cubes leave out what lies over them, and a row of its own along the wall beyond fills
//! it again. Cubes would make stairs on both sides of such a face, with nothing between them.

use super::corners;
use crate::vector::{cross, length, sub};
use crate::{Faces, Surface};
use std::collections::BTreeMap;

pub struct Ledge {
    pub face: u32,
    /// Out of the part, along the axis: 1 or -1
    pub way: f64,
    pub at: f64,
    pub width: f64,
    /// The wall that ends in an outer edge at the ledge, with the row, and the one it stands on
    pub outer: u32,
    pub inner: u32,
}

/// Those across the third axis. `widths` are twice the areas by the lengths of the rims.
pub fn ledges(surface: &Surface, faces: &Faces, widths: &[f64], size: f64) -> Vec<Ledge> {
    /// In cells
    const WIDE: [f64; 2] = [0.35, 4.5];
    /// Length by width
    const LONG: f64 = 4.0;
    /// Share of the rim along each of the two walls
    const RIM: f64 = 0.35;
    let mut members: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (t, face) in (0..).zip(&faces.of_triangle) {
        let width = widths[*face as usize];
        if width > WIDE[0] * size && width < WIDE[1] * size && faces.areas[*face as usize] > 0.0 {
            members.entry(*face).or_default().push(t);
        }
    }
    if members.is_empty() {
        return vec![];
    }
    let mut across: BTreeMap<[u32; 2], [u32; 2]> = BTreeMap::new();
    for (t, corners) in (0..).zip(&surface.triangles) {
        for i in 0..3 {
            let (a, b) = (corners[i], corners[(i + 1) % 3]);
            across.entry([a.min(b), a.max(b)]).or_insert([u32::MAX; 2])[usize::from(a > b)] = t;
        }
    }
    let normal = |t: u32| {
        let [a, b, c] = corners(surface, t);
        cross(sub(b, a), sub(c, a))
    };
    let ledge = |(face, triangles): (u32, Vec<u32>)| {
        let way = normal(triangles[0])[2].signum();
        let whole: f64 = triangles.iter().map(|t| length(normal(*t))).sum();
        let along: f64 = triangles.iter().map(|t| normal(*t)[2] * way).sum();
        let width = widths[face as usize];
        if along < (1.0 - 1e-6) * whole || whole / 2.0 < LONG * width * width {
            return None;
        }
        // Lengths of the rim by the face beyond: along outer edges, and along inner ones
        let mut rims: [BTreeMap<u32, f64>; 2] = Default::default();
        let mut rim = 0.0;
        for t in &triangles {
            let own = surface.triangles[*t as usize];
            for i in 0..3 {
                let (a, b) = (own[i], own[(i + 1) % 3]);
                let other = across[&[a.min(b), a.max(b)]][usize::from(a < b)];
                if other == u32::MAX || faces.of_triangle[other as usize] == face {
                    continue;
                }
                let [p, q] = [a, b].map(|p| surface.points[p as usize]);
                let long = length(sub(q, p));
                rim += long;
                let below = corners(surface, other)
                    .iter()
                    .any(|c| (c[2] - p[2]) * way > 1e-6 * size);
                let wall = normal(other);
                if (wall[2] * way).abs() < 0.5 * length(wall) {
                    *rims[usize::from(below)]
                        .entry(faces.of_triangle[other as usize])
                        .or_default() += long;
                }
            }
        }
        let longest = |rim: &BTreeMap<u32, f64>| {
            rim.iter()
                .fold((0, 0.0), |m, (f, l)| if *l > m.1 { (*f, *l) } else { m })
        };
        let [outer, inner] = [0, 1].map(|i| longest(&rims[i]));
        (outer.1 > RIM * rim && inner.1 > RIM * rim && outer.0 != inner.0).then(|| Ledge {
            face,
            way,
            at: corners(surface, triangles[0])[0][2],
            width,
            outer: outer.0,
            inner: inner.0,
        })
    };
    members.into_iter().filter_map(ledge).collect()
}
