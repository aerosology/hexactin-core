//! The surface that the optimization has made, going on beyond the sides of the part: a smooth surface through it has no rim there,
//! and the cut with the part comes afterwards.

use crate::Surface;
use crate::iso::iso_surface_of;
use crate::struts::Triangles;
use crate::vector::{Vec3, add, bounds, dot, length, scale, sub};
use std::collections::BTreeMap;
use std::sync::Mutex;
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};

/// The density goes from 0 to 2 within so many cells on both sides of the surface.
const SOFT: f64 = 2.0;
/// The nearest place to points that come one after the other: from one to the next the distance changes at most as much as the place.
struct Follower<'a> {
    on: &'a Triangles,
    last: Option<(Vec3, f64)>,
}

impl Follower<'_> {
    /// Distance, the way from there and the normal there
    fn nearest(&mut self, p: Vec3) -> (f64, Vec3, Vec3) {
        let limit = self
            .last
            .map_or(f64::INFINITY, |(q, off)| (off + length(sub(p, q))) * (1.0 + 1e-6));
        let found = self
            .on
            .nearest(p, &[], limit)
            .or_else(|| self.on.nearest(p, &[], f64::INFINITY));
        let found = found.unwrap_or((f64::INFINITY, [0.0; 3], [0.0; 3]));
        self.last = Some((p, found.0));
        found
    }
}

/// `result`: closed and cut with `part`. `beyond`: how far the surface goes on. `size`: edge of the cells it is made on
pub fn surface(
    free: &Triangles,
    result: &Triangles,
    part: &Triangles,
    beyond: f64,
    size: f64,
    cx: &Context<'_>,
) -> Result<Surface, JobError> {
    let (min, max) = bounds(part.corners.as_flattened());
    let room = beyond + SOFT * size;
    let middle = scale(add(min, max), 0.5);
    let half = sub(max, min).map(|e| ((0.5 * e + room) / size).ceil());
    let grid = Grid {
        cells: half.map(|n| 2 * n as usize),
        size: [size; 3],
        origin: [0, 1, 2].map(|d| middle[d] - half[d] * size),
    };
    let soft = SOFT * size;
    let inwards = 0.01 * size;
    let nx = grid.cells[0] + 1;
    let row = |j: usize, k: usize, to: &mut [f64]| {
        let [mut to_part, mut to_free, mut to_result] = [part, free, result].map(|on| Follower { on, last: None });
        let mut i = 0;
        while i < nx {
            let at = [i, j, k];
            let p = [0, 1, 2].map(|d| grid.origin[d] + size * at[d] as f64);
            let (to_side, way, normal) = to_part.nearest(p);
            // On a side, nothing tells inside from outside.
            let is_outside = dot(way, normal) > 0.0 || to_side < inwards;
            let (off, same) = if is_outside && to_side >= beyond + soft {
                (soft, to_side - beyond - soft)
            } else {
                // Outside as on the nearest side, seen from a little further in
                let inside = if is_outside {
                    sub(sub(p, way), scale(normal, inwards))
                } else {
                    p
                };
                let (off, ..) = to_free.nearest(inside);
                let (_, way, normal) = to_result.nearest(inside);
                let signed = if dot(way, normal) > 0.0 { off } else { -off };
                if is_outside {
                    // The nearest place inside may move faster than the one outside, so only half as far.
                    let same = (off - soft).min((to_side - beyond).abs() - soft);
                    (signed.max(to_side - beyond), 0.5 * same)
                } else {
                    (signed, (off - soft).min(to_side))
                }
            };
            // So many places on, nothing changes.
            let next = (i + 1 + (same.max(0.0) / size) as usize).min(nx);
            to[i..next].fill((1.0 - off / soft).clamp(0.0, 2.0));
            i = next;
        }
    };
    iso_surface_of(&grid, 1.0, cx, &mut |k, values| {
        let rows: Vec<Mutex<&mut [f64]>> = values.chunks_exact_mut(nx).map(Mutex::new).collect();
        cx.pool.run(rows.len(), 1, &|j| {
            if let Ok(mut to) = rows[j].lock() {
                row(j, k, &mut to);
            }
        });
    })
}

/// Without the crumbs: each shell of triangles that hang together, if it has more than `least` of them
pub fn shells(surface: &Surface) -> Result<Vec<Surface>, JobError> {
    let count = surface.points.len();
    let mut first: Vec<u32> = (0..count as u32).collect();
    fn root(first: &mut [u32], mut at: u32) -> u32 {
        while first[at as usize] != at {
            first[at as usize] = first[first[at as usize] as usize];
            at = first[at as usize];
        }
        at
    }
    for [a, b, c] in &surface.triangles {
        for other in [b, c] {
            let (r, s) = (root(&mut first, *a), root(&mut first, *other));
            first[r.max(s) as usize] = r.min(s);
        }
    }
    let mut shells = BTreeMap::<u32, Surface>::new();
    let mut numbers = try_vec(0u32, count)?;
    for p in 0..count as u32 {
        let shell = shells.entry(root(&mut first, p)).or_default();
        numbers[p as usize] = shell.points.len() as u32;
        shell.points.push(surface.points[p as usize]);
    }
    for t in &surface.triangles {
        if let Some(shell) = shells.get_mut(&root(&mut first, t[0])) {
            shell.triangles.push(t.map(|p| numbers[p as usize]));
        }
    }
    Ok(shells.into_values().collect())
}
