use super::shape::Shape;
use super::tree::{MARGIN, Tree};
use crate::Surface;
use crate::memory::{push, room_for};
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use crate::weld::{join, root};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};
use topo_core::pool::Parts;

/// Cells that a wall needs to bend like the real one.
const ENOUGH: f64 = 3.0;
/// Tolerates the rounding of the file.
const BELOW: f64 = ENOUGH * (1.0 - 1e-5);
/// The flat triangles of a round wall make its thickness vary from one to the next. Up to here a triangle belongs to the
/// thin place it is connected to, so that a wall of about three cells is not marked in patches.
const NEARLY: f64 = ENOUGH * 1.05;

/// The triangles behind which the part is thinner than three cells, by their number in the surface.
///
/// Lines go straight into the part, from places at most three cells apart on every triangle.
pub fn thin(surface: &Surface, shape: &Shape, grid: &Grid, cx: &Context<'_>) -> Result<Vec<u32>, JobError> {
    let count = shape.triangles.len();
    let corners = |t: u32| shape.in_grid(grid, t);
    let tree = Tree::new(count, &corners, cx)?;
    let is_thinner = |t: u32, depth: f64| {
        let own = corners(t);
        let normal = cross(sub(own[1], own[0]), sub(own[2], own[0]));
        let size = length(normal);
        if size == 0.0 {
            return false;
        }
        let inward = scale(normal, -1.0 / size);
        places(own, ENOUGH).any(|from| {
            tree.along(from, add(from, scale(inward, depth)), MARGIN, &|other| {
                other != t && leaves(corners(other), from, inward, depth)
            })
        })
    };
    // Whether a triangle is nearly thin, and whether it is thin.
    let mut flags = try_vec((false, false), count)?;
    let parts = Parts::new(&mut flags);
    cx.pool.run(count, 64, &|t| {
        if cx.check_cancelled().is_ok() {
            let nearly = is_thinner(t as u32, NEARLY);
            // SAFETY: every triangle has its own flags.
            unsafe { parts.part(t, 1)[0] = (nearly, nearly && is_thinner(t as u32, BELOW)) };
        }
    });
    cx.check_cancelled()?;
    let mut nearly = room_for(count)?;
    nearly.extend(
        shape
            .ids
            .iter()
            .zip(&flags)
            .filter(|(_, f)| f.0)
            .map(|(id, f)| (*id, f.1)),
    );
    nearly.sort_unstable();
    connected(surface, &nearly)
}

/// Those of `triangles`, given with whether they are thin, that are thin or connected to a thin one through others of them.
fn connected(surface: &Surface, triangles: &[(u32, bool)]) -> Result<Vec<u32>, JobError> {
    let mut sides = room_for(3 * triangles.len())?;
    for (i, (t, _)) in triangles.iter().enumerate() {
        let [a, b, c] = surface.triangles[*t as usize];
        sides.extend([(a, b), (b, c), (c, a)].map(|(p, q)| (p.min(q), p.max(q), i as u32)));
    }
    sides.sort_unstable();
    // Each triangle points to one of its group with a smaller number, the first one to itself.
    let mut group = room_for(triangles.len())?;
    group.extend(0..triangles.len() as u32);
    for pair in sides.windows(2).filter(|s| (s[0].0, s[0].1) == (s[1].0, s[1].1)) {
        join(&mut group, pair[0].2, pair[1].2);
    }
    let mut is_thin = try_vec(false, triangles.len())?;
    for (i, (_, thin)) in triangles.iter().enumerate() {
        is_thin[root(&mut group, i as u32) as usize] |= *thin;
    }
    let mut found = Vec::new();
    for (i, (t, _)) in triangles.iter().enumerate() {
        if is_thin[root(&mut group, i as u32) as usize] {
            push(&mut found, *t)?;
        }
    }
    Ok(found)
}

/// Places inside a triangle, at most about `apart` from each other, in rows along its longest side.
fn places([a, b, c]: [Vec3; 3], apart: f64) -> impl Iterator<Item = Vec3> {
    let long = |[a, b, _]: &[Vec3; 3]| length(sub(*b, *a));
    let turned = [[a, b, c], [b, c, a], [c, a, b]];
    let [a, b, c] = turned
        .into_iter()
        .reduce(|x, y| if long(&y) > long(&x) { y } else { x })
        .unwrap_or([a, b, c]);
    let base = length(sub(b, a));
    let height = length(cross(sub(b, a), sub(c, a))) / base;
    let rows = (height / apart).ceil().max(1.0);
    (0..rows as usize).flat_map(move |row| {
        // With a single row and place this is the center of the triangle.
        let up = (row as f64 + if row as f64 + 1.0 == rows { 1.0 / 3.0 } else { 0.5 }) / rows;
        let (left, right) = (add(a, scale(sub(c, a), up)), add(b, scale(sub(c, b), up)));
        let places = (base * (1.0 - up) / apart).ceil().max(1.0);
        (0..places as usize).map(move |i| add(left, scale(sub(right, left), (i as f64 + 0.5) / places)))
    })
}

/// Whether a line of length `depth` leaves the part through a triangle.
fn leaves([a, b, c]: [Vec3; 3], from: Vec3, along: Vec3, depth: f64) -> bool {
    let (ab, ac) = (sub(b, a), sub(c, a));
    let normal = cross(ab, ac);
    let speed = dot(normal, along);
    if speed <= 0.0 {
        return false;
    }
    let far = dot(normal, sub(a, from)) / speed;
    if far <= 0.0 || far >= depth {
        return false;
    }
    let p = sub(add(from, scale(along, far)), a);
    let size = dot(normal, normal);
    // A line through an edge counts for both triangles there: none must slip through.
    let (u, v) = (dot(normal, cross(p, ac)) / size, dot(normal, cross(ab, p)) / size);
    u >= -1e-9 && v >= -1e-9 && u + v <= 1.0 + 1e-9
}
