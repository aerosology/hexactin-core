//! How far each place of the surface may move inwards before what it bounds is thinner than allowed.

use super::field::Sheet;
use crate::place::tree::Tree;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::cell::Cell;
use std::sync::Mutex;
use topo_core::job::{Context, JobError, try_vec};

/// How far beside a triangle a line still hits it, as a share of the triangle: between two of them none must slip through.
const BESIDE: f64 = 1e-9;
const AT_ONCE: usize = 256;

/// From `from` along `way` to a triangle, in lengths of `way`
fn hit(from: Vec3, way: Vec3, [a, b, c]: [Vec3; 3]) -> Option<f64> {
    let (ab, ac) = (sub(b, a), sub(c, a));
    let p = cross(way, ac);
    let volume = dot(ab, p);
    if volume == 0.0 {
        return None;
    }
    let to = sub(from, a);
    let u = dot(to, p) / volume;
    let q = cross(to, ab);
    let v = dot(way, q) / volume;
    let is_in = u >= -BESIDE && v >= -BESIDE && u + v <= 1.0 + BESIDE;
    is_in.then(|| dot(ac, q) / volume)
}

/// For each point of the surface, whose triangles are `corners`. `least`: the least thickness that may be left; `reach`: no place moves
/// farther than this. Where both sides of a wall move, each has half of what is left. A place that is thinner already stays.
pub fn inwards(
    sheet: &Sheet<'_>,
    corners: &[[Vec3; 3]],
    least: f64,
    reach: f64,
    cx: &Context<'_>,
) -> Result<Vec<f64>, JobError> {
    let points = sheet.points.len();
    let mut normals = try_vec([0.0; 3], points)?;
    for (t, [a, b, c]) in corners.iter().enumerate().filter(|(t, _)| sheet.is_free[*t]) {
        // By its area: needles have no clear direction.
        let across = cross(sub(*b, *a), sub(*c, *a));
        for p in sheet.triangles[t] {
            normals[p as usize] = add(normals[p as usize], across);
        }
    }
    let tree = Tree::new(corners.len(), &|t| corners[t as usize], cx)?;
    let farthest = least + 2.0 * reach;
    let of = |n: usize| {
        let long = length(normals[n]);
        if long == 0.0 {
            return reach;
        }
        let (from, way) = (sheet.points[n], scale(normals[n], -1.0 / long));
        let nearest = Cell::new((farthest, false));
        tree.along(from, add(from, scale(way, farthest)), BESIDE * farthest, &|t| {
            if !sheet.triangles[t as usize].contains(&(n as u32))
                && let Some(off) = hit(from, way, corners[t as usize])
                && off > 0.0
                && off < nearest.get().0
            {
                nearest.set((off, sheet.is_free[t as usize]));
            }
            false
        });
        let (thick, moves) = nearest.get();
        let room = (thick - least).max(0.0);
        (if moves || thick == farthest { 0.5 * room } else { room }).min(reach)
    };
    let mut all = try_vec(reach, points)?;
    let pieces: Vec<Mutex<&mut [f64]>> = all.chunks_mut(AT_ONCE).map(Mutex::new).collect();
    cx.pool.run(pieces.len(), 1, &|k| {
        if cx.check_cancelled().is_ok()
            && let Ok(mut own) = pieces[k].lock()
        {
            own.iter_mut().enumerate().for_each(|(i, to)| *to = of(k * AT_ONCE + i));
        }
    });
    drop(pieces);
    cx.check_cancelled()?;
    Ok(all)
}
