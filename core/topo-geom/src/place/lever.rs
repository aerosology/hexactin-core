//! A force that acts beside the faces that take it.

use crate::memory::room_for;
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, dot, scale, sub};
use topo_core::job::JobError;

/// Nodes closer to one line than this share of their distance from each other cannot take a moment about it.
const IN_LINE: f64 = 1e-6;

/// Adds what a `weight` at `r` from the center resists a turn with.
pub(crate) fn add_inertia(inertia: &mut [Vec3; 3], r: Vec3, weight: f64) {
    let square = dot(r, r);
    for (a, row) in inertia.iter_mut().enumerate() {
        for (b, entry) in row.iter_mut().enumerate() {
            *entry += weight * (if a == b { square } else { 0.0 } - r[a] * r[b]);
        }
    }
}

/// About each axis, where `inertia` is the moment that a turn of 1 about each needs.
pub(crate) fn turn_under(inertia: [Vec3; 3], moment: Vec3, place: &str) -> Result<Vec3, JobError> {
    let [x, y, z] = inertia;
    let inverse = [cross(y, z), cross(z, x), cross(x, y)];
    let whole = dot(x, inverse[0]);
    let size = x[0] + y[1] + z[2];
    if whole.partial_cmp(&(IN_LINE * IN_LINE * size * size * size)) != Some(std::cmp::Ordering::Greater) {
        return bad(format!(
            "{place}: its faces are too narrow to take the moment of a force beside them"
        ));
    }
    // The matrix is symmetric, and so is its inverse.
    Ok(inverse.map(|row| dot(row, moment) / whole))
}

/// What the moment of a `force` at a place puts on each node, beside its share of the force itself. `weights` add up to 1.
///
/// Of all nodal forces with the same sum and moment these have the least squares, each divided by the weight of its node.
/// So they leave the faces free to deform, and the work they do is that of the force on the rigid movement that fits the
/// nodes best.
pub fn turning(
    weights: &[(u32, f64)],
    place_of: impl Fn(u32) -> Vec3,
    force: Vec3,
    at: Vec3,
    place: &str,
) -> Result<Vec<Vec3>, JobError> {
    let center = weights.iter().fold([0.0; 3], |sum, (node, weight)| {
        add(sum, scale(place_of(*node), *weight))
    });
    let arm = |node: u32| sub(place_of(node), center);
    // The moment that a turn of 1 about each axis would put on the nodes
    let mut inertia = [[0.0; 3]; 3];
    for (node, weight) in weights {
        add_inertia(&mut inertia, arm(*node), *weight);
    }
    let turn = turn_under(inertia, cross(sub(at, center), force), place)?;
    let mut all = room_for(weights.len())?;
    all.extend(
        weights
            .iter()
            .map(|(node, weight)| scale(cross(turn, arm(*node)), *weight)),
    );
    Ok(all)
}
