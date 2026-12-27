//! A round spot on the faces of a condition.

use super::Pieces;
use super::bolt::{APOTHEM, SIDES, TURN, cut, fan};
use super::shape::Shape;
use super::zone::ROUNDING;
use crate::memory::push;
use crate::vector::{Vec3, cross, dot, length, scale, sub};
use topo_core::job::JobError;

/// What lies at most `radius` away from `center`: a circle on a flat face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub center: Vec3,
    pub radius: f64,
}

impl Spot {
    /// What it leaves of these triangles.
    pub fn pieces(&self, shape: &Shape, triangles: &[u32]) -> Result<Pieces, JobError> {
        let mut pieces = vec![];
        for t in triangles {
            for piece in fan(&self.within(shape.triangles[*t as usize])) {
                push(&mut pieces, (*t, piece))?;
            }
        }
        Ok(pieces)
    }

    pub fn covers(&self, other: &Self) -> bool {
        length(sub(self.center, other.center)) + other.radius <= self.radius * (1.0 + ROUNDING)
    }

    /// The plane of a triangle cuts a circle out of the ball, which counts as a polygon of the same area.
    fn within(&self, corners: [Vec3; 3]) -> Vec<Vec3> {
        let [a, b, c] = corners;
        let across = cross(sub(b, a), sub(c, a));
        let size = length(across);
        if size == 0.0 {
            return vec![];
        }
        let normal = scale(across, 1.0 / size);
        let above = dot(sub(self.center, a), normal);
        let square = self.radius * self.radius - above * above;
        if square <= 0.0 {
            return vec![];
        }
        let reach = APOTHEM * square.sqrt();
        // Both directions lie along axes on a face across the third, so the polygon is as symmetric as the grid.
        let least = (0..3).fold(0, |a, b| if normal[b].abs() < normal[a].abs() { b } else { a });
        let mut axis = [0.0; 3];
        axis[least] = 1.0;
        let u = cross(normal, axis);
        let u = scale(u, 1.0 / length(u));
        let v = cross(normal, u);
        let mut piece = corners.to_vec();
        let mut side = [1.0, 0.0];
        for _ in 0..SIDES {
            piece = cut(&piece, |p| {
                let p = sub(p, self.center);
                reach - dot(p, u) * side[0] - dot(p, v) * side[1]
            });
            if piece.is_empty() {
                break;
            }
            side = [
                side[0] * TURN[0] - side[1] * TURN[1],
                side[0] * TURN[1] + side[1] * TURN[0],
            ];
        }
        piece
    }
}
