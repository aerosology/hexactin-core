//! The part of its faces that a condition acts on: a round spot, or a stretch such as one of the depth of a hole.

use super::Pieces;
use super::bolt::{APOTHEM, SIDES, TURN, cut, fan};
use super::shape::Shape;
use super::zone::ROUNDING;
use crate::memory::push;
use crate::vector::{Vec3, cross, dot, length, scale, sub};
use topo_core::job::JobError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spot {
    /// What lies at most `radius` away from `center`: a circle on a flat face.
    Ball { center: Vec3, radius: f64 },
    /// What lies between the planes through both points, across the line from one to the other.
    Stretch { from: Vec3, to: Vec3 },
}

impl Spot {
    /// What is wrong with its numbers.
    pub(super) fn fault(&self) -> Option<&'static str> {
        let sound = |p: &Vec3| p.iter().all(|x| x.is_finite());
        match self {
            Self::Ball { center, radius } => (!sound(center) || !(radius.is_finite() && *radius > 0.0))
                .then_some("a circle needs a center and a positive radius"),
            Self::Stretch { from, to } => {
                let long = length(sub(*to, *from));
                (!(long.is_finite() && long > 0.0)).then_some("a stretch needs two different ends")
            }
        }
    }

    /// What it leaves of a triangle, in triangles.
    pub fn cut_out(&self, corners: [Vec3; 3]) -> impl Iterator<Item = [Vec3; 3]> {
        let polygon = self.within(corners);
        fan(&polygon).collect::<Vec<_>>().into_iter()
    }

    /// What it leaves of these triangles.
    pub fn pieces(&self, shape: &Shape, triangles: &[u32]) -> Result<Pieces, JobError> {
        let mut pieces = vec![];
        for t in triangles {
            for piece in self.cut_out(shape.triangles[*t as usize]) {
                push(&mut pieces, (*t, piece))?;
            }
        }
        Ok(pieces)
    }

    pub fn covers(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Ball { center, radius }, Self::Ball { center: c, radius: r }) => {
                length(sub(*center, *c)) + r <= radius * (1.0 + ROUNDING)
            }
            (Self::Ball { .. }, Self::Stretch { .. }) => false,
            (Self::Stretch { from, to }, _) => {
                let along = sub(*to, *from);
                let long = length(along);
                let place = |p: Vec3| dot(sub(p, *from), along) / long;
                let ends = match other {
                    Self::Ball { center, radius } => [place(*center) - radius, place(*center) + radius],
                    Self::Stretch { from, to } => {
                        if length(cross(along, sub(*to, *from))) > ROUNDING * long * length(sub(*to, *from)) {
                            return false;
                        }
                        [place(*from), place(*to)]
                    }
                };
                ends.iter()
                    .all(|x| (-ROUNDING * long..=long * (1.0 + ROUNDING)).contains(x))
            }
        }
    }

    fn within(&self, corners: [Vec3; 3]) -> Vec<Vec3> {
        match *self {
            Self::Ball { center, radius } => in_ball(center, radius, corners),
            Self::Stretch { from, to } => {
                let along = sub(to, from);
                cut(&cut(&corners, |p| dot(sub(p, from), along)), |p| dot(sub(to, p), along))
            }
        }
    }
}

/// The plane of a triangle cuts a circle out of the ball, which counts as a polygon of the same area.
fn in_ball(center: Vec3, radius: f64, corners: [Vec3; 3]) -> Vec<Vec3> {
    let [a, b, c] = corners;
    let across = cross(sub(b, a), sub(c, a));
    let size = length(across);
    if size == 0.0 {
        return vec![];
    }
    let normal = scale(across, 1.0 / size);
    let above = dot(sub(center, a), normal);
    let square = radius * radius - above * above;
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
            let p = sub(p, center);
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
