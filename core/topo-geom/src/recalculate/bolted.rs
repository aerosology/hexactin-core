//! The holes of bolts on the mesh of a result. It follows the surface only nearly, too little for what a bolt asks of
//! its hole.

use super::corners;
use crate::Surface;
use crate::place::{FaceCondition, Hole, Spot, holes};
use crate::scan::bad;
use crate::vector::{Vec3, add, length, scale, sub};
use std::collections::BTreeSet;
use topo_core::job::{Context, JobError};

/// How far a node may lie beside the hole to be moved onto it, in sizes of the cells.
const BESIDE: f64 = 0.3;
/// What lies this near to a plane lies in it, in radii of the hole. A file has single precision.
const IN_PLANE: f64 = 1e-3;

pub struct Bolted {
    hole: Hole,
    /// The radii of its heads
    heads: [f64; 2],
    /// Whether the result has a seat for a head at each end.
    seats: [bool; 2],
    /// Triangles of the result, in order: those of the wall, and at each end those in the plane of the seat.
    wall: Vec<u32>,
    planes: [Vec<u32>; 2],
}

struct Bolt<'a> {
    triangles: &'a [u32],
    head: Option<f64>,
    ends: [bool; 2],
    stretch: Option<&'a Spot>,
}

fn bolt(condition: &FaceCondition) -> Option<Bolt<'_>> {
    match condition {
        FaceCondition::Bolt { triangles, head, ends } => Some(Bolt {
            triangles,
            head: *head,
            ends: *ends,
            stretch: None,
        }),
        FaceCondition::Within { spot, condition } => bolt(condition).map(|bolt| Bolt {
            stretch: Some(spot),
            ..bolt
        }),
        _ => None,
    }
}

fn from_axis(hole: &Hole, p: Vec3) -> f64 {
    let [u, v] = [(hole.axis + 1) % 3, (hole.axis + 2) % 3].map(|d| p[d] - hole.center[d]);
    (u * u + v * v).sqrt()
}

impl Bolted {
    /// None for all but bolts. `of_part`: for each triangle of the result the one of the part it lies on.
    pub fn find(
        part: &Surface,
        result: &Surface,
        of_part: &[Option<u32>],
        condition: &FaceCondition,
        cx: &Context<'_>,
    ) -> Result<Vec<Self>, JobError> {
        let Some(bolt) = bolt(condition) else {
            return Ok(vec![]);
        };
        let mut all: Vec<Self> = holes(part, bolt.triangles, bolt.stretch, cx)?
            .into_iter()
            .map(|hole| Self {
                hole,
                heads: [0, 1].map(|end| hole.head_radius(end, bolt.head)),
                seats: [false; 2],
                wall: vec![],
                planes: [vec![], vec![]],
            })
            .collect();
        let mut of_bolt = bolt.triangles.to_vec();
        of_bolt.sort_unstable();
        let mut walls = vec![];
        for (t, of_part) in (0u32..).zip(of_part) {
            let corners = corners(result, t as usize);
            for bolted in &mut all {
                let near = IN_PLANE * bolted.hole.radius;
                for end in 0..2 {
                    if corners
                        .iter()
                        .all(|p| (p[bolted.hole.axis] - bolted.hole.rims[end][1]).abs() <= near)
                    {
                        bolted.planes[end].push(t);
                    }
                }
            }
            if of_part.is_some_and(|t| of_bolt.binary_search(&t).is_ok()) {
                walls.push(t);
                let middle = scale(corners.into_iter().fold([0.0; 3], add), 1.0 / 3.0);
                let beside = |of: &Self| {
                    let at = middle[of.hole.axis];
                    if at < of.hole.wall[0] || at > of.hole.wall[1] {
                        f64::INFINITY
                    } else {
                        (from_axis(&of.hole, middle) - of.hole.radius).abs()
                    }
                };
                if let Some(own) = all.iter_mut().min_by(|a, b| beside(a).total_cmp(&beside(b))) {
                    own.wall.push(t);
                }
            }
        }
        // What the optimization took away of a hole or around it is no fault of the mesh.
        match holes(result, &walls, bolt.stretch, cx) {
            Ok(found) => {
                for hole in found {
                    let own = nearest(&all, &hole);
                    all[own].seats = [0, 1].map(|end| bolt.ends[end] && hole.has_seat(end));
                }
            }
            Err(JobError::BadInput(_)) => {}
            Err(other) => return Err(other),
        }
        Ok(all)
    }

    /// Moves the points of the wall and of the seats exactly onto the hole. `lies_on`: for each triangle of the mesh the
    /// one of the result.
    pub fn draw(&self, surface: &mut Surface, lies_on: &[u32], size: f64) {
        let Surface { points, triangles } = surface;
        let near = BESIDE * size;
        let hole = &self.hole;
        let axis = hole.axis;
        // Where a mesh leaves out a chamfer, the wall goes on to its rim.
        let planes = [hole.ends[0], hole.ends[1], hole.rims[0][1], hole.rims[1][1]];
        let on_plane = |x: f64| {
            let nearest = planes
                .into_iter()
                .fold(f64::INFINITY, |a, b| if (b - x).abs() < (a - x).abs() { b } else { a });
            if (nearest - x).abs() <= near { nearest } else { x }
        };
        let on_wall = |on: &u32| self.wall.binary_search(on).is_ok();
        let others = triangles.iter().zip(lies_on).filter(|(_, on)| !on_wall(on));
        let border: BTreeSet<u32> = others.flat_map(|(t, _)| *t).collect();
        for (t, on) in triangles.iter().zip(lies_on) {
            if !on_wall(on) {
                continue;
            }
            for p in t.map(|p| p as usize) {
                let off = from_axis(hole, points[p]);
                if (off - hole.radius).abs() <= near {
                    for d in [(axis + 1) % 3, (axis + 2) % 3] {
                        points[p][d] = hole.center[d] + (points[p][d] - hole.center[d]) * hole.radius / off;
                    }
                    if border.contains(&(p as u32)) {
                        points[p][axis] = on_plane(points[p][axis]);
                    }
                }
            }
        }
        for end in 0..2 {
            let at = hole.rims[end][1];
            for (t, on) in triangles.iter().zip(lies_on) {
                let corners = t.map(|p| points[p as usize]);
                if self.planes[end].binary_search(on).is_ok()
                    && corners.iter().all(|p| (p[axis] - at).abs() <= near)
                    && corners.iter().any(|p| from_axis(hole, *p) < self.heads[end])
                {
                    for p in t {
                        points[*p as usize][axis] = at;
                    }
                }
            }
        }
    }
}

/// The number of the one it is.
fn nearest(all: &[Bolted], hole: &Hole) -> usize {
    let off = |of: &Bolted| length(sub(of.hole.center, hole.center));
    (0..all.len()).fold(0, |a, b| if off(&all[b]) < off(&all[a]) { b } else { a })
}

/// Refuses a mesh on which the bolt lacks a hole, or a seat that the result has.
pub fn check(mesh: &Surface, condition: &FaceCondition, all: &[Bolted], cx: &Context<'_>) -> Result<(), JobError> {
    let Some(bolt) = bolt(condition) else {
        return Ok(());
    };
    for hole in holes(mesh, bolt.triangles, bolt.stretch, cx)? {
        let seats = all[nearest(all, &hole)].seats;
        if (0..2).any(|end| seats[end] && !hole.has_seat(end)) {
            return bad("the mesh does not follow the faces around the hole of a bolt; smaller cells may help");
        }
    }
    Ok(())
}
