//! Where a limit of the stress lets it be higher: close to supports and loads.

use super::bolts::{Seat, bolts};
use super::shape::Shape;
use super::zone::Reach;
use super::{Checked, FaceCondition};
use crate::Surface;
use crate::memory::make_room;
use crate::vector::{Vec3, cross, length, sub};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};

/// The cosine of the angle between two directions that count as one
const ALONG: f64 = 1.0 - 1e-6;

/// The faces that a part is held and loaded on. A support that holds a face along its normal only is a plane on which the
/// part slides, as in the middle of a symmetric one or on both sides of a plate: the stress does not grow there.
pub struct Held(Vec<[Vec3; 3]>);

impl Held {
    pub fn new(surface: &Surface, conditions: &[FaceCondition], cx: &Context<'_>) -> Result<Self, JobError> {
        let shape = Shape::new(surface, cx)?;
        let conditions = Checked::new(conditions, &shape, cx)?;
        let mut held = vec![];
        for (one, bolts) in conditions.iter().zip(bolts(surface, &shape, &conditions, cx)?) {
            let slides = |corners: &[Vec3; 3]| match one.condition {
                FaceCondition::Fixed { components, .. } => slides(*components, *corners),
                _ => false,
            };
            if let FaceCondition::Fixed { .. }
            | FaceCondition::Force { .. }
            | FaceCondition::ForceAt { .. }
            | FaceCondition::Spring { .. }
            | FaceCondition::Bolt { .. } = one.condition
            {
                make_room(&mut held, one.count())?;
                held.extend(one.corners(&shape).filter(|corners| !slides(corners)));
            }
            for head in bolts.iter().flat_map(|bolts| &bolts.heads) {
                match &head.on {
                    Seat::OnFaces(pieces) => held.extend(pieces.iter().map(|(_, corners)| *corners)),
                    Seat::Sunk(sunk) => held.extend(&sunk.floor),
                }
            }
        }
        Ok(Self(held))
    }

    /// For each node of the grid, whether it is at most `reach` away.
    pub fn near_nodes(&self, grid: &Grid, reach: f64, cx: &Context<'_>) -> Result<Vec<bool>, JobError> {
        let mut near = try_vec(false, grid.node_count())?;
        if !self.0.is_empty() {
            let corners = |n: u32| self.0[n as usize].map(|p| sub(p, grid.origin));
            // Its centers are the nodes.
            let nodes = Grid {
                cells: grid.cells.map(|c| c + 1),
                ..*grid
            };
            let half = grid.size.map(|s| 0.5 * s);
            let corners = |n: u32| corners(n).map(|p| crate::vector::add(p, half));
            Reach::new(self.0.len(), &corners, reach, false, grid.origin, cx)?
                .cells(&nodes, cx, &mut |node| near[node] = true)?;
        }
        Ok(near)
    }

    /// The same for places
    pub fn near(&self, places: &[Vec3], reach: f64, cx: &Context<'_>) -> Result<Vec<bool>, JobError> {
        let mut near = try_vec(false, places.len())?;
        if !self.0.is_empty() {
            let corners = |n: u32| self.0[n as usize];
            let reach = Reach::new(self.0.len(), &corners, reach, false, [0.0; 3], cx)?;
            for (n, (near, place)) in near.iter_mut().zip(places).enumerate() {
                if n % 1024 == 0 {
                    cx.check_cancelled()?;
                }
                *near = reach.has(*place);
            }
        }
        Ok(near)
    }
}

fn slides(components: [bool; 3], [a, b, c]: [Vec3; 3]) -> bool {
    let normal = cross(sub(b, a), sub(c, a));
    (0..3).any(|d| components == std::array::from_fn(|c| c == d) && normal[d].abs() >= ALONG * length(normal))
}
