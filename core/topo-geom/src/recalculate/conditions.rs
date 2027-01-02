//! The conditions on the mesh of a result: which of its triangles each has, and whether both halves have the same.

use super::corners;
use crate::place::{FaceCondition, Spot};
use crate::{Surface, Volume};
use topo_core::mesh::Folded;

/// The conditions on the triangles of a mesh.
pub(super) struct On {
    pub conditions: Vec<FaceCondition>,
    /// Of all conditions
    pub triangles: Vec<Vec<u32>>,
    /// Which of all act on the result: the others are not among the conditions.
    pub acting: Vec<bool>,
}

/// The faces of anything but a zone.
pub(super) fn faces_of(condition: &mut FaceCondition) -> Option<&mut Vec<u32>> {
    match condition {
        FaceCondition::Fixed { triangles, .. }
        | FaceCondition::Force { triangles, .. }
        | FaceCondition::ForceAt { triangles, .. }
        | FaceCondition::Output { triangles, .. }
        | FaceCondition::Spring { triangles, .. }
        | FaceCondition::Bolt { triangles, .. } => Some(triangles),
        FaceCondition::Zone { .. }
        | FaceCondition::ZoneIn { .. }
        | FaceCondition::ZoneInside { .. }
        | FaceCondition::BodyForce { .. } => None,
        FaceCondition::Within { condition, .. } => faces_of(condition),
    }
}

pub(super) fn is_force(condition: &FaceCondition) -> bool {
    match condition {
        FaceCondition::Force { .. } | FaceCondition::ForceAt { .. } => true,
        FaceCondition::Within { condition, .. } => is_force(condition),
        _ => false,
    }
}

pub(super) fn is_bolt(condition: &FaceCondition) -> bool {
    match condition {
        FaceCondition::Bolt { .. } => true,
        FaceCondition::Within { condition, .. } => is_bolt(condition),
        _ => false,
    }
}

/// Whether the spot of a condition has anything of its faces. A result may leave out a support.
pub(super) fn reaches(surface: &Surface, condition: &FaceCondition) -> bool {
    let FaceCondition::Within { spot, condition } = condition else {
        return true;
    };
    let mut own = (**condition).clone();
    faces_of(&mut own).is_none_or(|own| reached(spot, surface, own))
}

fn reached(spot: &Spot, surface: &Surface, triangles: &[u32]) -> bool {
    triangles
        .iter()
        .any(|t| spot.cut_out(corners(surface, *t as usize)).next().is_some())
}

/// What acts in each load, with its number: its own forces, and all that no load names. Without `together` everything is one load.
pub fn by_load(conditions: &[FaceCondition], together: &[Vec<usize>]) -> Vec<Vec<(usize, FaceCondition)>> {
    let acts = |n: &usize, load: usize| {
        together.get(load).is_none_or(|own| own.contains(n)) || !together.iter().flatten().any(|named| named == n)
    };
    let own = |load: usize| {
        (0..conditions.len())
            .filter(|n| acts(n, load))
            .map(|n| (n, conditions[n].clone()))
            .collect()
    };
    (0..together.len().max(1)).map(own).collect()
}

/// Whether each condition has the same sides of cells on the computed half as its image has beyond, at least where its spot reaches them
pub(super) fn is_mirrored(
    volume: &Volume,
    surface: &Surface,
    conditions: &[FaceCondition],
    on: &On,
    images: &[usize],
    half: &Folded,
) -> bool {
    // For each condition those on the computed half and those beyond, each side by its computed nodes
    let sides = |reached_only: bool| -> Vec<[Vec<Vec<u32>>; 2]> {
        let of = |(condition, triangles): (&FaceCondition, &Vec<u32>)| {
            let mut both = [vec![], vec![]];
            for on_side in triangles.chunk_by(|a, b| {
                let side = |t: &u32| volume.side_of_triangle[*t as usize];
                side(a) == side(b)
            }) {
                if let FaceCondition::Within { spot, .. } = condition
                    && reached_only
                    && !reached(spot, surface, on_side)
                {
                    continue;
                }
                let points = on_side.iter().flat_map(|t| surface.triangles[*t as usize]);
                let mut nodes: Vec<u32> = points
                    .map(|p| half.computed_node(volume.node_of_point[p as usize]))
                    .collect();
                nodes.sort_unstable();
                nodes.dedup();
                let cell = volume.cell_of_triangle[on_side[0] as usize];
                both[usize::from(!half.computed_cell(cell as usize).1)].push(nodes);
            }
            both.iter_mut().for_each(|sides| sides.sort_unstable());
            both
        };
        conditions.iter().zip(&on.triangles).map(of).collect()
    };
    [false, true].into_iter().any(|reached_only| {
        let sides = sides(reached_only);
        sides
            .iter()
            .zip(images)
            .all(|([own, _], image)| *own == sides[*image][1])
    })
}
