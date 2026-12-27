//! The mirror planes of a part, and a mesh made of one half and its image: with borders between cells on the planes a share
//! of the cells is enough to compute.

use super::{Cells, Sides, corners};
use crate::place::is_mirrored;
use crate::place::tree::Tree;
use crate::place::zone::distance;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Faces, Surface};
use std::cell::Cell;
use std::collections::BTreeMap;
use topo_core::job::{Context, JobError};

/// How far a point may lie beside the plane it is moved to, in cells.
const MOST_MOVED: f64 = 0.5;

/// A mirror plane of the part, through its middle.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub normal: Vec3,
    pub at: f64,
}

impl Plane {
    fn off(&self, p: Vec3) -> f64 {
        dot(p, self.normal) - self.at
    }

    fn image(&self, p: Vec3) -> Vec3 {
        sub(p, scale(self.normal, 2.0 * self.off(p)))
    }
}

/// Those of the part that are normal to one of the `axes`, at right angles to one another.
pub fn planes(surface: &Surface, axes: [Vec3; 3], cx: &Context<'_>) -> Result<[Option<Plane>; 3], JobError> {
    let turned = Surface {
        points: surface.points.iter().map(|p| axes.map(|a| dot(*p, a))).collect(),
        triangles: surface.triangles.clone(),
    };
    let (min, max) = bounds(&turned.points);
    let mirrored = is_mirrored(&turned, cx)?;
    Ok(std::array::from_fn(|d| {
        mirrored[d].then(|| Plane {
            normal: axes[d],
            at: 0.5 * (min[d] + max[d]),
        })
    }))
}

/// For each face the one that its image lies on. Faces that `narrow` leaves out have none.
fn faces_beyond(
    surface: &Surface,
    faces: &Faces,
    narrow: &[bool],
    plane: &Plane,
    cx: &Context<'_>,
) -> Result<Vec<u32>, JobError> {
    let kept: Vec<u32> = (0..surface.triangles.len() as u32)
        .filter(|t| !narrow[faces.of_triangle[*t as usize] as usize])
        .collect();
    let tree = Tree::new(kept.len(), &|i| corners(surface, kept[i as usize]), cx)?;
    let mut votes: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for t in &kept {
        let [a, b, c] = corners(surface, *t);
        let middle = plane.image(scale(add(add(a, b), c), 1.0 / 3.0));
        let nearest = Cell::new((f64::INFINITY, 0));
        tree.nearest(middle, &|i| {
            let t = kept[i as usize];
            let off = distance(middle, corners(surface, t));
            if (off, t) < nearest.get() {
                nearest.set((off, t));
            }
            off
        });
        let of = |t: u32| faces.of_triangle[t as usize];
        *votes.entry((of(*t), of(nearest.get().1))).or_default() += length(cross(sub(b, a), sub(c, a)));
    }
    let mut beyond = vec![(u32::MAX, 0.0); narrow.len()];
    for ((face, there), area) in votes {
        if area > beyond[face as usize].1 {
            beyond[face as usize] = (there, area);
        }
    }
    Ok(beyond.into_iter().map(|b| b.0).collect())
}

/// Takes away the cells beyond the plane, with their sides, and puts the points between them and the rest on it. False
/// if no border between cells follows the plane; then nothing has changed.
pub fn halve(made: &mut Cells, sides: &mut Sides, plane: &Plane, size: f64) -> bool {
    const LOW: u8 = 1;
    const HIGH: u8 = 2;
    let low = |cell: &[u32; 8]| cell.iter().map(|p| plane.off(made.points[*p as usize])).sum::<f64>() < 0.0;
    let kept: Vec<[u32; 8]> = made.cells.iter().filter(|c| low(c)).copied().collect();
    let mut around = vec![0u8; made.points.len()];
    for cell in &made.cells {
        let side = if low(cell) { LOW } else { HIGH };
        cell.iter().for_each(|p| around[*p as usize] |= side);
    }
    let fits = around.iter().zip(&made.points).all(|(around, p)| match *around {
        LOW => plane.off(*p) < 0.0,
        HIGH => true,
        _ => plane.off(*p).abs() < MOST_MOVED * size,
    });
    if !fits || kept.is_empty() || kept.len() == made.cells.len() {
        return false;
    }
    let mut points = vec![];
    let mut number = vec![u32::MAX; made.points.len()];
    for ((number, around), p) in number.iter_mut().zip(&around).zip(&made.points) {
        if around & LOW != 0 {
            *number = points.len() as u32;
            let off = if around & HIGH != 0 { plane.off(*p) } else { 0.0 };
            points.push(sub(*p, scale(plane.normal, off)));
        }
    }
    let stays = |corners: &[u32; 4]| corners.iter().any(|p| around[*p as usize] == LOW);
    (sides.corners, sides.faces) = sides
        .corners
        .iter()
        .zip(&sides.faces)
        .filter(|(corners, _)| stays(corners))
        .map(|(corners, face)| (corners.map(|p| number[p as usize]), *face))
        .unzip();
    made.cells = kept.iter().map(|c| c.map(|p| number[p as usize])).collect();
    made.points = points;
    true
}

/// Adds the image of the mesh beyond the plane. For each point the number of its image, its own on the plane. None if a
/// point has come to lie beyond the plane.
pub fn unfold(made: &mut Cells, plane: &Plane) -> Option<Vec<u32>> {
    let mut image = vec![];
    for p in 0..made.points.len() {
        let at = made.points[p];
        let off = plane.off(at);
        // The points on the plane were put there up to rounding, in hundredths of the part.
        if off.abs() < 1e-9 {
            image.push(p as u32);
        } else if off > 0.0 {
            return None;
        } else {
            image.push(made.points.len() as u32);
            made.points.push(plane.image(at));
        }
    }
    // The image of a cell is inside out unless its opposite sides change places.
    let beyond = |cell: &[u32; 8]| std::array::from_fn(|i| image[cell[(i + 4) % 8] as usize]);
    made.cells.extend_from_within(..);
    let half = made.cells.len() / 2;
    made.cells[half..].iter_mut().for_each(|cell| *cell = beyond(cell));
    Some(image)
}

/// Adds the images of the sides, with `image` from [`unfold`].
pub fn unfold_sides(
    sides: &mut Sides,
    image: &[u32],
    plane: &Plane,
    (surface, faces, narrow): (&Surface, &Faces, &[bool]),
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let beyond = faces_beyond(surface, faces, narrow, plane, cx)?;
    for i in 0..sides.faces.len() {
        let [a, b, c, d] = sides.corners[i].map(|p| image[p as usize]);
        sides.corners.push([d, c, b, a]);
        sides.faces.push(beyond[sides.faces[i] as usize]);
    }
    Ok(())
}
