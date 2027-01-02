//! Where two faces meet along a curved edge, OpenCascade may let both skip points of it with the same chord.

use crate::Surface;
use crate::memory::push;
use crate::surface::sides_by_edge;
use crate::vector::{add, scale};
use std::collections::BTreeSet;
use topo_core::job::{Context, JobError};

/// Such a chord has four triangles, so the surface would not count as closed. The two of one face get a point in the middle of it, which changes
/// nothing of the shape. `faces` has one number per triangle.
pub fn part(surface: &mut Surface, faces: &mut Vec<u32>, cx: &Context<'_>) -> Result<(), JobError> {
    loop {
        cx.check_cancelled()?;
        let sides = sides_by_edge(&surface.triangles)?;
        // A triangle is cut once in a round, as its other sides then belong to new ones.
        let mut changed = BTreeSet::<u32>::new();
        for edge in sides.chunk_by(|a, b| a.0 == b.0).filter(|edge| edge.len() > 2) {
            if edge.iter().any(|(_, h)| changed.contains(&(h / 3))) {
                continue;
            }
            let start = |h: u32| surface.triangles[h as usize / 3][h as usize % 3];
            let face = |h: u32| faces[h as usize / 3];
            let first = edge.iter().map(|(_, h)| *h);
            let pair = first.flat_map(|g| edge.iter().map(move |(_, h)| [g, *h]));
            let mut pair = pair.filter(|[g, h]| g < h && face(*g) == face(*h) && start(*g) != start(*h));
            let Some(pair) = pair.next() else { continue };
            let ends = [start(pair[0]), start(pair[1])].map(|p| surface.points[p as usize]);
            let middle = surface.points.len() as u32;
            push(&mut surface.points, scale(add(ends[0], ends[1]), 0.5))?;
            for h in pair {
                let (t, side) = (h as usize / 3, h as usize % 3);
                let mut other = surface.triangles[t];
                surface.triangles[t][(side + 1) % 3] = middle;
                other[side] = middle;
                push(&mut surface.triangles, other)?;
                push(faces, faces[t])?;
                changed.insert(t as u32);
            }
        }
        if changed.is_empty() {
            return Ok(());
        }
    }
}
