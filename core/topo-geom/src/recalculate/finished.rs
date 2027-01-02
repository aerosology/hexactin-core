//! A finished part instead of the result of an optimization, such as one from a STEP file: nobody knows a size of cells for it, and its edges are
//! as sharp as they were drawn.

use super::{FEW_ONCE, Recalculation, corners, has_its_points};
use crate::Surface;
use crate::memory::make_room;
use crate::place::zone::Reach;
use crate::surface::{measure, sides_by_edge};
use crate::vector::{Vec3, bounds, cross, dot, length, scale, sub};
use topo_core::job::{Context, JobError, try_vec};
use topo_core::math::{exp, ln};

/// The first size of cells at most, as a share of the mean thickness, twice the volume by the area. Meshes of thin parts begin to fit at about
/// this size.
const SHARE: f64 = 0.55;
/// So many cells at least, for the second mesh then has three times as many: enough for the stress at a hole.
const CELLS: f64 = 30_000.0;
/// Down to a sixth of the first size
const TRIES: usize = 25;
/// For the second mesh: each of its sizes takes longer than all that is computed on the first one.
const TRIES_AFTER: usize = 3;
/// The cosine of the angle between two triangles from which on the edge between them is sharp, 30 degrees. Those of a round face differ by
/// a few degrees.
const SHARP: f64 = 0.866;
/// A triangle that is lower than this share of the part has no reliable direction.
const FLAT: f64 = 1e-6;

/// The size of cells to begin with
pub fn first_size(part: &Surface) -> Result<f64, JobError> {
    has_its_points(part)?;
    let (area, volume) = measure(part);
    let of_cells = exp(ln(volume.abs() / CELLS) / 3.0);
    Ok((SHARE * 2.0 * volume.abs() / area).min(of_cells))
}

impl Recalculation {
    /// Goes on to smaller cells for longer until a mesh fits.
    pub fn finished(mut self) -> Self {
        (self.tries, self.tries_after) = (TRIES, TRIES_AFTER);
        self.few = FEW_ONCE;
        self
    }
}

/// The ends of the sharp edges that a part goes around on the inside. There the exact stress has no limit, so each finer mesh gives a higher one.
fn sharp_edges(part: &Surface) -> Result<Vec<[Vec3; 2]>, JobError> {
    let (min, max) = bounds(&part.points);
    let least = FLAT * length(sub(max, min));
    let normal = |t: usize| {
        let [a, b, c] = corners(part, t);
        let across = cross(sub(b, a), sub(c, a));
        let longest = [sub(b, a), sub(c, b), sub(a, c)]
            .map(length)
            .into_iter()
            .fold(0.0, f64::max);
        let size = length(across);
        (size > least * longest).then(|| scale(across, 1.0 / size))
    };
    let mut edges = vec![];
    for pair in sides_by_edge(&part.triangles)?.chunk_by(|a, b| a.0 == b.0) {
        let [(_, one), (_, other)] = pair else {
            continue;
        };
        let [t, o] = [one, other].map(|side| *side as usize / 3);
        let (Some(here), Some(there)) = (normal(t), normal(o)) else {
            continue;
        };
        if dot(here, there) > SHARP {
            continue;
        }
        let side = *one as usize % 3;
        let [from, to] = [side, (side + 1) % 3].map(|c| corners(part, t)[c]);
        // The corner of the other triangle across the edge
        let beyond = corners(part, o)[(*other as usize % 3 + 2) % 3];
        if dot(here, sub(beyond, from)) > 0.0 {
            make_room(&mut edges, 1)?;
            edges.push([from, to]);
        }
    }
    Ok(edges)
}

/// For each place, whether it is at most `reach` away from a sharp inner edge of the part.
pub fn near_sharp(part: &Surface, places: &[Vec3], reach: f64, cx: &Context<'_>) -> Result<Vec<bool>, JobError> {
    let edges = sharp_edges(part)?;
    let mut near = try_vec(false, places.len())?;
    if edges.is_empty() {
        return Ok(near);
    }
    let corners = |n: u32| {
        let [from, to] = edges[n as usize];
        [from, to, to]
    };
    let reach = Reach::new(edges.len(), &corners, reach, false, [0.0; 3], cx)?;
    for (n, (near, place)) in near.iter_mut().zip(places).enumerate() {
        if n % 1024 == 0 {
            cx.check_cancelled()?;
        }
        *near = reach.has(*place);
    }
    Ok(near)
}
