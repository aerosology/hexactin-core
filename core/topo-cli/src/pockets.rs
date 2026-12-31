//! The way out behind a head inside of its hole. The twin of `module/src/pockets.ts`.

use crate::cut::{Vec3, cross, dot, length, minus};
use manifold3d::Manifold;
use std::f64::consts::TAU;
use topo_core::discretization::{Grid, number, place};

pub struct Pocket {
    /// Where the head sits, and the open end.
    pub from: Vec3,
    pub to: Vec3,
    pub radius: f64,
}

/// Of the circle, whose polygon has the same area.
const SIDES: u32 = 128;
/// So much longer beyond the open end than the pocket, as a share of its radius: no skin may stay there.
const LONGER: f64 = 0.01;
/// Half a cell of a mesh, in cells of the grid that its density is read off to; some are larger than others.
const HALF_OF_MESH: usize = 2;
/// As a share of a distance, as in the core: a center exactly on the floor belongs to the pocket.
const ROUNDING: f64 = 1e-9;

/// Along the pocket from its floor, and two directions across it, all of length 1.
struct Frame {
    u: Vec3,
    v: Vec3,
    along: Vec3,
    length: f64,
}

fn frame_of(pocket: &Pocket) -> Frame {
    let way = minus(pocket.to, pocket.from);
    let long = length(way);
    let along = way.map(|x| x / long);
    let least = (1..3).fold(0, |best, d| if along[d].abs() < along[best].abs() { d } else { best });
    let side = cross(along, std::array::from_fn(|d| if d == least { 1.0 } else { 0.0 }));
    let size = length(side);
    let u = side.map(|x| x / size);
    Frame {
        u,
        v: cross(along, u),
        along,
        length: long,
    }
}

pub fn pocket_in(pocket: &Pocket) -> Manifold {
    let Frame { u, v, along, length } = frame_of(pocket);
    let sides = f64::from(SIDES);
    let radius = pocket.radius * (TAU / (sides * (TAU / sides).sin())).sqrt();
    let upright = Manifold::cylinder(length + LONGER * pocket.radius, radius, radius, SIDES as i32, false);
    let columns = [u, v, along, pocket.from];
    upright.transform(&std::array::from_fn(|i| columns[i / 3][i % 3]))
}

/// The density with the material around the pockets going on into them, for a cut there: in the result it ends with whole
/// cells, up to half of one beside floor and side. `of_mesh`: these are of a mesh that the density was read off.
pub fn up_to_pockets(grid: &Grid, density: &[f32], pockets: &[Pocket], of_mesh: bool) -> Vec<f32> {
    let mut filled = density.to_vec();
    let nodes = grid.cells.map(|c| c + 1);
    let at = |place: [f64; 3]| -> Vec3 { std::array::from_fn(|d| grid.origin[d] + place[d] * grid.size[d]) };
    let steps = (0..27)
        .map(|n| [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1])
        .filter(|step| *step != [0; 3]);
    let steps: Vec<[i32; 3]> = steps.collect();
    let frames: Vec<(&Pocket, Frame)> = pockets.iter().map(|p| (p, frame_of(p))).collect();
    // How far above the floor, the way out from the axis, and how long that is
    let place_in = |(pocket, frame): &(&Pocket, Frame), p: Vec3| {
        let off = minus(p, pocket.from);
        let above = dot(off, frame.along);
        let out = minus(off, frame.along.map(|x| above * x));
        (above, out, length(out))
    };
    let largest = grid.size.iter().fold(0.0, |most: f64, x| most.max(*x));
    let wider = if of_mesh { HALF_OF_MESH as f64 * largest } else { 0.0 };
    // Beside a cell that a pocket empties, and not filled yet; in the order in which they were found
    let mut open = vec![];
    let mut is_open = vec![false; density.len()];
    for one in &frames {
        let (pocket, frame) = one;
        let slack = ROUNDING * frame.length;
        let reach = pocket.radius + wider;
        let limit = |d: usize, x: f64| x.clamp(0.0, grid.cells[d] as f64) as usize;
        let low: [usize; 3] = std::array::from_fn(|d| {
            let end = pocket.from[d].min(pocket.to[d]) - reach;
            limit(d, ((end - grid.origin[d]) / grid.size[d]).floor())
        });
        let high: [usize; 3] = std::array::from_fn(|d| {
            let end = pocket.from[d].max(pocket.to[d]) + reach;
            limit(d, ((end - grid.origin[d]) / grid.size[d]).ceil())
        });
        for k in low[2]..high[2] {
            for j in low[1]..high[1] {
                for i in low[0]..high[0] {
                    let (above, _, across) = place_in(one, at([i, j, k].map(|x| x as f64 + 0.5)));
                    if above < -slack - wider || above > frame.length + slack || across > reach * (1.0 + ROUNDING) {
                        continue;
                    }
                    for c in 0..8 {
                        let n = number(nodes, [i + (c & 1), j + (c >> 1 & 1), k + (c >> 2)]);
                        if !std::mem::replace(&mut is_open[n], true) {
                            open.push(n);
                        }
                    }
                }
            }
        }
    }
    // Layer by layer inward, the last one for the first nodes inside, which the surface needs beyond the cut
    for _ in 0..if of_mesh { HALF_OF_MESH } else { 0 } + 2 {
        let mut now = vec![];
        for n in &open {
            let own = place(nodes, *n);
            let p = at(own.map(|x| x as f64));
            // Of the pocket that reaches farthest around it
            let beyond = |one: &(&Pocket, Frame)| {
                let (above, _, across) = place_in(one, p);
                (-above).max(across - one.0.radius)
            };
            let nearest = frames.iter().reduce(|a, b| if beyond(a) <= beyond(b) { a } else { b });
            let Some(nearest) = nearest else { continue };
            let (above, out, across) = place_in(nearest, p);
            // Out of the pocket the shortest way
            let way = if above < nearest.0.radius - across || across == 0.0 {
                nearest.1.along.map(|x| -x)
            } else {
                out.map(|x| x / across)
            };
            let mut best = (0.0, None);
            for step in &steps {
                let there: [Option<usize>; 3] =
                    std::array::from_fn(|d| own[d].checked_add_signed(step[d] as isize).filter(|x| *x < nodes[d]));
                let [Some(i), Some(j), Some(k)] = there else { continue };
                let next = number(nodes, [i, j, k]);
                let way_there: Vec3 = std::array::from_fn(|d| f64::from(step[d]) * grid.size[d]);
                let straight = dot(way_there, way) / length(way_there);
                if !is_open[next] && straight > best.0 {
                    best = (straight, Some(filled[next]));
                }
            }
            if let (_, Some(value)) = best {
                now.push((*n, value));
            }
        }
        for (n, value) in now {
            is_open[n] = false;
            filled[n] = filled[n].max(value);
        }
        open.retain(|n| is_open[*n]);
    }
    filled
}
