//! The struts as a smooth solid: round bars that flow into each other at the joints and into what stays solid.

use super::frame::{Case, Layout};
use super::region::Region;
use super::shape::{Acute, ROUND, Rod, Shape, images};
use crate::Surface;
use crate::iso::iso_surface_of;
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, length, scale, sub};
use std::sync::{Arc, Mutex};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError};

/// Cells in the thinnest strut
const CELLS: f64 = 5.0;
/// How far zones go on beyond the sides of the part, in cells. Enough for the surface not to come back to them.
const BESIDE: f64 = 4.0;
/// How thick a strut is at least where a side of the part or an empty zone cuts it, in diameters of the thinnest strut. A thinner rim would
/// be sharp, carry nothing, and no mesh could follow it.
const RIM: f64 = 0.35;
/// What is farther away than this, in units of the rounding, no longer counts.
const FAR: f64 = 3.0;

/// The struts of the computed share, and what leads from them to the supports and loads. `thicker`: for each joint, how many times as thick as its
/// thickest strut it is.
pub fn rods(case: &Case, layout: &Layout, thicker: &[f64]) -> Vec<Rod> {
    let mut radii = vec![0.0f64; layout.joints.len()];
    for ([a, b], d) in layout.bars.iter().zip(&layout.diameters) {
        for j in [*a, *b] {
            radii[j] = radii[j].max(0.5 * d);
        }
    }
    // Only joints that were made thicker widen their thinner struts as well.
    let end = |j: usize, own: f64| if thicker[j] > 1.0 { radii[j] * thicker[j] } else { own };
    let mut rods = vec![];
    for ([a, b], d) in layout.bars.iter().zip(&layout.diameters) {
        rods.push(Rod::new(
            layout.joints[*a],
            layout.joints[*b],
            0.5 * d,
            [end(*a, 0.5 * d), end(*b, 0.5 * d)],
        ));
    }
    for (j, pad) in layout.pads.iter().enumerate() {
        let Some(pad) = pad else { continue };
        let mut feet: Vec<Vec3> = vec![];
        for face in &case.pads[*pad].faces {
            let foot = case.space.faces[*face].0.foot(layout.joints[j]);
            // The same face in several load cases counts once: each bar at a place makes it thicker.
            if feet.iter().any(|other| length(sub(*other, foot)) < case.space.touching) {
                continue;
            }
            feet.push(foot);
            let way = sub(foot, layout.joints[j]);
            let far = length(way);
            if far < 4.0 * radii[j] {
                // Through the face, as it is cut there
                let beyond = add(foot, scale(way, radii[j] / far.max(f64::MIN_POSITIVE)));
                rods.push(Rod::new(layout.joints[j], beyond, radii[j], [radii[j]; 2]));
            }
        }
    }
    rods
}

/// Seen from the middle of the part, without the sides of the part: it still has to be cut with it. `thicker`: as for
/// [`rods`]
pub fn solid(case: &Case, layout: &Layout, thicker: &[f64], cx: &Context<'_>) -> Result<Surface, JobError> {
    let thinnest = layout.diameters.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    if !(thinnest > 0.0 && thinnest.is_finite()) {
        return bad("there are no struts");
    }
    let (size, round, rim) = (thinnest / CELLS, ROUND * thinnest, RIM * thinnest);
    let touching = case.space.touching;
    let kept: Vec<&Region> = case
        .space
        .solid
        .iter()
        .map(Arc::as_ref)
        .chain(case.space.plates.iter().map(|plate| &plate.region))
        .collect();
    let to_zones = |p: Vec3| {
        let all = kept.iter().map(|zone| zone.outside(p));
        all.fold((f64::INFINITY, [0.0; 3]), |a, b| if b.0 < a.0 { b } else { a })
    };
    let all = images(&rods(case, layout, thicker), case.planes);
    let shape = Shape::new(&all, layout.bars.len(), thinnest, &to_zones);
    let margin = FAR * round;
    let boxes: Vec<(Vec3, Vec3)> = shape
        .rods
        .iter()
        .map(|r| {
            let (min, max) = bounds(&[r.from, r.to()]);
            let more = r.widest() + margin;
            (min.map(|x| x - more), max.map(|x| x + more))
        })
        .collect();
    // What goes on beyond the part is cut off anyway.
    let sides = case.space.part.as_ref().map(|part| {
        let (min, max) = part.bounds();
        let more = BESIDE * size + margin;
        (min.map(|x| x - more), max.map(|x| x + more))
    });
    let zones = kept.iter().map(|zone| {
        let (min, max) = zone.bounds(margin);
        sides.map_or((min, max), |(from, to)| {
            let inside = |p: Vec3| [0, 1, 2].map(|d| p[d].clamp(from[d], to[d]));
            (inside(min), inside(max))
        })
    });
    let zones: Vec<(Vec3, Vec3)> = zones.collect();
    let corners: Vec<Vec3> = boxes.iter().chain(&zones).flat_map(|(min, max)| [*min, *max]).collect();
    let (min, max) = bounds(&corners);
    // Its middle stays that of the part, so that a symmetric part stays symmetric.
    let half = [0, 1, 2].map(|d| (min[d].abs().max(max[d].abs()) / size).ceil());
    let count = half.map(|n| 2.0 * n);
    if count.iter().product::<f64>() > 4e9 {
        return bad("the struts are too thin for the size of the part");
    }
    let grid = Grid {
        cells: count.map(|n| n as usize),
        size: [size; 3],
        origin: half.map(|n| -n * size),
    };
    let [nx, ny, _] = grid.cells.map(|c| c + 1);
    let node = |d: usize, n: usize| grid.origin[d] + size * n as f64;
    // Outside of the surface the density goes to 0 within two cells.
    let density = |distance: f64| (1.0 - 0.5 * distance / size).clamp(0.0, 2.0);
    iso_surface_of(&grid, 1.0, cx, &mut |k, values| {
        let z = node(2, k);
        let passes = |(min, max): &(Vec3, Vec3)| min[2] <= z && z <= max[2];
        let here: Vec<usize> = (0..boxes.len()).filter(|r| passes(&boxes[*r])).collect();
        let acute_here: Vec<Acute> = shape
            .acute
            .iter()
            .filter(|(both, _)| both.iter().all(|r| passes(&boxes[*r])))
            .copied()
            .collect();
        let zones_here: Vec<usize> = (0..zones.len()).filter(|n| passes(&zones[*n])).collect();
        let rows: Vec<Mutex<&mut [f64]>> = values.chunks_mut(nx).map(Mutex::new).collect();
        cx.pool.run(ny, 8, &|j| {
            let Ok(mut row) = rows[j].lock() else { return };
            row.fill(0.0);
            if cx.check_cancelled().is_err() {
                return;
            }
            let y = node(1, j);
            let part = case.space.part.as_ref();
            let zone_at = |p: Vec3| part.map_or(p, |part| part.image_within(p, BESIDE * size, touching));
            let columns = |(min, max): &(Vec3, Vec3)| {
                let at = |x: f64| ((x - grid.origin[0]) / size).clamp(0.0, (nx - 1) as f64);
                let is_here = min[1] <= y && y <= max[1];
                is_here.then(|| at(min[0]).ceil() as usize..at(max[0]) as usize + 1)
            };
            let mut sums = vec![0.0; nx];
            for r in &here {
                for i in columns(&boxes[*r]).into_iter().flatten() {
                    let (off, _) = shape.rods[*r].outside([node(0, i), y, z]);
                    if off < margin {
                        sums[i] += shape.part_of(off);
                    }
                }
            }
            for acute in &acute_here {
                let [a, b] = acute.0.map(|r| columns(&boxes[r]).unwrap_or(0..0));
                let both = a.start.max(b.start)..a.end.min(b.end);
                for (i, sum) in sums.iter_mut().enumerate().take(both.end).skip(both.start) {
                    *sum += shape.throat_of(*acute, [node(0, i), y, z]);
                }
            }
            // Zones side by side or over each other are one body, which must neither swell nor come apart where they meet.
            let mut nearest = vec![margin; nx];
            for n in &zones_here {
                for i in columns(&zones[*n]).into_iter().flatten() {
                    let off = kept[*n].outside(zone_at([node(0, i), y, z])).0 - touching;
                    nearest[i] = nearest[i].min(off);
                }
            }
            for (sum, off) in sums.iter_mut().zip(&nearest).filter(|(_, off)| **off < margin) {
                *sum += shape.part_of(*off);
            }
            for at in shape.at_zone.iter().filter(|at| here.contains(&at.rod)) {
                for i in columns(&boxes[at.rod])
                    .into_iter()
                    .flatten()
                    .filter(|i| nearest[*i] < margin)
                {
                    sums[i] += shape.throat_at_zone(at, nearest[i], [node(0, i), y, z]);
                }
            }
            let is_in = |p: Vec3, (min, max): &(Vec3, Vec3)| (0..3).all(|d| min[d] <= p[d] && p[d] <= max[d]);
            let distance_at = |p: Vec3| {
                let rods = shape.rods.iter().zip(&boxes).filter(|(_, around)| is_in(p, around));
                let sum = rods
                    .map(|(rod, _)| shape.part_of(rod.outside(p).0))
                    .fold(0.0, |a, b| a + b);
                let acute = shape
                    .acute
                    .iter()
                    .filter(|(both, _)| both.iter().all(|r| is_in(p, &boxes[*r])));
                let sum = acute.fold(sum, |sum, acute| sum + shape.throat_of(*acute, p));
                let at = zone_at(p);
                let zones = kept.iter().zip(&zones).filter(|(_, around)| is_in(p, around));
                let nearest = zones
                    .map(|(zone, _)| zone.outside(at).0 - touching)
                    .fold(margin, f64::min);
                if nearest >= margin {
                    return shape.distance_of(sum);
                }
                let at_zone = shape.at_zone.iter().filter(|at| is_in(p, &boxes[at.rod]));
                let throats = at_zone.map(|at| shape.throat_at_zone(at, nearest, p));
                shape.distance_of(throats.fold(sum + shape.part_of(nearest), |a, b| a + b))
            };
            // At most `rim`. So deep behind a side, it is less in a wall that is not twice as thick: there, half of the wall is enough.
            let room_at = |p: Vec3| {
                let to_side = part.and_then(|part| part.inside(p, &[], rim));
                let zones = case.space.empty.iter().map(|zone| zone.outside(zone_at(p)).0);
                zones.fold(to_side.map_or(rim, |(room, _)| room), f64::min).min(rim)
            };
            for (i, (to, sum)) in row
                .iter_mut()
                .zip(&sums)
                .enumerate()
                .filter(|(_, (_, sum))| **sum > 0.0)
            {
                let mut distance = shape.distance_of(*sum);
                if distance < 2.0 * size {
                    let p = [node(0, i), y, z];
                    let at = zone_at(p);
                    let mut cuts = vec![];
                    for zone in &case.space.empty {
                        let (off, slope) = zone.outside(at);
                        distance = distance.max(touching - off);
                        cuts.push((at, off, slope));
                    }
                    let sides = part.and_then(|part| part.inwards(p, rim.max(BESIDE * size), touching));
                    if let Some((room, ways)) = sides {
                        cuts.extend(ways.into_iter().map(|way| (p, room, way)));
                    }
                    // What stays solid may be as thin as it likes.
                    for (p, room, inwards) in cuts {
                        if room < rim && distance < nearest[i] {
                            let depth = 0.5 * (rim + room_at(add(p, scale(inwards, rim - room))));
                            if room < depth {
                                let behind = add(p, scale(inwards, depth - room));
                                distance = distance.max(distance_at(behind).min(nearest[i]));
                            }
                        }
                    }
                }
                *to = density(distance);
            }
        });
    })
}

#[cfg(test)]
mod tests {
    use super::super::frame::Pad;
    use super::super::space::Space;
    use super::super::triangles::Triangles;
    use super::*;
    use crate::place::Body;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    fn with_context<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        run(&Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        })
    }

    /// A box with its middle at the origin, and an empty zone
    fn block(wide: Vec3, planes: [bool; 3], (min, max): (Vec3, Vec3)) -> Case {
        let corner = |n: usize| [0, 1, 2].map(|d| if n >> d & 1 == 1 { 0.5 } else { -0.5 } * wide[d]);
        let sides = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let sides = sides.iter().flat_map(|[a, b, c, d]| [[*a, *b, *c], [*a, *c, *d]]);
        let sides: Vec<[Vec3; 3]> = sides.map(|t| t.map(corner)).collect();
        Case {
            planes,
            pads: vec![],
            loads: vec![],
            poisson: 0.3,
            space: Space {
                part: with_context(|cx| Triangles::new(sides, (0..12).collect(), cx)).unwrap(),
                at_pads: vec![],
                ends: vec![],
                empty: vec![Arc::new(Region::Body(Body::Box { min, max }))],
                touching: 1e-6,
                grace: 0.0,
                solid: vec![],
                plates: vec![],
                faces: vec![],
            },
        }
    }

    /// Upright struts at these places, 1 thick
    fn upright(at: &[[f64; 2]]) -> Layout {
        Layout {
            joints: at.iter().flat_map(|[x, y]| [[*x, *y, -9.0], [*x, *y, 9.0]]).collect(),
            pads: vec![None; 2 * at.len()],
            bars: (0..at.len()).map(|n| [2 * n, 2 * n + 1]).collect(),
            diameters: vec![1.0; at.len()],
            added: vec![false; at.len()],
        }
    }

    /// Such struts in such a box
    fn points(wide: Vec3, planes: [bool; 3], empty: (Vec3, Vec3), at: &[[f64; 2]]) -> Vec<Vec3> {
        let case = block(wide, planes, empty);
        let all = with_context(|cx| solid(&case, &upright(at), &vec![1.0; 2 * at.len()], cx)).unwrap();
        all.points.into_iter().filter(|p| p[2].abs() < 2.0).collect()
    }

    /// Of the places that are in the part: how far they go along x and y
    fn extent(points: &[Vec3], wide: Vec3) -> [f64; 2] {
        let inside: Vec<Vec3> = points
            .iter()
            .filter(|p| (0..2).all(|d| p[d].abs() <= 0.5 * wide[d] + 1e-9))
            .copied()
            .collect();
        if inside.is_empty() {
            return [0.0; 2];
        }
        let (min, max) = bounds(&inside);
        [max[0] - min[0], max[1] - min[1]]
    }

    const NOWHERE: (Vec3, Vec3) = ([50.0; 3], [51.0; 3]);

    #[test]
    fn no_thin_rim_of_a_strut_stays_at_a_side_or_an_empty_zone() {
        let wide = [20.0; 3];
        let empty = ([-20.0; 3], [-5.0, 20.0, 20.0]);
        for (x, left) in [
            (10.2, 0.0),
            (10.0, 0.5),
            (9.8, 0.7),
            (0.0, 1.0),
            (-4.8, 0.7),
            (-5.2, 0.0),
        ] {
            let found = extent(&points(wide, [false; 3], empty, &[[x, 0.0]]), wide)[0];
            assert!((found - left).abs() < 0.05, "{x}: {found}");
        }
    }

    #[test]
    fn a_strut_in_a_wall_thinner_than_itself_fills_it() {
        for thick in [0.2, 0.4, 0.8] {
            let wide = [thick, 20.0, 20.0];
            let found = extent(&points(wide, [false; 3], NOWHERE, &[[0.0; 2]]), wide)[1];
            assert!(found > 0.9, "{thick}: {found}");
        }
    }

    /// Cut at an edge, where places are as far from one side as from the other
    #[test]
    fn a_symmetric_part_gets_a_symmetric_solid() {
        let all = points([20.0; 3], [true, true, false], NOWHERE, &[[9.4, 9.8]]);
        assert!(!all.is_empty());
        for p in &all {
            for image in [[-p[0], p[1], p[2]], [p[0], -p[1], p[2]], [-p[0], -p[1], p[2]]] {
                let off = all.iter().fold(f64::INFINITY, |off, q| off.min(length(sub(image, *q))));
                assert!(off < 1e-9, "{p:?}: {off}");
            }
        }
    }

    #[test]
    fn a_face_of_several_loads_is_reached_once() {
        let mut case = block([20.0; 3], [false; 3], NOWHERE);
        let top = |x: f64| {
            let corners = vec![[[x, -3.0, 10.0], [x + 3.0, 0.0, 10.0], [x, 3.0, 10.0]]];
            let face = with_context(|cx| Triangles::new(corners, vec![0], cx))
                .unwrap()
                .unwrap();
            (Arc::new(face), true)
        };
        case.space.faces = vec![top(0.0), top(0.0), top(2.0)];
        case.pads = vec![Pad {
            center: [0.0, 0.0, 10.0],
            on: [false; 3],
            held: [false; 6],
            faces: vec![0, 1, 2],
        }];
        let mut layout = upright(&[[1.0, 0.0]]);
        layout.pads[1] = Some(0);
        // The strut, and one bar through each face
        let all = rods(&case, &layout, &[1.0; 2]);
        let ends: Vec<Vec3> = all[1..].iter().map(Rod::to).collect();
        assert_eq!(ends.len(), 2, "{ends:?}");
        assert_eq!(ends[0], [1.0, 0.0, 10.5]);
        assert!(ends[1][0] > 2.0 && ends[1][2] > 10.0, "{ends:?}");
    }
}
