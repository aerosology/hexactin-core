//! The struts as a smooth solid: round bars that flow into each other at the joints and into what stays solid.

use super::frame::{Case, Layout};
use super::region::Region;
use crate::Surface;
use crate::iso::iso_surface_of;
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, dot, length, scale, sub};
use std::sync::{Arc, Mutex};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError};
use topo_core::math::{exp, ln};

/// Cells in the thinnest strut
const CELLS: f64 = 5.0;
/// How far the surface goes around a corner, in diameters of the thinnest strut
const ROUND: f64 = 0.35;
/// How far zones go on beyond the sides of the part, in cells. Enough for the surface not to come back to them.
const BESIDE: f64 = 4.0;
/// How thick a strut is at least where a side of the part or an empty zone cuts it, in diameters of the thinnest strut. A thinner rim would
/// be sharp, carry nothing, and no mesh could follow it.
const RIM: f64 = 0.35;
/// What is farther away than this, in units of the rounding, no longer counts.
const FAR: f64 = 3.0;

struct Rod {
    from: Vec3,
    way: Vec3,
    long: f64,
    /// In the middle
    radius: f64,
    /// At both ends, where a joint is thicker than its struts
    ends: [f64; 2],
}

impl Rod {
    fn widest(&self) -> f64 {
        self.ends.iter().fold(self.radius, |a, b| a.max(*b))
    }

    /// Nearly the distance from its surface, negative inside
    fn distance(&self, p: Vec3) -> f64 {
        let off = sub(p, self.from);
        let at = dot(off, self.way).clamp(0.0, self.long);
        let radius = [at, self.long - at]
            .iter()
            .zip(self.ends)
            .fold(self.radius, |radius, (at, end)| {
                // It thins out within three of its radii, smoothly into the strut.
                let left = (1.0 - at / (3.0 * end).max(f64::MIN_POSITIVE)).max(0.0);
                radius.max(self.radius + (end - self.radius) * left * left)
            });
        length(sub(off, scale(self.way, at))) - radius
    }
}

/// Seen from the middle of the part, without the sides of the part: it still has to be cut with it. `thicker`: for each joint, how many
/// times as thick as its thickest strut it is.
pub fn solid(case: &Case, layout: &Layout, thicker: &[f64], cx: &Context<'_>) -> Result<Surface, JobError> {
    let thinnest = layout.diameters.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    if !(thinnest > 0.0 && thinnest.is_finite()) {
        return bad("there are no struts");
    }
    let (size, round, rim) = (thinnest / CELLS, ROUND * thinnest, RIM * thinnest);
    let touching = case.space.touching;
    let mut radii = vec![0.0f64; layout.joints.len()];
    for ([a, b], d) in layout.bars.iter().zip(&layout.diameters) {
        for j in [*a, *b] {
            radii[j] = radii[j].max(0.5 * d);
        }
    }
    // Only joints that were made thicker widen their thinner struts as well.
    let end = |j: usize, own: f64| if thicker[j] > 1.0 { radii[j] * thicker[j] } else { own };
    let rod = |from: Vec3, to: Vec3, radius: f64, ends: [f64; 2]| {
        let way = sub(to, from);
        let long = length(way);
        Rod {
            from,
            way: scale(way, 1.0 / long.max(f64::MIN_POSITIVE)),
            long,
            radius,
            ends,
        }
    };
    let mut rods = vec![];
    for ([a, b], d) in layout.bars.iter().zip(&layout.diameters) {
        rods.push(rod(
            layout.joints[*a],
            layout.joints[*b],
            0.5 * d,
            [end(*a, 0.5 * d), end(*b, 0.5 * d)],
        ));
    }
    for (j, pad) in layout.pads.iter().enumerate() {
        let Some(pad) = pad else { continue };
        for face in &case.pads[*pad].faces {
            let foot = case.space.faces[*face].0.foot(layout.joints[j]);
            let way = sub(foot, layout.joints[j]);
            let far = length(way);
            if far < 4.0 * radii[j] {
                // Through the face, as it is cut there
                let beyond = add(foot, scale(way, radii[j] / far.max(f64::MIN_POSITIVE)));
                rods.push(rod(layout.joints[j], beyond, radii[j], [radii[j]; 2]));
            }
        }
    }
    let mut all: Vec<Rod> = vec![];
    for image in 0..8 {
        if (0..3).any(|d| image >> d & 1 == 1 && !case.planes[d]) {
            continue;
        }
        let turned = |p: Vec3| [0, 1, 2].map(|d| if image >> d & 1 == 1 { -p[d] } else { p[d] });
        for r in &rods {
            let end = add(r.from, scale(r.way, r.long));
            // One in the plane is its own image.
            if (0..3).all(|d| image >> d & 1 == 0 || r.from[d] != 0.0 || end[d] != 0.0) {
                all.push(Rod {
                    from: turned(r.from),
                    way: turned(r.way),
                    ..*r
                });
            }
        }
    }
    let margin = FAR * round;
    let boxes: Vec<(Vec3, Vec3)> = all
        .iter()
        .map(|r| {
            let (min, max) = bounds(&[r.from, add(r.from, scale(r.way, r.long))]);
            let more = r.widest() + margin;
            (min.map(|x| x - more), max.map(|x| x + more))
        })
        .collect();
    let kept: Vec<&Region> = case
        .space
        .solid
        .iter()
        .map(Arc::as_ref)
        .chain(case.space.plates.iter().map(|plate| &plate.region))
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
        let here: Vec<usize> = (0..all.len()).filter(|r| passes(&boxes[*r])).collect();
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
            let part_of = |off: f64| exp((-off / round * 6.0 / FAR).min(40.0));
            let mut sums = vec![0.0; nx];
            for r in &here {
                for i in columns(&boxes[*r]).into_iter().flatten() {
                    let off = all[*r].distance([node(0, i), y, z]);
                    if off < margin {
                        sums[i] += part_of(off);
                    }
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
                *sum += part_of(*off);
            }
            let distance_of = |sum: f64| -ln(sum.max(f64::MIN_POSITIVE)) * round * FAR / 6.0;
            let is_in = |p: Vec3, (min, max): &(Vec3, Vec3)| (0..3).all(|d| min[d] <= p[d] && p[d] <= max[d]);
            let distance_at = |p: Vec3| {
                let rods = all.iter().zip(&boxes).filter(|(_, around)| is_in(p, around));
                let sum = rods.map(|(rod, _)| part_of(rod.distance(p))).fold(0.0, |a, b| a + b);
                let at = zone_at(p);
                let zones = kept.iter().zip(&zones).filter(|(_, around)| is_in(p, around));
                let nearest = zones
                    .map(|(zone, _)| zone.outside(at).0 - touching)
                    .fold(margin, f64::min);
                distance_of(sum + if nearest < margin { part_of(nearest) } else { 0.0 })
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
                let mut distance = distance_of(*sum);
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
    use super::super::space::Space;
    use super::super::triangles::Triangles;
    use super::*;
    use crate::place::Body;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    /// A box with its middle at the origin, and an empty zone. In it the upright struts at these places, 1 thick.
    fn points(wide: Vec3, planes: [bool; 3], (min, max): (Vec3, Vec3), at: &[[f64; 2]]) -> Vec<Vec3> {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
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
        let case = Case {
            planes,
            pads: vec![],
            loads: vec![],
            poisson: 0.3,
            space: Space {
                part: Triangles::new(sides, (0..12).collect(), &cx).unwrap(),
                at_pads: vec![],
                ends: vec![],
                empty: vec![Arc::new(Region::Body(Body::Box { min, max }))],
                touching: 1e-6,
                grace: 0.0,
                solid: vec![],
                plates: vec![],
                faces: vec![],
            },
        };
        let layout = Layout {
            joints: at.iter().flat_map(|[x, y]| [[*x, *y, -9.0], [*x, *y, 9.0]]).collect(),
            pads: vec![None; 2 * at.len()],
            bars: (0..at.len()).map(|n| [2 * n, 2 * n + 1]).collect(),
            diameters: vec![1.0; at.len()],
            added: vec![false; at.len()],
        };
        let points = solid(&case, &layout, &vec![1.0; 2 * at.len()], &cx).unwrap().points;
        points.into_iter().filter(|p| p[2].abs() < 2.0).collect()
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
}
