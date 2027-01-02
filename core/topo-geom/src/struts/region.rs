//! Regions of space with their distances: triangles, zones, and what is left of zones that overlap.

use super::triangles::{Triangles, image};
use crate::place::Body;
use crate::place::straight::Straight;
use crate::vector::{Vec3, add, bounds, dot, length, scale, sub};
use std::sync::Arc;
use topo_core::job::{Context, JobError};
use topo_core::problem::Zone;

/// Where a place still counts as straight behind a triangle or on its rim, as a share of the distance or the depth
const SLIGHT: f64 = 1e-6;

pub enum Region {
    Body(Body),
    /// At most so far from the triangles
    Behind(Arc<Triangles>, f64),
    /// Only what lies straight behind them up to this depth, as with [`Straight`]. `walls` close it at the rim, if there is one.
    Straight {
        triangles: Triangles,
        depth: f64,
        walls: Option<Triangles>,
    },
    /// Inside of a closed surface
    Inside(Triangles),
    /// The first without the second. Its distances are never too large, except where both end side by side, less than the number apart:
    /// nothing of the first is left there.
    Less(Arc<Region>, Arc<Region>, f64),
    /// All of them together, each with the box around it
    Several(Vec<((Vec3, Vec3), Region)>),
}

/// How far a place is outside of what is round between two centers, with a radius for each, and the slope of that
fn outside_round(p: Vec3, start: Vec3, end: Vec3, radii: [f64; 2]) -> (f64, Vec3) {
    let axis = sub(end, start);
    let long = length(axis);
    let axis = scale(axis, 1.0 / long);
    let along = dot(sub(p, start), axis);
    let out = sub(sub(p, start), scale(axis, along));
    let far = length(out);
    let out = scale(out, 1.0 / far.max(f64::MIN_POSITIVE));
    // From here on only away from the axis and along it
    let narrower = radii[0] - radii[1];
    let slant = (long * long + narrower * narrower).sqrt();
    let normal = [long / slant, narrower / slant];
    let sides = [
        ((far - radii[0]) * normal[0] + along * normal[1], normal),
        (-along, [0.0, -1.0]),
        (along - long, [0.0, 1.0]),
    ];
    let (mut off, mut way) = sides.into_iter().fold(sides[0], |a, b| if b.0 > a.0 { b } else { a });
    if off > 0.0 {
        let share = ((along * normal[0] - (far - radii[0]) * normal[1]) / slant).clamp(0.0, 1.0);
        let nearest = [
            [radii[0] - share * narrower, share * long],
            [far.min(radii[0]), 0.0],
            [far.min(radii[1]), long],
        ];
        let ways = nearest.map(|[a, b]| [far - a, along - b]);
        let square = |w: [f64; 2]| w[0] * w[0] + w[1] * w[1];
        way = ways
            .into_iter()
            .fold(ways[0], |a, b| if square(b) < square(a) { b } else { a });
        off = square(way).sqrt();
        way = way.map(|w| w / off.max(f64::MIN_POSITIVE));
    }
    (off, add(scale(out, way[0]), scale(axis, way[1])))
}

/// How far a place is outside of a body
pub fn outside(body: &Body, p: Vec3) -> f64 {
    Region::Body(*body).outside(p).0
}

impl Region {
    /// What lies straight behind triangles of a surface whose largest coordinate is `largest`. Each piece that hangs together counts for
    /// itself, since a place beside one may lie behind another that is further away.
    pub fn straight(triangles: &Triangles, depth: f64, largest: f64, cx: &Context<'_>) -> Result<Self, JobError> {
        let corners = |t: u32| triangles.corners[t as usize];
        let count = triangles.corners.len();
        let of = Straight::new(count, &corners, &triangles.tree, depth, largest, cx)?;
        let mut all = vec![];
        for (own, walls) in of.pieces() {
            let numbers = own.iter().map(|t| triangles.ids[*t as usize]).collect();
            let ids = (0..walls.len() as u32).collect();
            let own = Triangles::new(own.into_iter().map(corners).collect(), numbers, cx)?;
            if let Some(triangles) = own {
                all.push(Self::Straight {
                    triangles,
                    depth,
                    walls: Triangles::new(walls, ids, cx)?,
                });
            }
        }
        Ok(Self::several(all))
    }

    fn several(all: Vec<Self>) -> Self {
        Self::Several(all.into_iter().map(|region| (region.bounds(0.0), region)).collect())
    }

    /// A place on each of its pieces
    pub fn places(&self) -> Vec<Vec3> {
        match self {
            Self::Several(all) => all.iter().flat_map(|(_, region)| region.places()).collect(),
            Self::Straight { triangles, .. } => vec![triangles.any()],
            _ => vec![],
        }
    }

    /// A box around all that is at most `beside` from it
    pub fn bounds(&self, beside: f64) -> (Vec3, Vec3) {
        let (min, max, more) = match self {
            Self::Less(of, ..) => return of.bounds(beside),
            Self::Body(Body::Box { min, max }) => (*min, *max, 0.0),
            Self::Body(Body::Cylinder { from, to, radius }) => {
                let (min, max) = bounds(&[*from, *to]);
                (min, max, *radius)
            }
            Self::Body(Body::Cone { from, to, radii }) => {
                let (min, max) = bounds(&[*from, *to]);
                (min, max, radii[0].max(radii[1]))
            }
            Self::Inside(triangles) => {
                let (min, max) = triangles.bounds();
                (min, max, 0.0)
            }
            Self::Behind(triangles, depth) => {
                let (min, max) = triangles.bounds();
                (min, max, *depth)
            }
            Self::Straight { triangles, depth, .. } => {
                let (min, max) = triangles.bounds();
                (min, max, *depth)
            }
            Self::Several(all) => {
                let corners: Vec<Vec3> = all.iter().flat_map(|((min, max), _)| [*min, *max]).collect();
                let (min, max) = bounds(&corners);
                (min, max, 0.0)
            }
        };
        (min.map(|x| x - more - beside), max.map(|x| x + more + beside))
    }

    /// Positive outside, with its slope
    pub fn outside(&self, p: Vec3) -> (f64, Vec3) {
        let from = |way: Vec3, less: f64| {
            let far = length(way);
            (far - less, scale(way, 1.0 / far.max(f64::MIN_POSITIVE)))
        };
        match self {
            Self::Behind(triangles, depth) => triangles
                .nearest(p, &[], f64::INFINITY)
                .map_or((f64::INFINITY, [0.0; 3]), |(_, way, _)| from(way, *depth)),
            Self::Straight {
                triangles,
                depth,
                walls,
            } => {
                let Some((far, way, normal)) = triangles.nearest(p, &[], f64::INFINITY) else {
                    return (f64::INFINITY, [0.0; 3]);
                };
                let height = -dot(way, normal);
                if height < -SLIGHT * depth {
                    return from(way, 0.0);
                }
                let wall = walls.as_ref().and_then(|walls| walls.nearest(p, &[], f64::INFINITY));
                let Some((room, way_in, inward)) = wall else {
                    return from(way, *depth);
                };
                let is_on_rim = || {
                    let walls = walls.as_ref();
                    walls.is_some_and(|walls| walls.within(sub(p, way), SLIGHT * depth))
                };
                if height < (1.0 - SLIGHT) * far && is_on_rim() {
                    from(way_in, 0.0)
                } else if depth - far < room {
                    from(way, *depth)
                } else if room > SLIGHT * depth {
                    (-room, scale(way_in, -1.0 / room))
                } else {
                    (-room, scale(inward, -1.0))
                }
            }
            Self::Body(Body::Box { min, max }) => {
                let beyond = [0, 1, 2].map(|d| (min[d] - p[d]).max(p[d] - max[d]));
                let side = |d: usize| if p[d] - max[d] > min[d] - p[d] { 1.0 } else { -1.0 };
                if beyond.iter().any(|b| *b > 0.0) {
                    return from([0, 1, 2].map(|d| side(d) * beyond[d].max(0.0)), 0.0);
                }
                let d = (0..3).fold(0, |a, b| if beyond[b] > beyond[a] { b } else { a });
                let mut slope = [0.0; 3];
                slope[d] = side(d);
                (beyond[d], slope)
            }
            Self::Body(Body::Cylinder { from, to, radius }) => outside_round(p, *from, *to, [*radius; 2]),
            Self::Body(Body::Cone { from, to, radii }) => outside_round(p, *from, *to, *radii),
            Self::Inside(triangles) => triangles
                .inside(p, &[], f64::INFINITY)
                .map_or((f64::INFINITY, [0.0; 3]), |(room, slope)| (-room, scale(slope, -1.0))),
            Self::Less(of, without, apart) => {
                let (own, (off, slope)) = (of.outside(p), without.outside(p));
                if own.0.abs() <= *apart && off.abs() <= *apart && dot(own.1, slope) > 0.5 {
                    return (2.0 * apart, own.1);
                }
                if -off > own.0 { (-off, scale(slope, -1.0)) } else { own }
            }
            Self::Several(all) => all
                .iter()
                .fold((f64::INFINITY, [0.0; 3]), |best, ((min, max), region)| {
                    let beyond = [0, 1, 2].map(|d| (min[d] - p[d]).max(p[d] - max[d]).max(0.0));
                    if length(beyond) > best.0.max(0.0) {
                        return best;
                    }
                    let own = region.outside(p);
                    if own.0 < best.0 { own } else { best }
                }),
        }
    }
    fn mirrored(&self, axis: usize, cx: &Context<'_>) -> Result<Self, JobError> {
        let turned = |p: &Vec3| image(axis, *p);
        Ok(match self {
            Self::Body(Body::Box { min, max }) => {
                let (min, max) = bounds(&[turned(min), turned(max)]);
                Self::Body(Body::Box { min, max })
            }
            Self::Body(Body::Cylinder { from, to, radius }) => Self::Body(Body::Cylinder {
                from: turned(from),
                to: turned(to),
                radius: *radius,
            }),
            Self::Body(Body::Cone { from, to, radii }) => Self::Body(Body::Cone {
                from: turned(from),
                to: turned(to),
                radii: *radii,
            }),
            Self::Inside(triangles) => Self::Inside(triangles.mirrored(axis, cx)?),
            Self::Behind(triangles, depth) => Self::Behind(Arc::new(triangles.mirrored(axis, cx)?), *depth),
            Self::Straight {
                triangles,
                depth,
                walls,
            } => Self::Straight {
                triangles: triangles.mirrored(axis, cx)?,
                depth: *depth,
                walls: walls.as_ref().map(|walls| walls.mirrored(axis, cx)).transpose()?,
            },
            Self::Less(of, without, apart) => Self::Less(
                Arc::new(of.mirrored(axis, cx)?),
                Arc::new(without.mirrored(axis, cx)?),
                *apart,
            ),
            Self::Several(all) => {
                let all: Result<_, _> = all.iter().map(|(_, region)| region.mirrored(axis, cx)).collect();
                Self::several(all?)
            }
        })
    }

    /// Whether it is the same as the other one, up to `off`. May be false for two that only consist of other parts.
    pub(super) fn is_like(&self, other: &Self, off: f64) -> bool {
        let near = |a: &Vec3, b: &Vec3| length(sub(*a, *b)) <= off;
        let same = |a: f64, b: f64| (a - b).abs() <= off;
        match (self, other) {
            (Self::Body(Body::Box { min, max }), Self::Body(Body::Box { min: from, max: to })) => {
                near(min, from) && near(max, to)
            }
            (
                Self::Body(Body::Cylinder { from, to, radius }),
                Self::Body(Body::Cylinder {
                    from: a,
                    to: b,
                    radius: r,
                }),
            ) => same(*radius, *r) && (near(from, a) && near(to, b) || near(from, b) && near(to, a)),
            (
                Self::Body(Body::Cone { from, to, radii }),
                Self::Body(Body::Cone {
                    from: a,
                    to: b,
                    radii: [r, s],
                }),
            ) => {
                let fits = |from, to, [p, q]: [f64; 2]| near(from, a) && near(to, b) && same(p, *r) && same(q, *s);
                fits(from, to, *radii) || fits(to, from, [radii[1], radii[0]])
            }
            (Self::Inside(one), Self::Inside(two)) => one.is_like(two, off),
            (Self::Behind(one, depth), Self::Behind(two, other)) => same(*depth, *other) && one.is_like(two, off),
            (
                Self::Straight { triangles, depth, .. },
                Self::Straight {
                    triangles: two,
                    depth: other,
                    ..
                },
            ) => same(*depth, *other) && triangles.is_like(two, off),
            (Self::Less(of, without, _), Self::Less(other, less, _)) => {
                of.is_like(other, off) && without.is_like(less, off)
            }
            (Self::Several(all), Self::Several(others)) => {
                let has = |(_, one): &(_, Self)| others.iter().any(|(_, other)| one.is_like(other, off));
                all.len() == others.len() && all.iter().all(has)
            }
            _ => false,
        }
    }
}

/// What lies straight behind a loaded face, so that struts that end there hold each other
pub struct Plate {
    pub triangles: Arc<Triangles>,
    pub depth: f64,
    pub region: Region,
    largest: f64,
}

impl Plate {
    /// `largest`: as in [`Region::straight`]
    pub fn new(triangles: Arc<Triangles>, depth: f64, largest: f64, cx: &Context<'_>) -> Result<Self, JobError> {
        Ok(Self {
            region: Region::straight(&triangles, depth, largest, cx)?,
            triangles,
            depth,
            largest,
        })
    }

    pub fn deepen(&mut self, depth: f64, cx: &Context<'_>) -> Result<(), JobError> {
        self.region = Region::straight(&self.triangles, depth, self.largest, cx)?;
        self.depth = depth;
        Ok(())
    }
}

/// Zones of one kind never overlap those of the other: what counts has been taken away from the rest.
#[derive(Default)]
pub struct Zones {
    pub solid: Vec<Arc<Region>>,
    pub empty: Vec<Arc<Region>>,
    /// What is less than this apart touches.
    pub touching: f64,
}

fn cut(all: &mut Vec<Arc<Region>>, by: &Arc<Region>, touching: f64) {
    let (min, max) = by.bounds(0.0);
    for before in all {
        let (from, to) = before.bounds(0.0);
        if (0..3).all(|d| min[d] < to[d] && from[d] < max[d]) {
            *before = Arc::new(Region::Less(before.clone(), by.clone(), touching));
        }
    }
}

impl Zones {
    /// Where several overlap, the last one counts.
    pub fn add(&mut self, region: Region, zone: Zone) {
        let region = Arc::new(region);
        if zone != Zone::Solid {
            cut(&mut self.solid, &region, self.touching);
        }
        if zone != Zone::Void {
            cut(&mut self.empty, &region, self.touching);
        }
        match zone {
            Zone::Solid => self.solid.push(region),
            Zone::Void => self.empty.push(region),
            Zone::Free => {}
        }
    }

    /// A zone counts for its image across a plane of symmetry as well, solid before void, as in the optimization
    /// ([`join_zones`](topo_core::symmetry::Symmetry::join_zones)). One that is its own image up to `off` gets none.
    pub fn mirror(&mut self, axis: usize, off: f64, cx: &Context<'_>) -> Result<(), JobError> {
        let images = |all: &[Arc<Region>]| -> Result<Vec<Arc<Region>>, JobError> {
            let mut new = vec![];
            for region in all {
                let image = region.mirrored(axis, cx)?;
                if !all.iter().any(|known| known.is_like(&image, off)) {
                    new.push(Arc::new(image));
                }
            }
            Ok(new)
        };
        let (solid, mut empty) = (images(&self.solid)?, images(&self.empty)?);
        solid.iter().for_each(|zone| cut(&mut self.empty, zone, self.touching));
        self.solid.iter().for_each(|zone| cut(&mut empty, zone, self.touching));
        self.solid.extend(solid);
        self.empty.extend(empty);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Surface;
    use crate::vector::cross;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    #[test]
    fn distances_to_round_bodies_are_exact() {
        let (from, to) = ([1.0, 2.0, 3.0], [3.0, 1.0, 7.0]);
        let axis = scale(sub(to, from), 1.0 / length(sub(to, from)));
        let u = cross(axis, [0.0, 1.0, 0.0]);
        let u = scale(u, 1.0 / length(u));
        let v = cross(axis, u);
        for radii in [[1.5, 0.5], [0.0, 2.0], [1.0, 1.0]] {
            // Places all over its surface
            let mut on = vec![];
            for turn in 0..180 {
                let angle = f64::from(turn) * std::f64::consts::PI / 90.0;
                let out = add(scale(u, angle.cos()), scale(v, angle.sin()));
                for k in 0..=100 {
                    let t = f64::from(k) / 100.0;
                    let center = add(from, scale(sub(to, from), t));
                    on.push(add(center, scale(out, radii[0] + t * (radii[1] - radii[0]))));
                    on.push(add(from, scale(out, t * radii[0])));
                    on.push(add(to, scale(out, t * radii[1])));
                }
            }
            let body = Region::Body(Body::Cone { from, to, radii });
            for n in 0..200 {
                let p = [5, 7, 11].map(|m| f64::from(n * m % 41) / 41.0 * 10.0 - 2.0);
                let nearest = on.iter().fold(f64::INFINITY, |least, q| least.min(length(sub(p, *q))));
                let (off, slope) = body.outside(p);
                assert!((off.abs() - nearest).abs() < 0.05, "{radii:?} {p:?}: {off}, {nearest}");
                assert!((length(slope) - 1.0).abs() < 1e-9);
                let beside = body.outside(add(p, scale(slope, 1e-6))).0;
                assert!(
                    (beside - off - 1e-6).abs() < 1e-8 || off.abs() < 1e-6,
                    "{radii:?} {p:?}"
                );
            }
        }
    }

    #[test]
    fn a_closed_surface_is_a_body_whichever_way_it_looks() {
        let points = (0..8)
            .map(|n| [0, 1, 2].map(|d| f64::from((d + 1) * (n >> d & 1))))
            .collect();
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let sides = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let triangles: Vec<[u32; 3]> = sides
            .iter()
            .flat_map(|[a, b, c, d]| [[*a, *b, *c], [*a, *c, *d]])
            .collect();
        let inwards = triangles.iter().map(|[a, b, c]| [*a, *c, *b]).collect();
        let known = Region::Body(Body::Box {
            min: [0.0; 3],
            max: [1.0, 2.0, 3.0],
        });
        for triangles in [triangles, inwards] {
            let surface = Surface {
                points: Vec::clone(&points),
                triangles,
            };
            let own = Triangles::closed(&surface, [0.0; 3], &cx).unwrap().unwrap();
            let own = Region::Inside(own);
            for n in 0..200 {
                let p = [5, 7, 11].map(|m| f64::from(n * m % 41) / 41.0 * 5.0 - 1.0);
                let (a, b) = (own.outside(p).0, known.outside(p).0);
                assert!((a - b).abs() < 1e-12, "{p:?}: {a}, {b}");
            }
        }
    }

    /// A corner cut off a box, whose slanted side is far from much of its own box
    #[test]
    fn only_places_close_to_a_side_have_an_image() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let surface = Surface {
            points: vec![[0.0; 3], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        };
        let own = Triangles::closed(&surface, [0.0; 3], &cx).unwrap().unwrap();
        let mut close = 0;
        for n in 0..400 {
            let p = [5, 7, 11].map(|m| f64::from(n * m % 41) / 41.0 * 14.0 - 2.0);
            let on = own.foot(p);
            let has_image = !own.contains(p) && length(sub(p, on)) <= 1.5;
            let expected = if has_image { sub(scale(on, 2.0), p) } else { p };
            assert!(length(sub(own.image_within(p, 1.5, 0.0), expected)) < 1e-12, "{p:?}");
            close += usize::from(has_image);
        }
        assert!(close > 20);
    }

    #[test]
    fn the_last_of_overlapping_zones_counts() {
        let zones = [
            ([0.0, 6.0], Zone::Void),
            ([1.0, 3.0], Zone::Solid),
            ([2.0, 4.0], Zone::Free),
            ([3.5, 8.0], Zone::Solid),
            ([5.0, 7.0], Zone::Void),
        ];
        let mut all = Zones::default();
        for ([from, to], zone) in zones {
            let (min, max) = ([from, 0.0, 0.0], [to, 1.0, 1.0]);
            all.add(Region::Body(Body::Box { min, max }), zone);
        }
        for n in 0..90 {
            let x = 0.1 * f64::from(n) + 0.05;
            let last = zones.iter().rfind(|([from, to], _)| *from < x && x < *to);
            let last = last.map_or(Zone::Free, |(_, zone)| *zone);
            let within = |all: &[Arc<Region>]| all.iter().any(|zone| zone.outside([x, 0.5, 0.5]).0 < 0.0);
            assert_eq!(within(&all.solid), last == Zone::Solid, "{x}");
            assert_eq!(within(&all.empty), last == Zone::Void, "{x}");
        }
    }

    #[test]
    fn a_zone_counts_for_its_image_solid_before_void() {
        let zones = [
            ([1.0, 3.0], Zone::Solid),
            ([-4.0, -2.0], Zone::Void),
            ([5.0, 6.0], Zone::Void),
            ([-6.0, -5.0], Zone::Void),
            ([-8.0, -7.0], Zone::Void),
        ];
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let mut all = Zones::default();
        for ([from, to], zone) in zones {
            let (min, max) = ([from, 0.0, 0.0], [to, 1.0, 1.0]);
            all.add(Region::Body(Body::Box { min, max }), zone);
        }
        all.mirror(0, 1e-6, &cx).unwrap();
        // The third and the fourth are images of each other already.
        assert_eq!((all.solid.len(), all.empty.len()), (2, 6));
        for n in -90..90 {
            let x = 0.1 * f64::from(n) + 0.05;
            let is = |zone: Zone| {
                let own = zones.iter().filter(|(_, z)| *z == zone);
                own.into_iter()
                    .any(|([from, to], _)| [x, -x].iter().any(|x| from < x && x < to))
            };
            let within = |all: &[Arc<Region>]| all.iter().any(|zone| zone.outside([x, 0.5, 0.5]).0 < 0.0);
            assert_eq!(within(&all.solid), is(Zone::Solid), "{x}");
            assert_eq!(within(&all.empty), is(Zone::Void) && !is(Zone::Solid), "{x}");
        }
    }

    /// Two squares at different heights that look up, side by side. Behind the upper one lies what is beside the lower one.
    #[test]
    fn straight_behind_a_step_counts_what_is_behind_either_side() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let square = |x: f64, z: f64| {
            let [a, b, c, d] = [[x, 0.0, z], [x + 10.0, 0.0, z], [x + 10.0, 9.0, z], [x, 9.0, z]];
            [[a, b, c], [a, c, d]]
        };
        let corners = [square(0.0, 10.0), square(10.0, 7.0)].concat();
        let triangles = Triangles::new(corners, (0..4).collect(), &cx).unwrap().unwrap();
        let all = Region::straight(&triangles, 6.0, 20.0, &cx).unwrap();
        assert_eq!(all.places().len(), 2);
        for n in 0..400 {
            let [x, y, z] = [5, 7, 11].map(|m| f64::from(n * m % 41) / 41.0 * 24.0 - 2.0);
            let top = if x < 10.0 { 10.0 } else { 7.0 };
            let expected = 0.0 < x && x < 20.0 && 0.0 < y && y < 9.0 && top - 6.0 < z && z < top;
            let found = all.outside([x, y, z]).0 < 0.0;
            assert_eq!(found, expected, "{x} {y} {z}");
        }
    }

    /// Two walls of a pocket that meet at a corner of the material
    #[test]
    fn straight_behind_a_bend_ends_where_its_faces_end() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let wall = |a: Vec3, b: Vec3| {
            let [up, over] = [a, b].map(|p| add(p, [0.0, 0.0, 30.0]));
            [[a, b, over], [a, over, up]]
        };
        let corners = [
            wall([0.0, 30.0, 0.0], [0.0; 3]).map(|t| [t[0], t[2], t[1]]),
            wall([0.0; 3], [30.0, 0.0, 0.0]).map(|t| [t[0], t[2], t[1]]),
        ];
        let triangles = Triangles::new(corners.concat(), (0..4).collect(), &cx)
            .unwrap()
            .unwrap();
        let region = Region::straight(&triangles, 10.0, 30.0, &cx).unwrap();
        for height in [-1.0, -0.1, 0.1, 1.0] {
            let found = region.outside([-5.0, -5.0, height]).0;
            assert!((found + height).abs() < 0.02, "{height}: {found}");
        }
    }

    #[test]
    fn straight_behind_a_square_is_a_box_and_around_a_hole_a_tube() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let straight = |corners: Vec<[Vec3; 3]>, depth: f64| {
            let ids = (0..corners.len() as u32).collect();
            let triangles = Triangles::new(corners, ids, &cx).unwrap().unwrap();
            Region::straight(&triangles, depth, 10.0, &cx).unwrap()
        };
        let [a, b, c, d] = [[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [1.0, 2.0, 3.0], [0.0, 2.0, 3.0]];
        let own = straight(vec![[a, b, c], [a, c, d]], 3.0);
        let known = Region::Body(Body::Box {
            min: [0.0; 3],
            max: [1.0, 2.0, 3.0],
        });
        let images = [&own, &known].map(|region| region.mirrored(1, &cx).unwrap());
        for n in 0..400 {
            let p = [5, 7, 11].map(|m| f64::from(n * m % 41) / 41.0 * 5.0 - 1.0);
            let (found, slope) = own.outside(p);
            let mut exact = known.outside(p).0;
            if exact < 0.0 {
                // The face itself is no border.
                exact = [p[0], 1.0 - p[0], p[1], 2.0 - p[1], p[2]]
                    .iter()
                    .fold(f64::NEG_INFINITY, |a, x| a.max(-x));
            }
            assert!((found - exact).abs() < 1e-9, "{p:?}: {found}, {exact}");
            let beside = own.outside(add(p, scale(slope, 1e-6))).0;
            assert!((beside - found - 1e-6).abs() < 1e-8, "{p:?}");
            let q = image(1, p);
            assert!((images[0].outside(q).0 - found).abs() < 1e-9, "{q:?}");
        }

        // A hole of radius 2 along z, 3 long, that looks at its axis
        let on = |n: u32, z: f64| {
            let angle = std::f64::consts::TAU * f64::from(n) / 48.0;
            [2.0 * angle.cos(), 2.0 * angle.sin(), z]
        };
        let sides = (0..48).flat_map(|n| {
            let [a, b, c, d] = [on(n, 0.0), on(n + 1, 0.0), on(n + 1, 3.0), on(n, 3.0)];
            [[a, c, b], [a, d, c]]
        });
        let tube = straight(sides.collect(), 1.0);
        for n in 0..400 {
            let turn = f64::from(n * 7 % 41);
            let (far, z) = (
                2.05 + f64::from(n * 5 % 37) / 37.0 * 2.0,
                f64::from(n * 11 % 43) / 43.0 * 5.0 - 1.0,
            );
            let (out, along) = (far - 3.0, (-z).max(z - 3.0));
            let exact = if out > 0.0 && along > 0.0 {
                out.hypot(along)
            } else {
                out.max(along)
            };
            let found = tube.outside([far * turn.cos(), far * turn.sin(), z]).0;
            assert!((found - exact).abs() < 0.03, "{far} {z}: {found}, {exact}");
        }
    }
}
