//! Struts read off the result of an optimization: the lines through its middle, straightened.

use super::frame::{Case, Layout};
use super::pads::{Part, Solid, find, on_planes};
use super::search::tidy;
use super::thin::{Kind, thin};
use super::whole::{on_plane_between, turned_here};
use crate::memory::push;
use crate::scan::bad;
use crate::vector::{Vec3, add, dot, length, scale, sub};
use std::sync::Mutex;
use topo_core::job::{Context, JobError};
use topo_core::math::powi;

/// A line may be so far from a straight strut, and joints so close to each other and to a plane of symmetry, in diameters.
const STRAIGHT: f64 = 0.5;
const CLOSE: f64 = 1.3;
const ON_PLANE: f64 = 0.7;
/// An optimization makes no strut thinner than so many cells.
const LEAST: f64 = 3.0;

/// How well struts stand for a result
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    /// Share of its material that lies in the struts or their ends
    pub covered: f64,
    /// Length of the struts in diameters, the mean over their volume
    pub slender: f64,
    /// Their thickness in cells, the median. An optimization with two or less has often left out struts for lack of material or cells.
    pub across: f64,
}

impl Quality {
    /// Whether it is made of struts at all
    pub fn is_good(&self) -> bool {
        self.covered >= 0.8 && self.slender >= 3.0
    }
}

pub struct Struts {
    pub case: Case,
    pub layout: Layout,
    /// Of the part: the origin of the layout
    pub middle: Vec3,
    pub quality: Quality,
    /// Of the material: forces in the case are divided by it.
    pub young: f64,
    /// Where each pad has its cubes
    pads: Vec<(Vec3, usize)>,
    /// The farthest that a strut may end from one of them
    reach: f64,
}

impl Struts {
    /// The pad that a strut ends on if it ends there
    fn pad_at(&self, p: Vec3) -> Option<usize> {
        let space = &self.case.space;
        let is_in = |pad: usize| space.is_in_end(p, pad, space.touching);
        let is_in: Vec<bool> = (0..self.case.pads.len()).map(is_in).collect();
        let all = self.pads.iter().map(|(at, pad)| (length(sub(*at, p)), *pad));
        // Pads can share a plate or a zone.
        let all = all.filter(|(far, pad)| *far <= self.reach || is_in[*pad]);
        all.reduce(|a, b| if b.0 < a.0 { b } else { a }).map(|(_, pad)| pad)
    }

    /// Takes other struts for the whole part instead of those of the result, such as some that the user has drawn or removed.
    /// Their joints are in the place of the part.
    pub fn with(mut self, mut whole: Layout) -> Result<Self, JobError> {
        let known = |bar: &[usize; 2]| bar.iter().all(|j| *j < whole.joints.len()) && bar[0] != bar[1];
        if !whole.joints.as_flattened().iter().all(|x| x.is_finite()) || !whole.bars.iter().all(known) {
            return bad("a strut needs two joints that exist");
        }
        whole.joints.iter_mut().for_each(|p| *p = sub(*p, self.middle));
        whole.pads = vec![None; whole.joints.len()];
        // A strut may end anywhere on another one.
        for j in 0..whole.joints.len() {
            let at = whole.joints[j];
            let on = |b: &usize| {
                let [from, to] = whole.bars[*b].map(|j| whole.joints[j]);
                let radius = 0.5 * whole.diameters[*b];
                let apart = length(sub(at, from)).min(length(sub(at, to)));
                !whole.bars[*b].contains(&j) && apart > radius && from_line(at, from, to).0 < radius
            };
            if let Some(b) = (0..whole.bars.len()).find(on) {
                let on_it = whole.divide(b, at);
                whole.replace(on_it, j);
            }
        }
        let planes = self.case.planes;
        let near = 1e-6 * self.reach;
        // Those in the computed share; what goes through a plane is cut there.
        let share = folded(&turned_here(&whole, planes, near), planes, near);
        let mut share = share.compact();
        share.pads = share.joints.iter().map(|p| self.pad_at(*p)).collect();
        let layout = tidy(&self.case, share);
        joins_all(&layout, &self.case)?;
        self.layout = layout;
        Ok(self)
    }
}

/// Lines between points, from which the struts come.
#[derive(Default)]
struct Lines {
    places: Vec<Vec3>,
    pads: Vec<Option<usize>>,
    /// Half the thickness of the result there
    radii: Vec<f64>,
    next: Vec<Vec<usize>>,
}

impl Lines {
    fn add(&mut self, place: Vec3, pad: Option<usize>, radius: f64) -> Result<usize, JobError> {
        push(&mut self.places, place)?;
        push(&mut self.pads, pad)?;
        push(&mut self.radii, radius)?;
        push(&mut self.next, vec![])?;
        Ok(self.places.len() - 1)
    }

    fn join(&mut self, a: usize, b: usize) {
        self.next[a].push(b);
        self.next[b].push(a);
    }

    /// Of the cubes that are left, each joined with those around it and with the pads it touches
    fn new(solid: &Solid, depths: &[u16], cx: &Context<'_>) -> Result<Self, JobError> {
        let cubes = &solid.cubes;
        let mut lines = Self::default();
        let own: Vec<usize> = (0..cubes.kinds.len())
            .filter(|n| cubes.kinds[*n] == Kind::Solid)
            .collect();
        for n in &own {
            // The depth counts from the middle of the first empty cube.
            lines.add(solid.place(*n), None, solid.edge * (f64::from(depths[*n]) / 3.0 - 0.5))?;
        }
        cx.check_cancelled()?;
        for (i, n) in own.iter().enumerate() {
            let mut touched: Vec<(f64, usize, usize)> = vec![];
            for m in cubes.around(*n) {
                match cubes.kinds[m] {
                    Kind::Solid if m > *n => {
                        if let Ok(j) = own.binary_search(&m) {
                            lines.join(i, j);
                        }
                    }
                    Kind::Fixed => {
                        let at = solid.pad_of.binary_search_by_key(&(m as u32), |(n, _)| *n);
                        let far = length(sub(solid.place(*n), solid.place(m)));
                        // A pad beyond a plane only ends a line that is left out anyway.
                        let pad = at.ok().and_then(|at| solid.pad_of[at].1).unwrap_or(usize::MAX);
                        match touched.iter_mut().find(|t| t.1 == pad) {
                            Some(known) if far < known.0 => *known = (far, pad, m),
                            Some(_) => {}
                            None => touched.push((far, pad, m)),
                        }
                    }
                    _ => {}
                }
            }
            for (_, pad, m) in touched {
                let end = lines.add(solid.place(m), Some(pad), lines.radii[i])?;
                lines.join(i, end);
            }
        }
        // Of three cubes that all touch, the longest way goes.
        let mut long: Vec<(usize, usize)> = (0..lines.next.len())
            .flat_map(|a| lines.next[a].iter().filter(move |b| a < **b).map(move |b| (a, *b)))
            .collect();
        let far = |(a, b): &(usize, usize)| length(sub(lines.places[*a], lines.places[*b]));
        long.sort_by(|a, b| far(b).total_cmp(&far(a)).then(a.cmp(b)));
        for (a, b) in long {
            if lines.next[a].iter().any(|c| lines.next[b].contains(c)) {
                lines.next[a].retain(|c| *c != b);
                lines.next[b].retain(|c| *c != a);
            }
        }
        Ok(lines)
    }

    fn is_joint(&self, n: usize) -> bool {
        self.next[n].len() != 2 || self.pads[n].is_some()
    }

    /// Every way between two joints. A ring without one joins nothing.
    fn ways(&self) -> Vec<Vec<usize>> {
        let mut ways = vec![];
        let mut follow = |from: usize, to: usize, is_end: &dyn Fn(usize) -> bool| {
            let mut way = vec![from, to];
            while let [.., before, last] = way[..]
                && !is_end(last)
            {
                let Some(next) = self.next[last].iter().find(|n| **n != before) else {
                    break;
                };
                way.push(*next);
            }
            ways.push(way);
        };
        for a in (0..self.places.len()).filter(|a| self.is_joint(*a)) {
            for b in &self.next[a] {
                follow(a, *b, &|n| self.is_joint(n));
            }
        }
        // Each was found from both ends.
        ways.retain(|way| {
            let (first, last) = (way[0], way[way.len() - 1]);
            (first, way[1]) <= (last, way[way.len() - 2])
        });
        ways
    }

    /// The points of a way that straight struts need to stay near it
    fn corners(&self, way: &[usize], off: f64, to: &mut Vec<usize>) {
        let (first, last) = (self.places[way[0]], self.places[way[way.len() - 1]]);
        let furthest = (1..way.len() - 1).map(|k| (from_line(self.places[way[k]], first, last).0, k));
        match furthest.fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a }) {
            (far, k) if far > off => {
                self.corners(&way[..=k], off, to);
                self.corners(&way[k..], off, to);
            }
            _ => to.push(way[way.len() - 1]),
        }
    }
}

/// How far a place is from a line, and where along it
pub fn from_line(p: Vec3, a: Vec3, b: Vec3) -> (f64, f64) {
    let way = sub(b, a);
    let long = dot(way, way);
    let t = if long > 0.0 {
        (dot(sub(p, a), way) / long).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (length(sub(p, add(a, scale(way, t)))), t)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// The part of the layout on the computed side of each plane. Joints at most `near` away from one move onto it.
pub(super) fn folded(layout: &Layout, planes: [bool; 3], near: f64) -> Layout {
    let mut share = layout.clone();
    for p in &mut share.joints {
        let on = [0, 1, 2].map(|d| planes[d] && p[d].abs() <= near);
        *p = on_planes(*p, on);
    }
    for d in (0..3).filter(|d| planes[*d]) {
        let known = share.joints.len();
        for b in 0..share.bars.len() {
            let [x, y] = share.bars[b];
            let (p, q) = (share.joints[x], share.joints[y]);
            if p[d] * q[d] < 0.0 {
                let middle = on_plane_between(p, q, d);
                // A strut and its image across another plane meet this one at the same place.
                let is_there = |j: &usize| share.pads[*j].is_none() && length(sub(share.joints[*j], middle)) <= near;
                let there = (known..share.joints.len()).find(is_there);
                let there = there.unwrap_or_else(|| {
                    share.joints.push(middle);
                    share.pads.push(None);
                    share.joints.len() - 1
                });
                share.bars[b] = [if p[d] > 0.0 { x } else { y }, there];
            }
        }
        let beyond: Vec<bool> = share.joints.iter().map(|p| p[d] < 0.0).collect();
        let keep: Vec<bool> = share.bars.iter().map(|[a, b]| !beyond[*a] && !beyond[*b]).collect();
        share.keep_bars(&keep);
    }
    share
}

/// Joins joints that are closer than `near` along a strut or on a pad, the closest first.
fn merge(layout: &mut Layout, planes: [bool; 3], near: f64, cx: &Context<'_>) -> Result<(), JobError> {
    let closer = |a: &(f64, [usize; 2]), b: &(f64, [usize; 2])| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    // Joints on pads stay where they are. The closest pair comes last here.
    let mut on_pads = vec![];
    for a in 0..layout.joints.len() {
        cx.check_cancelled()?;
        for b in (0..a).filter(|b| layout.pads[a].is_some() && layout.pads[*b] == layout.pads[a]) {
            let far = length(sub(layout.joints[a], layout.joints[b]));
            if far < near {
                push(&mut on_pads, (far, [b, a]))?;
            }
        }
    }
    on_pads.sort_by(|a, b| closer(b, a));
    loop {
        cx.check_cancelled()?;
        let is_gone = |(_, pair): &(f64, [usize; 2])| pair.iter().any(|j| layout.pads[*j].is_none());
        while on_pads.last().is_some_and(is_gone) {
            on_pads.pop();
        }
        let may = |[a, b]: &[usize; 2]| {
            a != b && (layout.pads[*a].is_none() || layout.pads[*b].is_none() || layout.pads[*a] == layout.pads[*b])
        };
        let along = layout.bars.iter().filter(|bar| may(bar));
        let along = along.map(|[a, b]| (length(sub(layout.joints[*a], layout.joints[*b])), [*a, *b]));
        let all = along.filter(|(far, _)| *far < near).chain(on_pads.last().copied());
        let Some((_, [a, b])) = all.min_by(closer) else {
            return Ok(());
        };
        let (a, b) = if layout.pads[b].is_some() && layout.pads[a].is_none() {
            (b, a)
        } else {
            (a, b)
        };
        if layout.pads[a].is_none() {
            let (p, q) = (layout.joints[a], layout.joints[b]);
            let on = [0, 1, 2].map(|d| planes[d] && (p[d] == 0.0 || q[d] == 0.0));
            layout.joints[a] = on_planes(scale(add(p, q), 0.5), on);
        }
        // Out of the way of the search for pairs
        layout.pads[b] = None;
        layout.replace(b, a);
        let keep: Vec<bool> = layout.bars.iter().map(|[a, b]| a != b).collect();
        layout.keep_bars(&keep);
    }
}

/// Half of the length of all struts is thinner than this.
fn typical_diameter(layout: &Layout) -> f64 {
    let long = |[a, b]: &[usize; 2]| length(sub(layout.joints[*a], layout.joints[*b]));
    let mut all: Vec<(f64, f64)> = layout
        .diameters
        .iter()
        .copied()
        .zip(layout.bars.iter().map(long))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut left = 0.5 * all.iter().map(|(_, long)| long).sum::<f64>();
    let middle = all.iter().find(|(_, long)| {
        left -= long;
        left <= 0.0
    });
    middle.map_or(0.0, |(d, _)| *d)
}

/// Gives each strut the volume of the solid cubes nearest to it, and tells how well they fit.
fn measure(
    layout: &mut Layout,
    planes: [bool; 3],
    solid: &Solid,
    cubes: &[u32],
    cx: &Context<'_>,
) -> Result<Quality, JobError> {
    let bars = &layout.bars;
    let ends = |b: usize| bars[b].map(|j| layout.joints[j]);
    let nearest = |p: Vec3| {
        (0..bars.len()).fold((f64::INFINITY, 0.0, 0), |least, b| {
            let [from, to] = ends(b);
            let (off, t) = from_line(p, from, to);
            if off < least.0 { (off, t, b) } else { least }
        })
    };
    let chunks: Vec<&[u32]> = cubes.chunks(1 << 12).collect();
    let found: Vec<Mutex<Vec<(f64, f64, usize)>>> = chunks.iter().map(|_| Mutex::default()).collect();
    cx.pool.run(chunks.len(), 1, &|c| {
        if cx.check_cancelled().is_ok()
            && let Ok(mut to) = found[c].lock()
        {
            let own = chunks[c].iter().map(|n| solid.place(*n as usize));
            let here = own.filter(|p| (0..3).all(|d| !planes[d] || p[d] > 0.0));
            to.extend(here.map(nearest));
        }
    });
    cx.check_cancelled()?;
    let found: Vec<(f64, f64, usize)> = found
        .into_iter()
        .flat_map(|own| own.into_inner().unwrap_or_default())
        .collect();
    let mut middle = vec![0.0; bars.len()];
    found
        .iter()
        .filter(|(_, t, _)| (0.25..0.75).contains(t))
        .for_each(|(.., b)| middle[*b] += 1.0);
    let mut quality = Quality::default();
    let mut volume = 0.0;
    for (b, count) in middle.iter().enumerate() {
        let [from, to] = ends(b);
        let long = length(sub(to, from));
        // The other halves of a strut in a plane are beyond it.
        let halves = (0..3)
            .filter(|d| planes[*d] && from[*d] == 0.0 && to[*d] == 0.0)
            .count() as u32;
        let area = count * powi(solid.edge, 3) * powi(2.0, halves) / (0.5 * long);
        let d = (area * 4.0 / std::f64::consts::PI).sqrt().max(solid.edge);
        layout.diameters[b] = d;
        let weight = d * d * long * powi(0.5, halves);
        quality.slender += weight * long / d;
        volume += weight;
    }
    quality.slender /= volume;
    let near = found
        .iter()
        .filter(|(off, _, b)| *off <= 1.35 * 0.5 * layout.diameters[*b] + 1.4 * solid.edge)
        .count();
    quality.covered = near as f64 / found.len().max(1) as f64;
    Ok(quality)
}

/// Refuses a result that does not join its loads with its supports. Whether struts are any good for it is for
/// [`Quality`] to say.
pub fn read(part: &Part<'_>, cx: &Context<'_>) -> Result<Struts, JobError> {
    let (case, mut solid, middle) = find(part, cx)?;
    let depths = solid.cubes.depths()?;
    let mut cubes = vec![];
    for n in (0..solid.cubes.kinds.len()).filter(|n| solid.cubes.kinds[*n] == Kind::Solid) {
        push(&mut cubes, n as u32)?;
    }
    thin(&mut solid.cubes, &depths, cx)?;
    let lines = Lines::new(&solid, &depths, cx)?;
    drop(depths);
    // What the cells cannot show does not count as a bend.
    let cell = part.grid.size.iter().fold(0.0f64, |a, b| a.max(*b));
    let typical = 2.0 * median(lines.radii.clone());
    let thick = typical.max(LEAST * cell);

    let mut layout = Layout {
        joints: lines.places.clone(),
        pads: lines.pads.clone(),
        ..Layout::default()
    };
    for way in lines.ways() {
        let mut corners = vec![way[0]];
        if way[0] == way[way.len() - 1] {
            corners.extend([way.len() / 3, 2 * way.len() / 3, way.len() - 1].map(|k| way[k]));
        } else {
            lines.corners(&way, STRAIGHT * thick, &mut corners);
        }
        for ends in corners.windows(2) {
            layout.add_bar([ends[0], ends[1]], thick, false);
        }
    }
    drop(lines);
    let mut layout = folded(&layout.compact(), case.planes, ON_PLANE * thick).compact();
    // Pads beyond a plane have no number here.
    layout
        .pads
        .iter_mut()
        .for_each(|pad| *pad = pad.filter(|pad| *pad < case.pads.len()));
    merge(&mut layout, case.planes, CLOSE * thick, cx)?;
    for (j, pad) in layout.pads.iter().enumerate() {
        if let Some(pad) = pad {
            layout.joints[j] = roomy(&case, &solid, *pad, layout.joints[j], thick);
        }
    }
    let Some(mut layout) = without_dead_ends(layout, &case) else {
        return bad("the result does not join its loads with its supports yet: let it compute longer");
    };
    let pads = solid
        .pad_of
        .iter()
        .filter_map(|(n, pad)| Some((solid.place(*n as usize), (*pad)?)));
    let pads = pads.collect();
    joins_all(&layout, &case)?;
    let mut quality = measure(&mut layout, case.planes, &solid, &cubes, cx)?;
    quality.across = typical_diameter(&layout) / cell;
    Ok(Struts {
        case,
        layout,
        middle,
        quality,
        young: part.material.young,
        pads,
        reach: 1.5 * solid.edge,
    })
}

fn without_dead_ends(layout: Layout, case: &Case) -> Option<Layout> {
    Some(tidy(case, layout)).filter(|layout| !layout.bars.is_empty())
}

/// The place on a pad near the end of a strut with enough room around it: an end cannot move later. In a solid zone or under a load
/// that is away from the sides of the part too, so that a strut along one is not cut off lengthwise; at a support it has to end at them.
fn roomy(case: &Case, solid: &Solid, pad: usize, end: Vec3, thick: f64) -> Vec3 {
    let on = [0, 1, 2].map(|d| case.planes[d] && end[d] == 0.0);
    let space = &case.space;
    let is_within = space.is_in_end(end, pad, solid.edge);
    let room = |p: Vec3| {
        let beside = if is_within { space.to_sides(p) } else { f64::INFINITY };
        space.at(p, Some(pad)).0.min(beside).min(0.6 * thick)
    };
    let [x, y, _] = solid.cubes.count;
    let around = [0, 1, 2].map(|d| {
        let at = |p: f64| ((p - solid.origin[d]) / solid.edge).clamp(0.0, solid.cubes.count[d] as f64) as usize;
        at(end[d] - thick)..(at(end[d] + thick) + 1).min(solid.cubes.count[d])
    });
    let [i, j, k] = around;
    let near = k.flat_map(|k| {
        let i = i.clone();
        j.clone().flat_map(move |j| i.clone().map(move |i| i + x * (j + y * k)))
    });
    let is_own = |n: &usize| {
        let at = solid.pad_of.binary_search_by_key(&(*n as u32), |(n, _)| *n);
        at.is_ok_and(|at| solid.pad_of[at].1 == Some(pad))
    };
    let places = near.map(|n| (n, on_planes(solid.place(n), on)));
    let own = places.filter(|(n, p)| {
        if is_within {
            space.is_in_end(*p, pad, 0.0)
        } else {
            is_own(n)
        }
    });
    let near = own
        .map(|(_, p)| p)
        .filter(|p| length(sub(*p, end)) <= thick && (0..3).all(|d| !case.planes[d] || on[d] || p[d] > 0.0));
    // A little more room is not worth a long way.
    let worth = |p: Vec3| room(p) - 0.2 * length(sub(p, end));
    // Not across a gap or an empty zone: what is behind that may belong to the same zone or plate, but not to the pad.
    let is_joined = |p: Vec3| {
        let way = sub(p, end);
        let count = (2.0 * length(way) / solid.edge).ceil();
        let is_open = |p: Vec3| space.to_sides(p) > 0.0 && space.empty.iter().all(|zone| zone.outside(p).0 > 0.0);
        (1..=count as usize).all(|n| is_open(add(end, scale(way, n as f64 / count))))
    };
    near.fold(end, |best, p| {
        if worth(p) > worth(best) && (!is_within || is_joined(p)) {
            p
        } else {
            best
        }
    })
}

/// Refuses struts that leave out a load. Where a support takes the force by itself, no strut has to.
fn joins_all(layout: &Layout, case: &Case) -> Result<(), JobError> {
    let is_left_out = |pad: usize| !layout.pads.contains(&Some(pad)) && !case.pads[pad].held.contains(&true);
    if case
        .loads
        .iter()
        .flat_map(|load| &load.forces)
        .any(|(pad, ..)| is_left_out(*pad))
    {
        return bad("the struts do not join the loads with the supports");
    }
    Ok(())
}

/// Leaves out the supports and solid zones without a strut.
pub(super) fn keep_used_pads(layout: &mut Layout, case: &mut Case) -> Result<(), JobError> {
    joins_all(layout, case)?;
    let used: Vec<bool> = (0..case.pads.len())
        .map(|pad| layout.pads.contains(&Some(pad)))
        .collect();
    let new: Vec<usize> = used
        .iter()
        .scan(0, |count, used| {
            let n = *count;
            *count += usize::from(*used);
            Some(n)
        })
        .collect();
    let mut each = used.iter().copied().cycle();
    case.pads.retain(|_| each.next() == Some(true));
    case.space.at_pads.retain(|_| each.next() == Some(true));
    case.space.ends.retain(|_| each.next() == Some(true));
    for load in &mut case.loads {
        load.forces.retain(|(pad, ..)| used[*pad]);
        load.forces.iter_mut().for_each(|(pad, ..)| *pad = new[*pad]);
    }
    layout.pads.iter_mut().flatten().for_each(|pad| *pad = new[*pad]);
    Ok(())
}
