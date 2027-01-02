//! Curved faces for a result: few large patches through the surface that the optimization has made, for a STEP file.

mod beyond;
mod patches;
mod quads;
mod regions;

use crate::Surface;
use crate::place::zone::closest;
use crate::scan::bad;
use crate::shift::{Shape, sheet};
use crate::struts::Triangles;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use patches::{Poles, Rules, Target};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Mutex;
use topo_core::job::{Context, JobError, try_vec};

/// What `of` gives for each number below `count`, with many threads
fn each<T: Clone + Default + Send>(
    count: usize,
    cx: &Context<'_>,
    of: &(dyn Fn(usize) -> T + Sync),
) -> Result<Vec<T>, JobError> {
    const AT_ONCE: usize = 256;
    let mut all = try_vec(T::default(), count)?;
    let pieces: Vec<Mutex<&mut [T]>> = all.chunks_mut(AT_ONCE).map(Mutex::new).collect();
    let fill = |k: usize| {
        if let Ok(mut piece) = pieces[k].lock() {
            (k * AT_ONCE..).zip(piece.iter_mut()).for_each(|(n, to)| *to = of(n));
        }
    };
    if pieces.len() > 1 {
        cx.pool.run(pieces.len(), 1, &fill);
    } else if count > 0 {
        fill(0);
    }
    Ok(all)
}

/// The nearest place on a surface where it looks to the same side as `direction`, which need not be of length 1. Otherwise places on a thin wall
/// would be drawn to its other side.
fn foot(onto: &Triangles, p: Vec3, direction: Vec3) -> Option<Vec3> {
    let best = Cell::new((f64::INFINITY, None));
    onto.tree.nearest(p, &|t| {
        let corners @ [a, b, c] = onto.corners[t as usize];
        if dot(cross(sub(b, a), sub(c, a)), direction) < 0.0 {
            return f64::INFINITY;
        }
        let (off, weights) = closest(p, corners);
        if off < best.get().0 {
            let at = corners
                .iter()
                .zip(weights)
                .fold([0.0; 3], |sum, (c, w)| add(sum, scale(*c, w)));
            best.set((off, Some(at)));
        }
        off
    });
    best.get().1
}

/// A point without such a place stays where it is.
fn feet(
    onto: &Triangles,
    points: &[Vec3],
    facing: &(dyn Fn(usize) -> Vec3 + Sync),
    cx: &Context<'_>,
) -> Result<Vec<Vec3>, JobError> {
    each(points.len(), cx, &|n| {
        foot(onto, points[n], facing(n)).unwrap_or(points[n])
    })
}

/// The middle of a triangle, and its normal, which is not of length 1
fn middle([a, b, c]: [Vec3; 3]) -> (Vec3, Vec3) {
    (scale(add(add(a, b), c), 1.0 / 3.0), cross(sub(b, a), sub(c, a)))
}

/// For each triangle how far its middle is from a surface, and how far outside that lies where it looks to the same side
fn ways(of: &[[Vec3; 3]], to: &Triangles, cx: &Context<'_>) -> Result<Vec<(f64, f64)>, JobError> {
    each(of.len(), cx, &|n| {
        let (middle, normal) = middle(of[n]);
        let out = foot(to, middle, normal).map_or(0.0, |p| dot(sub(p, middle), normal));
        (
            length(sub(to.foot(middle), middle)),
            out / length(normal).max(f64::MIN_POSITIVE),
        )
    })
}

/// Looks outwards, longer for a larger one
fn across(quad: [u32; 4], points: &[Vec3]) -> Vec3 {
    let [a, b, c, d] = quad.map(|p| points[p as usize]);
    cross(sub(c, a), sub(d, b))
}

/// Curved faces of closed bodies, each a single bicubic patch. Numbers of edges count from 1; negative: the edge runs against the parameter.
#[derive(Default)]
pub struct Skin {
    /// 16 poles for each face, those along the second parameter side by side. The normal, across the first and the second one, looks outwards.
    pub poles: Vec<Vec3>,
    /// Edges of each face: along the first parameter at the start of the second one, along the second at the end of the first, along the first at the
    /// end of the second, and along the second at the start of the first
    pub sides: Vec<[i32; 4]>,
    /// 4 poles each
    pub edges: Vec<Vec3>,
    /// For each face whether it belongs to the wall of a hollow. Its normal looks out of the hollow as if that were a body.
    pub hollow: Vec<bool>,
    /// From a place on it inside of the part to the surface of the result, or from there to it
    pub farthest: f64,
    /// About the volume that the result has more with these faces than with its triangles
    pub more: f64,
}

/// Sides of a patch in cells of the optimization. Smaller ones follow the steps between the cells.
const SIDE: f64 = 2.0;
/// A smoothed surface has no such steps, and its cells may be finer than it needs: cells of so many times the allowed deviation are
/// tried first if they are clearly wider.
const WIDEST: f64 = 5.0;
const WIDER: f64 = 1.2;
/// Thin walls and sharp edges need shorter sides: tried one after the other until one is good.
const FINER: [f64; 3] = [1.0, 0.7, 0.5];
/// How far the surface goes on beyond the part, in sides of a patch
const BEYOND: f64 = 2.5;
/// How much places there count: they only keep the surface from bending at the cut.
const OUTSIDE: f64 = 0.1;
/// Each layout of a slightly other size comes out differently. Of the first few that work the best is taken,
/// or the first one that nowhere folds and is at most so many times the allowed deviation off, and no more than a cell.
const TRIES: u32 = 4;
const ENOUGH: usize = 2;
const GOOD: f64 = 2.0;
/// In cells of the optimization: what is farther off is worse than what has more folds, and beyond the second one walls are missing.
const FAR: f64 = 0.5;
const MOST: f64 = 0.75;
/// Shares of the volume that the faces may enclose more or less than the triangles: a thin strut can lose much although all is near.
/// Beyond the first one other faces are better, beyond the second one none are made.
const MORE: f64 = 0.05;
const MOST_MORE: f64 = 0.1;
/// In cells: what is as close as this to a side of the part may be a splinter between both, and is not missed.
const SPLINTER: f64 = 0.1;
/// Shares of a side at which a patch is measured
const MEASURED: usize = 6;

/// The surface that an optimization has made as curved faces. They go on beyond the sides of the part, with which they are cut later.
/// `shape.surface`: without loose bodies. `uncut`: the surface before it was cut with the part. Places farther off than `deviation` pull harder, but
/// a few may stay a little farther off.
pub fn smooth(shape: &Shape<'_>, uncut: &Surface, deviation: f64, cx: &Context<'_>) -> Result<Skin, JobError> {
    if !(shape.cell.is_finite() && shape.cell > 0.0 && deviation.is_finite() && deviation > 0.0) {
        return bad("smooth faces need a size of the cells and a deviation above zero");
    }
    let cell = shape.cell;
    let sheet = sheet(shape, [0.0; 3], cx)?;
    let free = shape
        .surface
        .triangles
        .iter()
        .zip(&sheet.is_free)
        .filter(|(_, free)| **free);
    let free: Vec<[Vec3; 3]> = free.map(|(t, _)| t.map(|p| shape.surface.points[p as usize])).collect();
    let ids = (0..free.len() as u32).collect();
    let Some(free) = Triangles::new(free, ids, cx)? else {
        return Ok(Skin::default());
    };
    let (Some(uncut), Some(part)) = (
        Triangles::closed(uncut, [0.0; 3], cx)?,
        Triangles::closed(shape.part, [0.0; 3], cx)?,
    ) else {
        return bad("the result or the part has no clear inside and outside");
    };
    let result = Cut {
        free,
        part,
        cell,
        deviation,
    };
    let volume = volume(shape.surface);
    let mut best: Option<(Skin, usize)> = None;
    let wide = Some(WIDEST * deviation).filter(|wide| *wide > WIDER * cell);
    for size in wide.into_iter().chain(FINER.map(|finer| finer * cell)) {
        let side = SIDE * size;
        let around = beyond::surface(&result.free, &uncut, &result.part, BEYOND * side, size, cx)?;
        let (mut skin, mut folds) = (Skin::default(), Some(0));
        let mut all = vec![];
        for shell in beyond::shells(&around)? {
            // The others are around loose bodies, or crumbs beyond the part.
            let is_real = |p: &Vec3| result.part.contains(*p) && result.free.within(*p, 0.25 * cell);
            if shell.points.iter().any(is_real) {
                let own = skin.add(&shell, &result, side, &mut all, cx)?;
                folds = folds.zip(own).map(|(all, own)| all + own);
                if folds.is_none() {
                    break;
                }
            }
        }
        let Some(folds) = folds.filter(|_| !skin.sides.is_empty()) else {
            continue;
        };
        let Some(all) = numbered(all, cx)? else { continue };
        // What is thinner than the cells is missing.
        for ((off, out), [a, b, c]) in ways(&result.free.corners, &all, cx)?
            .into_iter()
            .zip(&result.free.corners)
        {
            if off > skin.farthest && !result.part.within(middle([*a, *b, *c]).0, SPLINTER * cell) {
                skin.farthest = off;
            }
            skin.more += 0.5 * out * length(cross(sub(*b, *a), sub(*c, *a)));
        }
        let keeps = |skin: &Skin, share: f64| skin.more.abs() <= share * volume;
        let is_good = result.is_good(folds, skin.farthest) && keeps(&skin, MORE);
        let rank = |skin: &Skin, folds: usize| (skin.farthest > FAR * cell || !keeps(skin, MORE), folds, skin.farthest);
        let is_better = |(known, its): &(Skin, usize)| rank(&skin, folds) < rank(known, *its);
        if (is_good || skin.farthest <= MOST * cell && keeps(&skin, MOST_MORE)) && best.as_ref().is_none_or(is_better) {
            best = Some((skin, folds));
        }
        if is_good {
            break;
        }
    }
    match best {
        Some((skin, _)) => Ok(skin),
        None => bad("no smooth faces follow this result; it may be too thin for its cells"),
    }
}

/// Of a closed surface
fn volume(surface: &Surface) -> f64 {
    let origin = surface.points.first().copied().unwrap_or_default();
    let of = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|p| sub(surface.points[p as usize], origin));
        dot(a, cross(b, c)) / 6.0
    };
    surface.triangles.iter().map(of).sum()
}

fn numbered(corners: Vec<[Vec3; 3]>, cx: &Context<'_>) -> Result<Option<Triangles>, JobError> {
    let ids = (0..corners.len() as u32).collect();
    Triangles::new(corners, ids, cx)
}

/// What is smoothed
struct Cut {
    /// The surface that the optimization has made, up to the sides of the part
    free: Triangles,
    part: Triangles,
    cell: f64,
    deviation: f64,
}

impl Cut {
    fn is_good(&self, folds: usize, farthest: f64) -> bool {
        folds == 0 && farthest <= (GOOD * self.deviation).min(self.cell)
    }
}

/// A shell of patches and how well it follows the surface
struct Fitted {
    patches: Vec<Poles>,
    corners: Vec<[u32; 4]>,
    /// Triangles through places on the patches
    places: Vec<[Vec3; 3]>,
    farthest: f64,
    /// Places inside of the part where a patch runs backwards
    folds: usize,
}

impl Skin {
    /// Gives the number of folds, or `None` if no faces follow the shell. `all` gets triangles through places on them.
    fn add(
        &mut self,
        shell: &Surface,
        result: &Cut,
        side: f64,
        all: &mut Vec<[Vec3; 3]>,
        cx: &Context<'_>,
    ) -> Result<Option<usize>, JobError> {
        let Cut {
            free,
            part,
            cell,
            deviation,
        } = result;
        let volume = |[a, b, c]: [Vec3; 3]| dot(a, cross(b, c));
        let corners: Vec<[Vec3; 3]> = shell
            .triangles
            .iter()
            .map(|t| t.map(|p| shell.points[p as usize]))
            .collect();
        let is_hollow = corners.iter().map(|t| volume(*t)).sum::<f64>() < 0.0;
        let is_inside = each(corners.len(), cx, &|n| {
            let (p, _) = middle(corners[n]);
            part.contains(p) && !part.within(p, SPLINTER * cell)
        })?;
        let inside: Vec<[Vec3; 3]> = corners
            .iter()
            .zip(is_inside)
            .filter(|(_, is)| *is)
            .map(|(t, _)| *t)
            .collect();
        let Some(onto) = numbered(corners, cx)? else {
            return Ok(None);
        };
        let weight = |p: Vec3| {
            if part.contains(p) || part.within(p, 0.5 * side) {
                1.0
            } else {
                OUTSIDE
            }
        };
        let target = Target {
            onto: &onto,
            free,
            reach: 0.5 * cell,
            inside: &inside,
            weight: &weight,
            deviation: *deviation,
        };
        let mut best: Option<Fitted> = None;
        let mut found = 0;
        for k in 0..TRIES {
            // Alternately a little smaller and larger
            let off = 0.03 * f64::from(k.div_ceil(2)) * if k % 2 == 1 { -1.0 } else { 1.0 };
            let Some(layout) = quads::layout(shell, &onto, side * (1.0 + off), cx)? else {
                continue;
            };
            let rules = Rules::new(&layout.quads, layout.points.len());
            let points = patches::fitted(&layout, &rules, &target, cx)?;
            let fitted = Fitted::new(rules.patches(&points), layout.quads, &onto, &inside, part, cx)?;
            let rank = |f: &Fitted| (f.farthest > FAR * cell, f.folds, f.farthest);
            let is_better = |b: &Fitted| rank(&fitted) < rank(b);
            let is_good = result.is_good(fitted.folds, fitted.farthest);
            if best.as_ref().is_none_or(is_better) {
                best = Some(fitted);
            }
            found += 1;
            if is_good || found == ENOUGH {
                break;
            }
        }
        let Some(Fitted {
            patches,
            corners,
            places,
            farthest,
            folds,
        }) = best
        else {
            return Ok(None);
        };
        all.extend(places);
        let mut numbers = BTreeMap::<(u32, u32), i32>::new();
        for (poles, [a, b, c, d]) in patches.iter().zip(corners) {
            let along = [
                (a, b, [0, 4, 8, 12]),
                (b, c, [12, 13, 14, 15]),
                (d, c, [3, 7, 11, 15]),
                (a, d, [0, 1, 2, 3]),
            ];
            let mut sides = along.map(|(from, to, places)| {
                if let Some(known) = numbers.get(&(from, to)) {
                    return *known;
                }
                self.edges.extend(places.map(|n| poles[n]));
                let number = (self.edges.len() / 4) as i32;
                numbers.insert((from, to), number);
                numbers.insert((to, from), -number);
                number
            });
            if is_hollow {
                // With its parameters swapped it looks to the other side.
                self.poles.extend((0..16).map(|n| poles[n / 4 + 4 * (n % 4)]));
                sides.reverse();
            } else {
                self.poles.extend(poles);
            }
            self.sides.push(sides);
            self.hollow.push(is_hollow);
        }
        self.farthest = self.farthest.max(farthest);
        Ok(Some(folds))
    }
}

impl Fitted {
    /// `inside`: triangles of `onto` inside of the part
    fn new(
        patches: Vec<Poles>,
        corners: Vec<[u32; 4]>,
        onto: &Triangles,
        inside: &[[Vec3; 3]],
        part: &Triangles,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let at = |n: usize| n as f64 / MEASURED as f64;
        let measured = each(patches.len(), cx, &|k| {
            let poles = &patches[k];
            let middle = patches::normal(poles, 0.5, 0.5);
            let (mut farthest, mut folds) = (0.0f64, 0);
            for n in 0..(MEASURED + 1) * (MEASURED + 1) {
                let (u, v) = (at(n / (MEASURED + 1)), at(n % (MEASURED + 1)));
                let p = patches::place(poles, u, v);
                if part.contains(p) {
                    let (off, _, across) = onto.nearest(p, &[], f64::INFINITY).unwrap_or_default();
                    farthest = farthest.max(off);
                    let normal = patches::normal(poles, u, v);
                    let most = length(normal) * length(across);
                    folds += usize::from(dot(normal, across) < -0.3 * most || length(normal) < 1e-3 * length(middle));
                }
            }
            (farthest, folds)
        })?;
        let (mut farthest, folds) = measured
            .into_iter()
            .fold((0.0f64, 0), |(m, sum), (far, folds)| (m.max(far), sum + folds));
        cx.check_cancelled()?;
        let places: Vec<[Vec3; 3]> = patches.iter().flat_map(through).collect();
        // Patches may also leave something out, such as a fin.
        if let Some(to) = numbered(places.clone(), cx)? {
            farthest = ways(inside, &to, cx)?.iter().fold(farthest, |m, (off, _)| m.max(*off));
        }
        Ok(Self {
            patches,
            corners,
            places,
            farthest,
            folds,
        })
    }
}

/// Triangles through places on a patch
fn through(poles: &Poles) -> impl Iterator<Item = [Vec3; 3]> + use<> {
    const STEPS: usize = 3;
    let at = |n: usize| n as f64 / STEPS as f64;
    let places = [0, 1, 2, 3].map(|i| [0, 1, 2, 3].map(|j| patches::place(poles, at(i), at(j))));
    (0..STEPS * STEPS).flat_map(move |n| {
        let (i, j) = (n / STEPS, n % STEPS);
        let [a, b, c, d] = [places[i][j], places[i + 1][j], places[i + 1][j + 1], places[i][j + 1]];
        [[a, b, c], [a, c, d]]
    })
}
