//! Curved faces for a result: few large patches through the surface that the optimization has made, for a STEP file.

mod beyond;
mod patches;
mod quads;

use crate::Surface;
use crate::place::zone::closest;
use crate::scan::bad;
use crate::shift::{Shape, sheet};
use crate::struts::Triangles;
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use patches::{Poles, Rules};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Mutex;
use topo_core::job::{Context, JobError, try_vec};

/// The nearest places on a surface where it looks to the same side as `facing`, which need not be of length 1. Otherwise places on a thin wall
/// would be drawn to its other side.
fn feet(
    onto: &Triangles,
    points: &[Vec3],
    facing: &(dyn Fn(usize) -> Vec3 + Sync),
    cx: &Context<'_>,
) -> Result<Vec<Vec3>, JobError> {
    const AT_ONCE: usize = 256;
    let mut all = try_vec([0.0; 3], points.len())?;
    let pieces: Vec<Mutex<&mut [Vec3]>> = all.chunks_mut(AT_ONCE).map(Mutex::new).collect();
    cx.pool.run(pieces.len(), 1, &|k| {
        let Ok(mut piece) = pieces[k].lock() else { return };
        for (n, to) in (k * AT_ONCE..).zip(piece.iter_mut()) {
            let (p, direction) = (points[n], facing(n));
            let best = Cell::new((f64::INFINITY, p));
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
                    best.set((off, at));
                }
                off
            });
            *to = best.get().1;
        }
    });
    Ok(all)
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
    /// From a place on it inside of the part to the surface of the result, or from there to what was smoothed
    pub farthest: f64,
}

/// Sides of a patch in cells of the optimization. Smaller ones follow the steps between the cells.
const SIDE: f64 = 2.0;
/// Thin walls and sharp edges need shorter sides: tried one after the other until one is good.
const FINER: [f64; 3] = [1.0, 0.7, 0.5];
/// How far the surface goes on beyond the part, in sides of a patch
const BEYOND: f64 = 2.5;
/// How much places there count: they only keep the surface from bending at the cut.
const OUTSIDE: f64 = 0.1;
/// Each layout of a slightly other size comes out differently. Of the first few that work the best is taken,
/// or the first one that nowhere folds and is at most so many times the allowed deviation off.
const TRIES: u32 = 12;
const ENOUGH: usize = 3;
const GOOD: f64 = 2.0;
/// Farther off than this, in cells of the optimization, walls are missed or sharp edges lost.
const MOST: f64 = 0.5;
/// Shares of a side at which a patch is measured
const MEASURED: usize = 6;

/// The surface that an optimization has made as curved faces. They go on beyond the sides of the part, with which they are cut later.
/// `shape.surface`: without loose bodies. `uncut`: the surface before it was cut with the part. Places farther off than `deviation` pull harder, but
/// a few may stay a little farther off.
pub fn smooth(shape: &Shape<'_>, uncut: &Surface, deviation: f64, cx: &Context<'_>) -> Result<Skin, JobError> {
    if !(shape.cell.is_finite() && shape.cell > 0.0 && deviation.is_finite() && deviation > 0.0) {
        return bad("smooth faces need a size of the cells and a deviation above zero");
    }
    let sheet = sheet(shape, [0.0; 3], cx)?;
    let free = shape
        .surface
        .triangles
        .iter()
        .zip(&sheet.is_free)
        .filter(|(_, free)| **free);
    let free: Vec<[Vec3; 3]> = free.map(|(t, _)| t.map(|p| shape.surface.points[p as usize])).collect();
    let ids = (0..free.len() as u32).collect();
    let (Some(free), Some(result), Some(part)) = (
        Triangles::new(free, ids, cx)?,
        Triangles::closed(uncut, [0.0; 3], cx)?,
        Triangles::closed(shape.part, [0.0; 3], cx)?,
    ) else {
        return bad("the result fills the part, so there is no surface to smooth");
    };
    let mut best: Option<(Skin, usize)> = None;
    for finer in FINER {
        let (side, cell) = (finer * SIDE * shape.cell, finer * shape.cell);
        let around = beyond::surface(&free, &result, &part, BEYOND * side, cell, cx)?;
        let (mut skin, mut folds) = (Skin::default(), Some(0));
        let mut all = vec![];
        for shell in beyond::shells(&around)? {
            // The others are around loose bodies, or crumbs beyond the part.
            let is_real = |p: &Vec3| part.contains(*p) && free.within(*p, 0.25 * shape.cell);
            if shell.points.iter().any(is_real) {
                all.extend(shell.triangles.iter().map(|t| t.map(|p| shell.points[p as usize])));
                let own = skin.add(&shell, &part, side, deviation, cx)?;
                folds = folds.zip(own).map(|(all, own)| all + own);
            }
        }
        let Some(folds) = folds.filter(|_| !skin.sides.is_empty()) else {
            continue;
        };
        // What is thinner than the cells is missing.
        let ids = (0..all.len() as u32).collect();
        if let Some(all) = Triangles::new(all, ids, cx)? {
            let middles = free
                .corners
                .iter()
                .map(|[a, b, c]| scale(add(add(*a, *b), *c), 1.0 / 3.0));
            for p in middles {
                skin.farthest = skin
                    .farthest
                    .max(all.nearest(p, &[], f64::INFINITY).map_or(0.0, |(off, ..)| off));
            }
        }
        let is_good = folds == 0 && skin.farthest <= GOOD * deviation;
        let is_better = |(known, most): &(Skin, usize)| (folds, skin.farthest) < (*most, known.farthest);
        if skin.farthest <= MOST * shape.cell && best.as_ref().is_none_or(is_better) {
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

/// A shell of patches and how well it follows the surface
struct Fitted {
    patches: Vec<Poles>,
    corners: Vec<[u32; 4]>,
    farthest: f64,
    /// Places inside of the part where a patch turns far away from its middle
    folds: usize,
}

impl Skin {
    /// Gives the number of folds, or `None` if no faces follow the shell.
    fn add(
        &mut self,
        shell: &Surface,
        part: &Triangles,
        side: f64,
        deviation: f64,
        cx: &Context<'_>,
    ) -> Result<Option<usize>, JobError> {
        let volume = |[a, b, c]: [Vec3; 3]| dot(a, cross(b, c));
        let corners: Vec<[Vec3; 3]> = shell
            .triangles
            .iter()
            .map(|t| t.map(|p| shell.points[p as usize]))
            .collect();
        let is_hollow = corners.iter().map(|t| volume(*t)).sum::<f64>() < 0.0;
        let ids = (0..corners.len() as u32).collect();
        let Some(onto) = Triangles::new(corners, ids, cx)? else {
            return Ok(None);
        };
        let weight = |p: Vec3| {
            if part.contains(p) || part.within(p, 0.5 * side) {
                1.0
            } else {
                OUTSIDE
            }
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
            let points = patches::fitted(&layout, &rules, &onto, deviation, &weight, cx)?;
            let fitted = Fitted::new(rules.patches(&points), layout.quads, &onto, part);
            let is_better = |b: &Fitted| (fitted.folds, fitted.farthest) < (b.folds, b.farthest);
            let is_good = fitted.folds == 0 && fitted.farthest <= GOOD * deviation;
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
            farthest,
            folds,
        }) = best
        else {
            return Ok(None);
        };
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
    fn new(patches: Vec<Poles>, corners: Vec<[u32; 4]>, onto: &Triangles, part: &Triangles) -> Self {
        let (mut farthest, mut folds) = (0.0f64, 0);
        let at = |n: usize| n as f64 / MEASURED as f64;
        for poles in &patches {
            let middle = patches::normal(poles, 0.5, 0.5);
            for n in 0..(MEASURED + 1) * (MEASURED + 1) {
                let (u, v) = (at(n / (MEASURED + 1)), at(n % (MEASURED + 1)));
                let p = patches::place(poles, u, v);
                if part.contains(p) {
                    farthest = farthest.max(length(sub(p, onto.foot(p))));
                    let normal = patches::normal(poles, u, v);
                    folds += usize::from(dot(normal, middle) < 0.1 * length(normal) * length(middle));
                }
            }
        }
        Self {
            patches,
            corners,
            farthest,
            folds,
        }
    }
}
