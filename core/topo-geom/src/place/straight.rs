use super::clip::Polygon;
use super::tree::Tree;
use super::zone::{ROUNDING, closest};
use crate::memory::{make_room, push};
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::weld::{join, root};
use std::cell::Cell;
use std::collections::BTreeMap;
use topo_core::job::{Context, JobError};

/// By how much single precision, that of STL files, moves a coordinate, as a share of the largest.
pub(crate) const SINGLE: f64 = 6e-8;

/// Triangles side by side may lie that far apart, in such movements. Those half as flat are left out: their normals point
/// anywhere. It is less where that would leave out more than `LOST`, a share of the area: fine triangles far from the origin.
const GAP: f64 = 200.0;
const LOST: f64 = 0.01;

/// Cosine of the angle between two normals up to which an edge stands for a curved surface.
const SMOOTH: f64 = 0.5;

/// How far a line from a side may lean outward and still count as straight, as a share of its length: coordinates come
/// from files in single precision.
const LEAN: f64 = 1e-3;

/// By how much less than a cell a face has to pass it, as a share of the cell: faces often lie on borders of cells.
const INSIDE: f64 = 1e-5;

type Corners<'a> = &'a dyn Fn(u32) -> [Vec3; 3];

/// What lies straight behind triangles: along their normals, and between those of two of them side by side. Each counts
/// for itself: what is beside one may lie behind another that is further away.
pub struct Straight {
    depth: f64,
    gap: f64,
    ends: Vec<Ends>,
    /// Of boxes around what lies behind each triangle, each as the triangle that `box_of` makes of it.
    behind: Tree,
    boxes: Vec<(Vec3, Vec3)>,
    /// Each side there, with its triangle
    rim: Vec<([Vec3; 2], u32)>,
    /// `None` around a closed surface.
    along_rim: Option<Tree>,
    /// Joins triangles that go on in each other, see [`root`].
    group: Vec<u32>,
}

/// How a triangle goes on.
#[derive(Clone, Copy)]
struct Ends {
    normal: Vec3,
    sides: [Side; 3],
}

#[derive(Clone, Copy)]
struct Side {
    /// Of length 1, in the plane of the triangle and away from it.
    out: Vec3,
    /// Of length 1, from the side into the next triangle and square to the side; `None` at the rim.
    next: Option<Vec3>,
    /// Whether the edge to that bulges and stands for a curved surface.
    bulges: bool,
}

impl Straight {
    /// `tree` is that of all triangles, `largest` the largest coordinate in the file.
    pub fn new(
        count: usize,
        corners: Corners<'_>,
        tree: &Tree,
        depth: f64,
        largest: f64,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let mut gap = GAP * SINGLE * largest;
        let lost = |gap: f64| {
            let (mut flat, mut all) = (0.0, 0.0);
            for own in (0..count as u32).map(corners) {
                let area = length(cross(sub(own[1], own[0]), sub(own[2], own[0])));
                all += area;
                flat += if height(own) <= 0.5 * gap { area } else { 0.0 };
            }
            flat / all
        };
        while gap > 2.0 * SINGLE * largest && lost(gap) > LOST {
            gap *= 0.5;
        }
        let is_flat = |t: u32| height(corners(t)) <= 0.5 * gap;
        let (mut ends, mut boxes, mut rim) = (vec![], vec![], vec![]);
        make_room(&mut ends, count)?;
        make_room(&mut boxes, count)?;
        let mut group = vec![];
        make_room(&mut group, count)?;
        group.extend(0..count as u32);
        for t in 0..count as u32 {
            if t.is_multiple_of(256) {
                cx.check_cancelled()?;
            }
            let own = corners(t);
            let normal = unit(cross(sub(own[1], own[0]), sub(own[2], own[0])));
            let mut sides = [Side {
                out: normal,
                next: None,
                bulges: false,
            }; 3];
            if is_flat(t) {
                ends.push(Ends { normal, sides });
                boxes.push(NOWHERE);
                continue;
            }
            // The sine of the largest angle by which something behind it lies beside it.
            let mut lean = LEAN;
            for i in 0..3 {
                let (from, to) = (own[i], own[(i + 1) % 3]);
                let middle = scale(add(from, to), 0.5);
                let out = scale(into(own, from, to), -1.0);
                let beside = Cell::new(None);
                tree.any_within(middle, gap, &|n| {
                    if n != t && !is_flat(n) {
                        // One further back is not across from it.
                        let (line, _) = line(middle, corners(n));
                        let far = length(line);
                        let is_closer = beside.get().is_none_or(|(_, least)| far < least);
                        if far <= gap && is_closer && dot(line, out) < 0.1 * gap {
                            beside.set(Some((n, far)));
                        }
                    }
                    f64::INFINITY
                });
                sides[i].out = out;
                let Some((n, _)) = beside.get() else {
                    push(&mut rim, ([from, to], t))?;
                    continue;
                };
                join(&mut group, t, n);
                let next = into(corners(n), from, to);
                let (across, up) = (dot(next, out), dot(next, normal));
                sides[i].next = Some(next);
                sides[i].bulges = up < 0.0 && across >= SMOOTH;
                if up > 0.0 || sides[i].bulges {
                    lean = lean.max(if across > 0.0 { up.abs() } else { 1.0 } + LEAN);
                }
            }
            let back = scale(normal, -depth);
            let (low, high) = bounds(&[own, own.map(|p| add(p, back))].concat());
            let beside = lean * depth + gap;
            boxes.push((low.map(|x| x - beside), high.map(|x| x + beside)));
            ends.push(Ends { normal, sides });
        }
        let on_rim = |n: u32| {
            let ([from, to], _) = rim[n as usize];
            [from, to, to]
        };
        Ok(Self {
            depth,
            gap,
            ends,
            behind: Tree::new(count, &|t| as_triangle(boxes[t as usize]), cx)?,
            along_rim: if rim.is_empty() {
                None
            } else {
                Some(Tree::new(rim.len(), &on_rim, cx)?)
            },
            boxes,
            rim,
            group,
        })
    }

    /// The triangles in pieces without a rim between them, each with the triangles that close it behind its rim
    pub fn pieces(mut self) -> Vec<(Vec<u32>, Vec<[Vec3; 3]>)> {
        let mut all: BTreeMap<u32, (Vec<u32>, Vec<[Vec3; 3]>)> = BTreeMap::new();
        for t in (0..self.ends.len() as u32).filter(|t| self.boxes[*t as usize] != NOWHERE) {
            all.entry(root(&mut self.group, t)).or_default().0.push(t);
        }
        let back = |t: u32, p: Vec3| sub(p, scale(self.ends[t as usize].normal, self.depth));
        for ([from, to], t) in &self.rim {
            let [far, beside] = [*from, *to].map(|p| back(*t, p));
            let (_, walls) = all.entry(root(&mut self.group, *t)).or_default();
            walls.extend([[*from, *to, beside], [*from, beside, far]]);
            // Where the face bends, what lies between the normals of both sides of a corner ends there as well.
            let next = Cell::new(None);
            if let Some(along) = &self.along_rim {
                along.any_within(*to, self.gap, &|n| {
                    let ([start, _], other) = self.rim[n as usize];
                    if other != *t && length(sub(start, *to)) <= self.gap {
                        next.set(Some(other));
                    }
                    f64::INFINITY
                });
            }
            let Some(other) = next.get() else { continue };
            let bent = back(other, *to);
            if length(sub(bent, beside)) > self.gap && root(&mut self.group, other) == root(&mut self.group, *t) {
                walls.push([*to, beside, bent]);
            }
        }
        all.into_values().collect()
    }

    /// Whether `p` lies straight behind a triangle and close enough.
    pub fn has(&self, p: Vec3, tree: &Tree, corners: Corners<'_>) -> bool {
        // The answer at a corner is the same for all the triangles there.
        let refused = Cell::new(None);
        self.behind.any_within(p, 0.0, &|t| {
            if self.is_behind(p, t, tree, corners, &refused) {
                0.0
            } else {
                f64::INFINITY
            }
        })
    }

    /// Whether everything around `p` that is as close as `reach` lies straight behind the triangles, which are `far` away.
    pub fn has_all(&self, p: Vec3, reach: f64, far: f64, tree: &Tree, corners: Corners<'_>) -> bool {
        let to_rim = |n: u32| {
            let ([from, to], _) = self.rim[n as usize];
            length(line(p, [from, to, to]).0)
        };
        far > reach
            && self
                .along_rim
                .as_ref()
                .is_none_or(|tree| !tree.any_within(p, far + 2.0 * reach, &to_rim))
            && self.has(p, tree, corners)
    }

    /// Whether nothing around `p` that is as close as `reach` lies straight behind a triangle: not in every such case.
    pub fn has_none(&self, p: Vec3, reach: f64) -> bool {
        !self.behind.any_within(p, reach, &|t| to_box(p, self.boxes[t as usize]))
    }

    fn is_behind(&self, p: Vec3, t: u32, tree: &Tree, corners: Corners<'_>, refused: &Cell<Option<Vec3>>) -> bool {
        // The tree also asks those beside the ones whose box is close.
        if self.boxes[t as usize] == NOWHERE {
            return false;
        }
        let own = corners(t);
        let Ends { normal, sides } = self.ends[t as usize];
        if (0..3).any(|i| sides[i].bulges && self.is_within(p, own[i], own[(i + 1) % 3], normal, sides[i])) {
            return true;
        }
        let (line, weights) = line(p, own);
        let long = length(line);
        if long > self.depth || dot(line, normal) > 0.0 {
            return false;
        }
        let leans = |along: Vec3| dot(line, along) > LEAN * long + ROUNDING * self.gap;
        // At a corner any of the triangles around it can be closer or end there.
        if let Some(k) = weights.iter().position(|w| *w >= 1.0 - ROUNDING) {
            if refused.get().is_some_and(|q| length(sub(q, own[k])) <= self.gap) {
                return false;
            }
            let stops = |n: u32| {
                let other = corners(n);
                let at = |i: usize| length(sub(other[i % 3], own[k])) <= self.gap;
                let ends = |i: usize| (at(i) || at(i + 1)) && self.ends[n as usize].sides[i].next.is_none();
                closest(p, other).0 < long * (1.0 - 0.5 * LEAN * LEAN) - self.gap
                    || (0..3).any(|i| ends(i) && leans(self.ends[n as usize].sides[i].out))
            };
            let any_around = |hit: &dyn Fn(u32) -> bool| {
                tree.any_within(own[k], self.gap, &|n| {
                    let touches = || closest(own[k], corners(n)).0 <= self.gap;
                    if self.boxes[n as usize] != NOWHERE && touches() && hit(n) {
                        0.0
                    } else {
                        f64::INFINITY
                    }
                })
            };
            if any_around(&stops) {
                refused.set(Some(own[k]));
                return false;
            }
            // Between the normals around it, even where a triangle is left out.
            return any_around(&|n| {
                let widest = dot(normal, self.ends[n as usize].normal);
                -dot(line, normal) >= (widest - LEAN * LEAN) * long
            });
        }
        // The corner across from a side has no weight on it.
        !(0..3).any(|i| weights[(i + 2) % 3] <= ROUNDING && leans(sides[i].out) && sides[i].next.is_none_or(leans))
    }

    /// Whether `p` lies between the normals at a side. Behind a bulge that is where they have crossed and part again, so
    /// that nothing is missing between the flats there either.
    fn is_within(&self, p: Vec3, from: Vec3, to: Vec3, normal: Vec3, Side { out, next, .. }: Side) -> bool {
        let along = sub(to, from);
        let share = dot(sub(p, from), along) / dot(along, along);
        let line = sub(p, add(from, scale(along, share)));
        let slack = LEAN * length(line);
        (0.0..=1.0).contains(&share)
            && length(line) <= self.depth
            && dot(line, normal) <= 0.0
            && dot(line, out) <= slack
            && next.is_some_and(|next| dot(line, next) >= -slack)
    }
}

/// Whether one of the triangles passes the box around `p`. One on its border does if the box lies behind it.
pub fn is_cut(p: Vec3, half: Vec3, tree: &Tree, corners: Corners<'_>) -> bool {
    let small = INSIDE * half[0].min(half[1]).min(half[2]);
    tree.any_within(p, length(half), &|t| {
        let [a, b, c] = corners(t);
        let back = scale(unit(cross(sub(b, a), sub(c, a))), -2.0 * small);
        let inside = (0..3).fold(Polygon::new(&[a, b, c].map(|q| add(q, back))), |part, d| {
            let to = half[d] - small;
            part.half(d, p[d] - to, true).half(d, p[d] + to, false)
        });
        if inside.corners().is_empty() {
            f64::INFINITY
        } else {
            0.0
        }
    })
}

/// A box that no place is close to.
const NOWHERE: (Vec3, Vec3) = ([f64::MAX; 3], [f64::MAX; 3]);

fn as_triangle((min, max): (Vec3, Vec3)) -> [Vec3; 3] {
    [min, max, max]
}

fn to_box(p: Vec3, (min, max): (Vec3, Vec3)) -> f64 {
    length([0, 1, 2].map(|d| (min[d] - p[d]).max(p[d] - max[d]).max(0.0)))
}

fn unit(a: Vec3) -> Vec3 {
    let long = length(a);
    if long > 0.0 { scale(a, 1.0 / long) } else { a }
}

/// The smallest of the three.
fn height([a, b, c]: [Vec3; 3]) -> f64 {
    let longest = length(sub(b, a)).max(length(sub(c, b))).max(length(sub(a, c)));
    if longest > 0.0 {
        length(cross(sub(b, a), sub(c, a))) / longest
    } else {
        0.0
    }
}

/// To `p` from the closest place of the triangle, which is given as the weights of the corners as well.
fn line(p: Vec3, corners: [Vec3; 3]) -> (Vec3, [f64; 3]) {
    let (_, weights) = closest(p, corners);
    let place = (0..3).fold([0.0; 3], |sum, k| add(sum, scale(corners[k], weights[k])));
    (sub(p, place), weights)
}

/// From one of its sides into the triangle, square to that and of length 1.
fn into(corners: [Vec3; 3], from: Vec3, to: Vec3) -> Vec3 {
    let along = unit(sub(to, from));
    let middle = corners
        .into_iter()
        .fold([0.0; 3], |sum, p| add(sum, scale(sub(p, from), 1.0 / 3.0)));
    unit(sub(middle, scale(along, dot(middle, along))))
}
