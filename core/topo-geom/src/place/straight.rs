use super::clip::Polygon;
use super::tree::Tree;
use super::zone::{ROUNDING, closest};
use crate::memory::{make_room, push};
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use std::cell::RefCell;
use topo_core::job::{Context, JobError};

/// For rounding, as a share of the extent of all triangles: those side by side may lie that far apart, and flatter ones
/// are left out.
const GAP: f64 = 1e-9;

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
    rim: Vec<[Vec3; 2]>,
    /// `None` around a closed surface.
    along_rim: Option<Tree>,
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
}

impl Straight {
    /// `tree` is that of all triangles.
    pub fn new(
        count: usize,
        corners: Corners<'_>,
        tree: &Tree,
        depth: f64,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let (mut min, mut max) = bounds(&corners(0));
        for t in 1..count as u32 {
            let (low, high) = bounds(&corners(t));
            min = [0, 1, 2].map(|d| min[d].min(low[d]));
            max = [0, 1, 2].map(|d| max[d].max(high[d]));
        }
        let gap = GAP * length(sub(max, min));
        let is_flat = |t: u32| height(corners(t)) <= gap;
        let (mut ends, mut boxes, mut rim) = (vec![], vec![], vec![]);
        make_room(&mut ends, count)?;
        make_room(&mut boxes, count)?;
        for t in 0..count as u32 {
            if t.is_multiple_of(256) {
                cx.check_cancelled()?;
            }
            let own = corners(t);
            let normal = unit(cross(sub(own[1], own[0]), sub(own[2], own[0])));
            let mut sides = [Side {
                out: normal,
                next: None,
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
                let next = RefCell::new(None);
                tree.any_within(middle, gap, &|n| {
                    if n != t && !is_flat(n) && length(line(middle, corners(n)).0) <= gap {
                        *next.borrow_mut() = Some(into(corners(n), from, to));
                    }
                    f64::INFINITY
                });
                let next = next.into_inner();
                sides[i] = Side { out, next };
                match next {
                    None => push(&mut rim, [from, to])?,
                    // Only a wall that the material goes around has something between the normals.
                    Some(next) if dot(next, normal) > 0.0 => {
                        lean = lean.max(if dot(next, out) > 0.0 { dot(next, normal) } else { 1.0 } + LEAN);
                    }
                    Some(_) => {}
                }
            }
            let back = scale(normal, -depth);
            let (low, high) = bounds(&[own, own.map(|p| add(p, back))].concat());
            let beside = lean * depth + gap;
            boxes.push((low.map(|x| x - beside), high.map(|x| x + beside)));
            ends.push(Ends { normal, sides });
        }
        let on_rim = |n: u32| {
            let [from, to] = rim[n as usize];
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
        })
    }

    /// Whether `p` lies straight behind a triangle and close enough.
    pub fn has(&self, p: Vec3, tree: &Tree, corners: Corners<'_>) -> bool {
        self.behind.any_within(p, 0.0, &|t| {
            if self.is_behind(p, t, tree, corners) {
                0.0
            } else {
                f64::INFINITY
            }
        })
    }

    /// Whether everything around `p` that is as close as `reach` lies straight behind the triangles, which are `far` away.
    pub fn has_all(&self, p: Vec3, reach: f64, far: f64, tree: &Tree, corners: Corners<'_>) -> bool {
        let to_rim = |n: u32| {
            let [from, to] = self.rim[n as usize];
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

    fn is_behind(&self, p: Vec3, t: u32, tree: &Tree, corners: Corners<'_>) -> bool {
        let own = corners(t);
        let (line, weights) = line(p, own);
        let long = length(line);
        if long > self.depth || dot(line, self.ends[t as usize].normal) > 0.0 {
            return false;
        }
        let leans = |along: Vec3| dot(line, along) > LEAN * long + self.gap;
        // At a corner any of the triangles around it can be closer or end there.
        if let Some(k) = weights.iter().position(|w| *w >= 1.0 - ROUNDING) {
            let stops = |n: u32| {
                let other = corners(n);
                let at = |i: usize| length(sub(other[i % 3], own[k])) <= self.gap;
                let ends = |i: usize| (at(i) || at(i + 1)) && self.ends[n as usize].sides[i].next.is_none();
                closest(p, other).0 < long * (1.0 - 0.5 * LEAN * LEAN)
                    || (0..3).any(|i| ends(i) && leans(self.ends[n as usize].sides[i].out))
            };
            return !tree.any_within(own[k], self.gap, &|n| {
                let touches = || closest(own[k], corners(n)).0 <= self.gap;
                if self.boxes[n as usize] != NOWHERE && touches() && stops(n) {
                    0.0
                } else {
                    f64::INFINITY
                }
            });
        }
        // The corner across from a side has no weight on it.
        !(0..3).any(|i| {
            let Side { out, next } = self.ends[t as usize].sides[i];
            weights[(i + 2) % 3] <= ROUNDING && leans(out) && next.is_none_or(leans)
        })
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
