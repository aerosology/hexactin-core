//! Triangles with the distances to them: the sides of the part, and faces.

use crate::Surface;
use crate::place::tree::Tree;
use crate::place::zone::closest;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use std::cell::{Cell, RefCell};
use topo_core::job::{Context, JobError};

/// Triangles that share the nearest point have the same distance up to this factor.
const SAME: f64 = 1.0 + 1e-9;

/// The mirror image across the plane through 0 normal to an axis
pub fn image(axis: usize, mut p: Vec3) -> Vec3 {
    p[axis] = -p[axis];
    p
}

#[derive(Clone, Copy)]
pub struct Nearest {
    pub off: f64,
    /// From there
    pub way: Vec3,
    pub normal: Vec3,
    /// By its place in `corners`
    pub triangle: u32,
    /// Of its corners
    pub weights: Vec3,
}

pub struct Triangles {
    pub corners: Vec<[Vec3; 3]>,
    /// Number in the surface of the part
    pub ids: Vec<u32>,
    pub tree: Tree,
}

impl Triangles {
    /// `None` without any.
    pub fn new(corners: Vec<[Vec3; 3]>, ids: Vec<u32>, cx: &Context<'_>) -> Result<Option<Self>, JobError> {
        if corners.is_empty() {
            return Ok(None);
        }
        let tree = Tree::new(corners.len(), &|t| corners[t as usize], cx)?;
        Ok(Some(Self { corners, ids, tree }))
    }

    /// Of a closed surface whose sides may all look inwards, seen from `middle`
    pub fn closed(surface: &Surface, middle: Vec3, cx: &Context<'_>) -> Result<Option<Self>, JobError> {
        let corners = surface.triangles.iter();
        let corners = corners.map(|t| t.map(|p| sub(surface.points[p as usize], middle)));
        let mut corners: Vec<[Vec3; 3]> = corners.collect();
        if corners.iter().map(|[a, b, c]| dot(*a, cross(*b, *c))).sum::<f64>() < 0.0 {
            corners.iter_mut().for_each(|t| t.swap(1, 2));
        }
        let ids = (0..corners.len() as u32).collect();
        Self::new(corners, ids, cx)
    }

    /// From the nearest point that is not on a triangle in `without`, sorted by number: the way to `p`, and the normal there. `None`
    /// unless it is less than `limit` away.
    pub fn nearest(&self, p: Vec3, without: &[u32], limit: f64) -> Option<(f64, Vec3, Vec3)> {
        let Nearest { off, way, normal, .. } = self.nearest_point(p, without, limit)?;
        Some((off, way, normal))
    }

    /// The same with the triangle that it is on
    pub fn nearest_point(&self, p: Vec3, without: &[u32], limit: f64) -> Option<Nearest> {
        let best = Cell::new(Nearest {
            off: f64::INFINITY,
            way: [0.0; 3],
            normal: [0.0; 3],
            triangle: 0,
            weights: [0.0; 3],
        });
        // Above the triangle, relative to it
        let best_height = Cell::new(0.0);
        self.tree.nearest_within(p, limit, &|t| {
            if !without.is_empty() && without.binary_search(&self.ids[t as usize]).is_ok() {
                return f64::INFINITY;
            }
            let corners @ [a, b, c] = self.corners[t as usize];
            let (off, weights) = closest(p, corners);
            let before = best.get().off;
            if off <= before * SAME {
                let at = corners
                    .iter()
                    .zip(weights)
                    .fold([0.0; 3], |sum, (c, w)| add(sum, scale(*c, w)));
                let across = cross(sub(b, a), sub(c, a));
                let normal = scale(across, 1.0 / length(across).max(f64::MIN_POSITIVE));
                let way = sub(p, at);
                let height = dot(way, normal).abs();
                // Of several at a corner, the one that looks at the place most directly knows the side.
                if off * SAME < before || height > best_height.get() {
                    best_height.set(height);
                    best.set(Nearest {
                        off,
                        way,
                        normal,
                        triangle: t,
                        weights,
                    });
                }
            }
            off * SAME
        });
        // One that is farther away need not be the nearest.
        Some(best.get()).filter(|best| best.off < limit)
    }

    /// Positive inside of a closed surface, with its slope
    pub fn inside(&self, p: Vec3, without: &[u32], limit: f64) -> Option<(f64, Vec3)> {
        let (off, way, normal) = self.nearest(p, without, limit)?;
        let sign = if dot(way, normal) > 0.0 { -1.0 } else { 1.0 };
        let slope = if off > 0.0 {
            scale(way, sign / off)
        } else {
            scale(normal, -1.0)
        };
        Some((sign * off, slope))
    }

    /// Of a closed surface
    pub fn contains(&self, p: Vec3) -> bool {
        self.inside(p, &[], f64::INFINITY).is_some_and(|(room, _)| room > 0.0)
    }

    /// Of a place at most `reach` outside of a closed surface, its mirror image in the nearest side. What holds there goes on beyond that
    /// side, so that a cut along it leaves no film of a zone that ends there. Of a place within `on` of a side, one a little further in: many
    /// zones end there, and only inside is clear which one goes on.
    pub fn image_within(&self, p: Vec3, reach: f64, on: f64) -> Vec3 {
        let Some((off, way, normal)) = self.nearest(p, &[], reach.max(on)) else {
            return p;
        };
        let is_outside = dot(way, normal) > 0.0;
        if off <= on {
            // So close to it, the way from there is little more than rounding.
            let room = if is_outside { -off } else { off };
            add(p, scale(normal, room - 2.0 * on))
        } else if is_outside && off <= reach {
            sub(p, scale(way, 2.0))
        } else {
            p
        }
    }

    /// How deep a place is inside of a closed surface, negative outside, if that is at most `limit`, and the ways inwards from the nearest
    /// side: from all that are as near, since rounding would choose one of them. Within `on` of a side they are normal to it.
    pub fn inwards(&self, p: Vec3, limit: f64, on: f64) -> Option<(f64, Vec<Vec3>)> {
        const AS_NEAR: f64 = 1.0 + 1e-6;
        let (off, way, normal) = self.nearest(p, &[], limit)?;
        let room = if dot(way, normal) > 0.0 { -off } else { off };
        let ways = RefCell::new(Vec::<Vec3>::new());
        self.tree.any_within(p, on.max(off * AS_NEAR), &|t| {
            let corners @ [a, b, c] = self.corners[t as usize];
            let (far, weights) = closest(p, corners);
            if far <= on.max(off * AS_NEAR) {
                let inwards = if off <= on {
                    let across = cross(sub(b, a), sub(c, a));
                    scale(across, -1.0 / length(across).max(f64::MIN_POSITIVE))
                } else {
                    let at = corners.iter().zip(weights);
                    let at = at.fold([0.0; 3], |sum, (c, w)| add(sum, scale(*c, w)));
                    scale(sub(p, at), 1.0 / room)
                };
                let mut ways = ways.borrow_mut();
                if ways.iter().all(|way| length(sub(*way, inwards)) > 1e-6) {
                    ways.push(inwards);
                }
            }
            f64::INFINITY
        });
        Some((room, ways.into_inner()))
    }

    /// The nearest place on it
    pub fn foot(&self, p: Vec3) -> Vec3 {
        self.nearest(p, &[], f64::INFINITY).map_or(p, |(_, way, _)| sub(p, way))
    }

    pub fn within(&self, p: Vec3, reach: f64) -> bool {
        self.tree
            .any_within(p, reach, &|t| closest(p, self.corners[t as usize]).0)
    }

    /// The numbers of all that are as close as `reach`
    pub fn near(&self, p: Vec3, reach: f64) -> Vec<u32> {
        let found = RefCell::new(vec![]);
        self.tree.any_within(p, reach, &|t| {
            if closest(p, self.corners[t as usize]).0 <= reach {
                found.borrow_mut().push(self.ids[t as usize]);
            }
            f64::INFINITY
        });
        found.into_inner()
    }

    /// Looks to the same side of itself as before.
    pub fn mirrored(&self, axis: usize, cx: &Context<'_>) -> Result<Self, JobError> {
        let corners: Vec<_> = self
            .corners
            .iter()
            .map(|[a, b, c]| [*a, *c, *b].map(|p| image(axis, p)))
            .collect();
        Ok(Self {
            tree: Tree::new(corners.len(), &|t| corners[t as usize], cx)?,
            corners,
            ids: self.ids.clone(),
        })
    }

    /// In the middle of one of them
    pub fn any(&self) -> Vec3 {
        let [a, b, c] = self.corners[0];
        scale(add(add(a, b), c), 1.0 / 3.0)
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        bounds(self.corners.as_flattened())
    }

    pub fn is_like(&self, other: &Self, off: f64) -> bool {
        let lies_on = |one: &Self, other: &Self| {
            one.corners.iter().all(|[a, b, c]| {
                let middle = scale(add(add(*a, *b), *c), 1.0 / 3.0);
                [*a, *b, *c, middle].iter().all(|p| other.within(*p, off))
            })
        };
        lies_on(self, other) && lies_on(other, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    #[test]
    fn only_what_is_within_the_limit_is_found() {
        let (pool, cancel) = (NativePool::new(1).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        // A slanted plane: the boxes around its triangles are nearer than these.
        let corners = (0..800).map(|n| {
            let [x, y] = [n / 2 % 20, n / 40].map(f64::from);
            let all =
                [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[i, j]| [x + f64::from(i), y + f64::from(j), x + f64::from(i)]);
            [all[0], all[1 + n as usize % 2], all[2 + n as usize % 2]]
        });
        let triangles = Triangles::new(corners.collect(), (0..800).collect(), &cx)
            .unwrap()
            .unwrap();
        for n in 0..400 {
            let [x, y, off] = [6.3 + f64::from(n % 7), 0.6 + f64::from(n * 7 % 19), 0.01 * f64::from(n)];
            let p = [x - off * 0.5f64.sqrt(), y, x + off * 0.5f64.sqrt()];
            let found = triangles.nearest(p, &[], 1.995).map(|(off, ..)| off);
            assert_eq!(found.is_some(), off < 1.995, "{off}");
            assert!(found.is_none_or(|found| (found - off).abs() < 1e-9), "{off}: {found:?}");
        }
    }
}
