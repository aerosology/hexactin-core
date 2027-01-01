use crate::memory::{numbered, room_for};
use crate::vector::{Vec3, add, bounds, length};
use topo_core::job::{Context, JobError, try_vec};

/// Of [`Tree::along`] where only rounding matters
pub const MARGIN: f64 = 1e-9;

/// Triangles in a box that is not divided.
const FEW: usize = 4;

/// Boxes around triangles, halved again and again. Box `i` consists of the boxes `2 i + 1` and `2 i + 2`.
pub struct Tree {
    /// In the order of the smallest boxes.
    order: Vec<u32>,
    boxes: Vec<(Vec3, Vec3)>,
}

impl Tree {
    /// `corners` gives the triangles from 0 to `count` - 1; there has to be one.
    pub fn new(count: usize, corners: &dyn Fn(u32) -> [Vec3; 3], cx: &Context<'_>) -> Result<Self, JobError> {
        let levels = count.div_ceil(FEW).next_power_of_two().trailing_zeros();
        let mut tree = Self {
            order: numbered(count)?,
            boxes: try_vec(([0.0; 3], [0.0; 3]), (2 << levels) - 1)?,
        };
        let mut around: Vec<(Vec3, Vec3)> = room_for(count)?;
        around.extend((0..count as u32).map(|t| bounds(&corners(t))));
        tree.build(0, 0, count, &around, cx)?;
        Ok(tree)
    }

    fn is_last(&self, node: usize) -> bool {
        2 * node + 1 >= self.boxes.len()
    }

    /// `boxes` are those of the triangles.
    fn build(
        &mut self,
        node: usize,
        first: usize,
        end: usize,
        boxes: &[(Vec3, Vec3)],
        cx: &Context<'_>,
    ) -> Result<(), JobError> {
        cx.check_cancelled()?;
        let grow = |(min, max): &mut (Vec3, Vec3), (low, high): (Vec3, Vec3)| {
            for d in 0..3 {
                min[d] = min[d].min(low[d]);
                max[d] = max[d].max(high[d]);
            }
        };
        let nothing = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        // Around the triangles, and around the middles of their own boxes (twice the coordinates).
        let (mut around, mut middles) = (nothing, nothing);
        let middle = |t: u32| {
            let (low, high) = boxes[t as usize];
            add(low, high)
        };
        for t in &self.order[first..end] {
            grow(&mut around, boxes[*t as usize]);
            grow(&mut middles, (middle(*t), middle(*t)));
        }
        self.boxes[node] = around;
        if self.is_last(node) {
            return Ok(());
        }
        let long = |d: usize| middles.1[d] - middles.0[d];
        let axis = (0..3).fold(0, |a, b| if long(b) > long(a) { b } else { a });
        let half = (end - first) / 2;
        if first < end {
            let along = |t: u32| boxes[t as usize].0[axis] + boxes[t as usize].1[axis];
            self.order[first..end].select_nth_unstable_by(half, |a, b| along(*a).total_cmp(&along(*b)).then(a.cmp(b)));
        }
        self.build(2 * node + 1, first, first + half, boxes, cx)?;
        self.build(2 * node + 2, first + half, end, boxes, cx)
    }

    pub fn nearest(&self, p: Vec3, distance: &dyn Fn(u32) -> f64) -> f64 {
        self.nearest_within(p, f64::INFINITY, distance)
    }

    /// The same where it is known to be at most `limit` away: then less has to be looked at.
    pub fn nearest_within(&self, p: Vec3, limit: f64, distance: &dyn Fn(u32) -> f64) -> f64 {
        let mut least = limit;
        self.nearer(0, 0, self.order.len(), p, distance, &mut least);
        least
    }

    pub fn any_within(&self, p: Vec3, limit: f64, distance: &dyn Fn(u32) -> f64) -> bool {
        self.within(0, 0, self.order.len(), p, limit, distance)
    }

    /// Stops at the first triangle within the limit.
    fn within(
        &self,
        node: usize,
        first: usize,
        end: usize,
        p: Vec3,
        limit: f64,
        distance: &dyn Fn(u32) -> f64,
    ) -> bool {
        if self.is_last(node) {
            return self.order[first..end].iter().any(|t| distance(*t) <= limit);
        }
        let middle = first + (end - first) / 2;
        let left = (self.far(2 * node + 1, p), 2 * node + 1, first, middle);
        let right = (self.far(2 * node + 2, p), 2 * node + 2, middle, end);
        let both = if right.0 < left.0 { [right, left] } else { [left, right] };
        both.into_iter()
            .any(|(far, node, first, end)| far <= limit && self.within(node, first, end, p, limit, distance))
    }

    /// The distance from the box.
    fn far(&self, node: usize, p: Vec3) -> f64 {
        let (min, max) = self.boxes[node];
        length([0, 1, 2].map(|d| (min[d] - p[d]).max(p[d] - max[d]).max(0.0)))
    }

    fn nearer(&self, node: usize, first: usize, end: usize, p: Vec3, distance: &dyn Fn(u32) -> f64, least: &mut f64) {
        if self.is_last(node) {
            for t in &self.order[first..end] {
                *least = least.min(distance(*t));
            }
            return;
        }
        let middle = first + (end - first) / 2;
        let left = (2 * node + 1, first, middle);
        let right = (2 * node + 2, middle, end);
        let (to_left, to_right) = (self.far(left.0, p), self.far(right.0, p));
        let both = [(to_left, left), (to_right, right)];
        for (far, (node, first, end)) in if to_right < to_left { [both[1], both[0]] } else { both } {
            if far < *least {
                self.nearer(node, first, end, p, distance, least);
            }
        }
    }

    /// Whether `hit` holds for one of the triangles whose boxes the line between two points passes, at most `margin` away
    /// along each axis. Flat boxes are common, so rounding needs one.
    pub fn along(&self, from: Vec3, to: Vec3, margin: f64, hit: &dyn Fn(u32) -> bool) -> bool {
        self.passes(0, 0, self.order.len(), [from, to], margin, hit)
    }

    fn passes(
        &self,
        node: usize,
        first: usize,
        end: usize,
        line: [Vec3; 2],
        margin: f64,
        hit: &dyn Fn(u32) -> bool,
    ) -> bool {
        // The share of the line in the box
        let [from, to] = line;
        let (min, max) = self.boxes[node];
        let (mut enter, mut leave) = (0.0f64, 1.0f64);
        for d in 0..3 {
            let step = to[d] - from[d];
            let (low, high) = (min[d] - from[d] - margin, max[d] - from[d] + margin);
            if step == 0.0 {
                if low > 0.0 || high < 0.0 {
                    return false;
                }
            } else {
                let (a, b) = (low / step, high / step);
                enter = enter.max(a.min(b));
                leave = leave.min(a.max(b));
            }
        }
        if enter > leave {
            return false;
        }
        if self.is_last(node) {
            return self.order[first..end].iter().any(|t| hit(*t));
        }
        let middle = first + (end - first) / 2;
        self.passes(2 * node + 1, first, middle, line, margin, hit)
            || self.passes(2 * node + 2, middle, end, line, margin, hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::place::zone::distance;
    use topo_core::job::CancelWord;
    use topo_core::pool::Pool;

    #[test]
    fn a_search_finds_what_looking_at_every_triangle_finds() {
        let mut last = 1u64;
        let mut random = || {
            last = last.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (last >> 40) as f64 / (1u64 << 24) as f64
        };
        let mut place = |wide: f64| [0; 3].map(|_| wide * random());
        let triangles: Vec<[Vec3; 3]> = (0..300)
            .map(|_| {
                let at = place(1.0);
                [at, add(at, place(0.1)), add(at, place(0.1))]
            })
            .collect();
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        for count in [1, 5, 300] {
            let tree = Tree::new(count, &|t| triangles[t as usize], &cx).unwrap();
            for _ in 0..200 {
                let p = place(1.5);
                let off = |t: u32| distance(p, triangles[t as usize]);
                let least = (0..count as u32).map(off).fold(f64::INFINITY, f64::min);
                assert_eq!(tree.nearest(p, &off), least);
                assert!(tree.any_within(p, least, &off) && !tree.any_within(p, least.next_down(), &off));
            }
        }
    }
}
