use crate::memory::numbered;
use crate::vector::{Vec3, add, bounds, length};
use topo_core::job::{Context, JobError, try_vec};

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
        tree.build(0, 0, count, corners, cx)?;
        Ok(tree)
    }

    fn is_last(&self, node: usize) -> bool {
        2 * node + 1 >= self.boxes.len()
    }

    fn build(
        &mut self,
        node: usize,
        first: usize,
        end: usize,
        corners: &dyn Fn(u32) -> [Vec3; 3],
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
            let (low, high) = bounds(&corners(t));
            add(low, high)
        };
        for t in &self.order[first..end] {
            grow(&mut around, bounds(&corners(*t)));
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
            self.order[first..end].select_nth_unstable_by(half, |a, b| {
                middle(*a)[axis].total_cmp(&middle(*b)[axis]).then(a.cmp(b))
            });
        }
        self.build(2 * node + 1, first, first + half, corners, cx)?;
        self.build(2 * node + 2, first + half, end, corners, cx)
    }

    pub fn nearest(&self, p: Vec3, distance: &dyn Fn(u32) -> f64) -> f64 {
        let mut least = f64::INFINITY;
        self.nearer(0, 0, self.order.len(), p, distance, &mut least);
        least
    }

    pub fn any_within(&self, p: Vec3, limit: f64, distance: &dyn Fn(u32) -> f64) -> bool {
        let mut least = limit.next_up();
        self.nearer(0, 0, self.order.len(), p, distance, &mut least);
        least <= limit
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
        let far = |node: usize| {
            let (min, max) = self.boxes[node];
            length([0, 1, 2].map(|d| (min[d] - p[d]).max(p[d] - max[d]).max(0.0)))
        };
        let (to_left, to_right) = (far(left.0), far(right.0));
        let both = [(to_left, left), (to_right, right)];
        for (far, (node, first, end)) in if to_right < to_left { [both[1], both[0]] } else { both } {
            if far < *least {
                self.nearer(node, first, end, p, distance, least);
            }
        }
    }

    /// Whether `hit` holds for one of the triangles whose boxes the line between two points passes.
    pub fn along(&self, from: Vec3, to: Vec3, hit: &dyn Fn(u32) -> bool) -> bool {
        self.passes(0, 0, self.order.len(), from, to, hit)
    }

    fn passes(&self, node: usize, first: usize, end: usize, from: Vec3, to: Vec3, hit: &dyn Fn(u32) -> bool) -> bool {
        // The share of the line in the box. The margin is for rounding: flat boxes are common.
        const MARGIN: f64 = 1e-9;
        let (min, max) = self.boxes[node];
        let (mut enter, mut leave) = (0.0f64, 1.0f64);
        for d in 0..3 {
            let step = to[d] - from[d];
            let (low, high) = (min[d] - from[d] - MARGIN, max[d] - from[d] + MARGIN);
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
        self.passes(2 * node + 1, first, middle, from, to, hit) || self.passes(2 * node + 2, middle, end, from, to, hit)
    }
}
