use crate::vector::Vec3;
use topo_core::job::JobError;

/// Six cuts along x, y and z leave a triangle at most nine corners. The rest is for rounding, which can bend a side
/// that lies almost in a border.
const MOST: usize = 12;

#[derive(Clone, Copy)]
pub struct Polygon {
    corners: [Vec3; MOST],
    count: usize,
}

impl Polygon {
    pub fn new(corners: &[Vec3]) -> Self {
        let mut polygon = Self::EMPTY;
        corners.iter().for_each(|p| polygon.push(*p));
        polygon
    }

    const EMPTY: Self = Self {
        corners: [[0.0; 3]; MOST],
        count: 0,
    };

    fn push(&mut self, p: Vec3) {
        // A corner beyond the room can only come from rounding, and is as good as on the side between its neighbors.
        if self.count < MOST {
            self.corners[self.count] = p;
            self.count += 1;
        }
    }

    pub fn corners(&self) -> &[Vec3] {
        &self.corners[..self.count]
    }

    pub fn triangles(&self) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        let c = self.corners();
        (2..c.len()).map(move |i| [c[0], c[i - 1], c[i]])
    }

    /// The part on one side of a plane across `axis`.
    pub fn half(&self, axis: usize, at: f64, above: bool) -> Self {
        let inside = |p: Vec3| if above { p[axis] >= at } else { p[axis] <= at };
        let mut out = Self::EMPTY;
        let corners = self.corners();
        for (i, p) in corners.iter().enumerate() {
            let q = corners[(i + 1) % corners.len()];
            if inside(*p) {
                out.push(*p);
            }
            if inside(*p) != inside(q) && p[axis] != at && q[axis] != at {
                // From the lower end on, so that both triangles at an edge get the same point.
                let (a, b) = if p[axis] < q[axis] { (*p, q) } else { (q, *p) };
                let t = (at - a[axis]) / (b[axis] - a[axis]);
                let mut cut = [0, 1, 2].map(|d| a[d] + t * (b[d] - a[d]));
                cut[axis] = at;
                out.push(cut);
            }
        }
        out
    }

    /// The part in the slabs from `first` to before `end` along `axis`, each 1 thick. The first and the last of `count`
    /// slabs have no outer end: nothing gets lost where rounding puts a point outside the grid.
    pub fn between(&self, axis: usize, first: usize, end: usize, count: usize) -> Self {
        let mut out = *self;
        if first > 0 {
            out = out.half(axis, first as f64, true);
        }
        if end < count {
            out = out.half(axis, end as f64, false);
        }
        out
    }

    /// Calls `visit` with every slab the polygon passes through and the part in it, until one fails.
    pub fn slabs(
        &self,
        axis: usize,
        count: usize,
        mut visit: impl FnMut(usize, &Self) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        if self.count < 3 {
            return Ok(());
        }
        let (min, max) = self
            .corners()
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), p| {
                (min.min(p[axis]), max.max(p[axis]))
            });
        // A conversion to an integer ends at 0.
        let first = (min.floor() as usize).min(count - 1);
        let last = ((max.ceil() - 1.0) as usize).min(count - 1).max(first);
        if first == last {
            return visit(first, self);
        }
        for slab in first..=last {
            visit(slab, &self.between(axis, slab, slab + 1, count))?;
        }
        Ok(())
    }

    /// Calls `visit` with every cell of size 1 the polygon passes through and the part in it, until one fails.
    pub fn cells(
        &self,
        count: [usize; 3],
        mut visit: impl FnMut([usize; 3], &Self) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        self.slabs(2, count[2], |k, layer| {
            layer.slabs(1, count[1], |j, row| {
                row.slabs(0, count[0], |i, part| visit([i, j, k], part))
            })
        })
    }
}
