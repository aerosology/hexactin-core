//! What lies inside of a closed surface, as the body of a zone.

use super::shape::Shape;
use super::tree::Tree;
use crate::Surface;
use crate::vector::Vec3;
use std::cell::{Cell, RefCell};
use topo_core::discretization::{Grid, number};
use topo_core::job::{Context, JobError};

/// Single precision of files, as a share of the largest coordinate: a place this close to the surface belongs to the body, on
/// every side of it alike.
const SLACK: f64 = 1e-6;

pub struct Enclosed {
    triangles: Vec<[Vec3; 3]>,
    min: Vec3,
    max: Vec3,
    tree: Tree,
    slack: f64,
}

/// Where a line along z goes through the surface, from below: the height, and 1 where it enters or -1 where it leaves.
type Crossings = Vec<(f64, i32)>;

impl Enclosed {
    /// Refuses a surface that is not closed. `name` is that of the surface in errors.
    pub fn new(surface: &Surface, name: &str, cx: &Context<'_>) -> Result<Self, JobError> {
        let Shape {
            triangles, min, max, ..
        } = Shape::named(surface, name, cx)?;
        let tree = Tree::new(triangles.len(), &|t| triangles[t as usize], cx)?;
        let largest = min.iter().chain(&max).fold(0.0, |most: f64, x| most.max(x.abs()));
        Ok(Self {
            triangles,
            min,
            max,
            tree,
            slack: SLACK * largest,
        })
    }

    /// Calls `visit` with every cell whose center lies inside.
    pub fn cells(&self, grid: &Grid, cx: &Context<'_>, visit: &mut dyn FnMut(usize)) -> Result<(), JobError> {
        let Grid { cells, size, origin } = *grid;
        let center = |d: usize, n: usize| origin[d] + (n as f64 + 0.5) * size[d];
        for j in 0..cells[1] {
            cx.check_cancelled()?;
            for i in 0..cells[0] {
                let mut lines = self.lines(center(0, i), center(1, j));
                if lines.is_empty() {
                    continue;
                }
                for k in 0..cells[2] {
                    if lines.iter_mut().any(|line| line.is_inside(center(2, k))) {
                        visit(number(cells, [i, j, k]));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn has(&self, [x, y, z]: Vec3) -> bool {
        (self.min[2] - self.slack..=self.max[2] + self.slack).contains(&z)
            && self.lines(x, y).iter_mut().any(|line| line.is_inside(z))
    }

    /// The line through x and y, or four around it where it runs along a wall or an edge; none where nothing is.
    fn lines(&self, x: f64, y: f64) -> Vec<Line> {
        let (clear, line) = self.line(x, y);
        if clear {
            return if line.is_empty() { vec![] } else { vec![Line::new(line)] };
        }
        // One in each quarter, and askew, so that they rarely run along the same edge again.
        let beside = |way: f64| way * self.slack;
        let around = [(2.0, 0.7), (-0.7, 2.0), (-2.0, -0.7), (0.7, -2.0)];
        around
            .map(|(a, b)| Line::new(self.line(x + beside(a), y + beside(b)).1))
            .into()
    }

    /// Also returns whether the line stays clear of all edges.
    fn line(&self, x: f64, y: f64) -> (bool, Crossings) {
        let (is_clear, all) = (Cell::new(true), RefCell::new(vec![]));
        let (from, to) = ([x, y, self.min[2]], [x, y, self.max[2]]);
        self.tree.along(from, to, self.slack, &|t| {
            let (off, one) = crossing(self.triangles[t as usize], x, y);
            is_clear.set(is_clear.get() && off > self.slack);
            // So that a place on the surface is inside
            all.borrow_mut()
                .extend(one.map(|(height, way)| (height - f64::from(way) * self.slack, way)));
            false
        });
        let mut all = all.into_inner();
        all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        (is_clear.get(), all)
    }
}

/// Goes up along its crossings.
struct Line {
    all: Crossings,
    next: usize,
    around: i32,
}

impl Line {
    fn new(all: Crossings) -> Self {
        Self {
            all,
            next: 0,
            around: 0,
        }
    }

    /// `z` must not be lower than the time before. Where bodies overlap, the line has entered more than once.
    fn is_inside(&mut self, z: f64) -> bool {
        while let Some((_, way)) = self.all.get(self.next).filter(|(height, _)| *height <= z) {
            self.around += way;
            self.next += 1;
        }
        self.around != 0 && self.next < self.all.len()
    }
}

/// How far the line along z is from the border of the triangle as seen from above, and where it goes through it, if it does.
fn crossing([a, b, c]: [Vec3; 3], x: f64, y: f64) -> (f64, Option<(f64, i32)>) {
    // Twice the area between the line and an edge, positive to the left of it, and whether it is there. Both triangles at an edge
    // compute it from the same end, so that a line on the edge goes through exactly one of them.
    let beside = |p: Vec3, q: Vec3| {
        let from = |p: Vec3, q: Vec3| (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]);
        if p < q {
            let area = from(p, q);
            (area, area >= 0.0)
        } else {
            let area = -from(q, p);
            (area, area > 0.0)
        }
    };
    let [(u, left), (v, of_second), (w, of_third)] = [beside(b, c), beside(c, a), beside(a, b)];
    let is_in = left == of_second && left == of_third;
    let whole = u + v + w;
    let to = |p: Vec3, q: Vec3| {
        let (along, across) = (q[0] - p[0], q[1] - p[1]);
        let square = along * along + across * across;
        let t = if square > 0.0 {
            (((x - p[0]) * along + (y - p[1]) * across) / square).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (dx, dy) = (x - p[0] - t * along, y - p[1] - t * across);
        (dx * dx + dy * dy).sqrt()
    };
    let off = to(a, b).min(to(b, c)).min(to(c, a));
    // Seen from above, a triangle that faces up runs to the left.
    let way = if left { -1 } else { 1 };
    let height = || {
        // One that stands upright has no area from above.
        let (low, high) = (a[2].min(b[2]).min(c[2]), a[2].max(b[2]).max(c[2]));
        ((u * a[2] + v * b[2] + w * c[2]) / whole).max(low).min(high)
    };
    (off, is_in.then(|| (height(), way)))
}
