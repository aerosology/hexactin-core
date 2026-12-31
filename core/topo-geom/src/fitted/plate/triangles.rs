//! A plane region in triangles of about the same size, with the pieces of its rim among their edges.

use super::outline::{Near, Outline};
use super::{Point, across, less, minus};

pub const NONE: u32 = u32::MAX;

pub struct Edge {
    pub points: [u32; 2],
    /// The triangles beside it and which of their corners is opposite; the second is `NONE` at the rim.
    pub sides: [(u32, u8); 2],
}

pub struct Triangles {
    pub points: Vec<Point>,
    /// Counterclockwise
    pub corners: Vec<[u32; 3]>,
    pub edges: Vec<Edge>,
    /// For each triangle the edges opposite its corners
    pub edges_of: Vec<[u32; 3]>,
    /// The edge of each piece of the rim, in the order of the outline
    pub rim: Vec<u32>,
}

struct Mesh {
    points: Vec<Point>,
    corners: Vec<[u32; 3]>,
    /// The triangle opposite each corner
    beside: Vec<[u32; 3]>,
    /// Those that were replaced
    gone: Vec<bool>,
}

fn doubled(a: Point, b: Point, c: Point) -> f64 {
    across(minus(b, a), minus(c, a))
}

impl Mesh {
    /// The triangle with `p`, on a way from triangle `t` on.
    fn find(&self, mut t: usize, p: Point) -> Option<usize> {
        for _ in 0..4 * self.corners.len() + 100 {
            let at = self.corners[t].map(|c| self.points[c as usize]);
            let beyond = (0..3)
                .map(|i| (doubled(at[(i + 1) % 3], at[(i + 2) % 3], p), i))
                .min_by(|a, b| a.0.total_cmp(&b.0))?;
            if beyond.0 >= 0.0 || self.beside[t][beyond.1] == NONE {
                return (beyond.0 >= 0.0).then_some(t);
            }
            t = self.beside[t][beyond.1] as usize;
        }
        None
    }

    fn circle_has(&self, t: usize, p: Point) -> bool {
        let [a, b, c] = self.corners[t].map(|c| minus(self.points[c as usize], p));
        let square = |a: Point| a[0] * a[0] + a[1] * a[1];
        let parts = [
            square(a) * across(b, c),
            square(b) * across(c, a),
            square(c) * across(a, b),
        ];
        let size = parts.iter().map(|x| x.abs()).sum::<f64>();
        parts.iter().sum::<f64>() > 1e-10 * size
    }

    /// Adds point `n` as Bowyer and Watson do; returns one of the new triangles.
    fn insert(&mut self, n: u32, from: usize) -> Option<usize> {
        let p = self.points[n as usize];
        let start = self.find(from, p)?;
        self.gone[start] = true;
        let (mut open, mut around) = (vec![start], vec![]);
        while let Some(t) = open.pop() {
            for i in 0..3 {
                let next = self.beside[t][i];
                if next != NONE && self.gone[next as usize] {
                    continue;
                }
                if next != NONE && self.circle_has(next as usize, p) {
                    self.gone[next as usize] = true;
                    open.push(next as usize);
                } else {
                    around.push((t, i, next));
                }
            }
        }
        // A triangle that was asked before its neighbor went is no longer around.
        around.retain(|(_, _, next)| *next == NONE || !self.gone[*next as usize]);
        let first = self.corners.len();
        for (t, i, next) in &around {
            let [a, b] = [1, 2].map(|k| self.corners[*t][(i + k) % 3]);
            if doubled(p, self.points[a as usize], self.points[b as usize]) <= 0.0 {
                return None;
            }
            let own = self.corners.len() as u32;
            if *next != NONE {
                let back = self.beside[*next as usize].iter().position(|s| *s == *t as u32)?;
                self.beside[*next as usize][back] = own;
            }
            self.corners.push([n, a, b]);
            self.beside.push([*next, NONE, NONE]);
            self.gone.push(false);
        }
        for t in first..self.corners.len() {
            let to = self.corners[t][2];
            let next = first + self.corners[first..].iter().position(|c| c[1] == to)?;
            self.beside[t][1] = next as u32;
            self.beside[next][2] = t as u32;
        }
        Some(first)
    }
}

/// Points along the rim at about the distance `size`, and in rows between them. None where parts of the rim are too close
/// to each other for this size.
pub fn triangles(outline: &Outline, near: &Near<'_>, size: f64) -> Option<Triangles> {
    let mut points = outline.points.clone();
    let count = points.len();
    let (min, max) = outline.bounds();
    // Beside the region as well, so that its rim has points on both sides.
    let margin = 2.5 * size;
    let height = size * 0.75f64.sqrt();
    let mut row = 0;
    loop {
        let y = min[1] - margin + (f64::from(row) + 0.31) * height;
        if y > max[1] + margin {
            break;
        }
        let crossed = outline.crossed(y);
        let shift = 0.27 + 0.5 * f64::from(row % 2);
        for i in 0..((max[0] - min[0] + 2.0 * margin) / size) as usize + 1 {
            let p = [min[0] - margin + (i as f64 + shift) * size, y];
            let is_inside = crossed.partition_point(|x| *x < p[0]) % 2 == 1;
            let off = near.nearest(p, margin).map_or(f64::INFINITY, |n| n.off);
            if off > 0.6 * size && (is_inside || off < margin) {
                points.push(p);
            }
        }
        row += 1;
    }
    let mut order: Vec<u32> = (0..points.len() as u32).collect();
    let strip = |p: &Point| ((p[1] - min[1]) / (3.0 * size)).floor() as i64;
    order.sort_by(|a, b| {
        let [a, b] = [a, b].map(|i| points[*i as usize]);
        let way = if strip(&a) % 2 == 0 {
            a[0].total_cmp(&b[0])
        } else {
            b[0].total_cmp(&a[0])
        };
        strip(&a).cmp(&strip(&b)).then(way).then(a[1].total_cmp(&b[1]))
    });
    let middle = [0, 1].map(|d| 0.5 * (min[d] + max[d]));
    let far = 100.0 * (max[0] - min[0] + max[1] - min[1] + size);
    let outer = points.len() as u32;
    points.extend([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]].map(|[x, y]| [middle[0] + far * x, middle[1] + far * y]));
    let mut mesh = Mesh {
        points,
        corners: vec![[outer, outer + 1, outer + 2]],
        beside: vec![[NONE; 3]],
        gone: vec![false],
    };
    let mut last = 0;
    for n in order {
        last = mesh.insert(n, last)?;
    }

    // The region lies to the left of its rim.
    let mut inside = vec![false; mesh.corners.len()];
    let mut start_of = vec![vec![]; count];
    for (t, corners) in mesh.corners.iter().enumerate().filter(|(t, _)| !mesh.gone[*t]) {
        for (i, a) in corners.iter().enumerate().filter(|(_, a)| (**a as usize) < count) {
            start_of[*a as usize].push((corners[(i + 1) % 3], t as u32, (i + 2) % 3));
        }
    }
    let mut open = vec![];
    for (a, b) in outline.pieces() {
        let (_, t, i) = *start_of[a as usize].iter().find(|(to, ..)| *to == b)?;
        let t = t as usize;
        let beyond = mesh.beside[t][i];
        if beyond != NONE {
            let back = mesh.beside[beyond as usize].iter().position(|s| *s == t as u32)?;
            mesh.beside[beyond as usize][back] = NONE;
        }
        mesh.beside[t][i] = NONE;
        if !inside[t] {
            inside[t] = true;
            open.push(t);
        }
    }
    while let Some(t) = open.pop() {
        for next in mesh.beside[t].into_iter().filter(|n| *n != NONE) {
            if !std::mem::replace(&mut inside[next as usize], true) {
                open.push(next as usize);
            }
        }
    }

    let mut number = vec![NONE; inside.len()];
    let kept: Vec<usize> = (0..inside.len()).filter(|t| inside[*t]).collect();
    kept.iter().enumerate().for_each(|(n, t)| number[*t] = n as u32);
    if kept.iter().any(|t| mesh.corners[*t].iter().any(|p| *p >= outer)) {
        return None;
    }
    let (mut edges, mut edges_of) = (vec![], vec![[NONE; 3]; kept.len()]);
    for (n, t) in kept.iter().enumerate() {
        for i in 0..3 {
            let next = mesh.beside[*t][i];
            let own = (n as u32, i as u8);
            if next == NONE || number[next as usize] > n as u32 {
                let other = if next == NONE {
                    (NONE, 0)
                } else {
                    let back = mesh.beside[next as usize].iter().position(|s| *s == *t as u32)?;
                    edges_of[number[next as usize] as usize][back] = edges.len() as u32;
                    (number[next as usize], back as u8)
                };
                edges_of[n][i] = edges.len() as u32;
                edges.push(Edge {
                    points: [1, 2].map(|k| mesh.corners[*t][(i + k) % 3]),
                    sides: [own, other],
                });
            }
        }
    }
    let rim = outline.pieces().map(|(a, b)| {
        let (_, t, i) = start_of[a as usize].iter().find(|(to, ..)| *to == b)?;
        Some(edges_of[number[*t as usize] as usize][*i])
    });
    let rim = rim.collect::<Option<Vec<u32>>>()?;
    // Whether every side without a neighbor is one of the rim
    if edges.iter().filter(|e| e.sides[1].0 == NONE).count() != rim.len() {
        return None;
    }
    mesh.points.truncate(outer as usize);
    Some(Triangles {
        points: mesh.points,
        corners: kept.iter().map(|t| mesh.corners[*t]).collect(),
        edges,
        edges_of,
        rim,
    })
}

impl Triangles {
    pub fn at(&self, t: usize) -> [Point; 3] {
        self.corners[t].map(|p| self.points[p as usize])
    }

    /// The gradients of the shape functions, and the area
    pub fn gradients(&self, t: usize) -> ([Point; 3], f64) {
        let at = self.at(t);
        let area = 0.5 * doubled(at[0], at[1], at[2]);
        let of = |i: usize| {
            let [x, y] = minus(at[(i + 2) % 3], at[(i + 1) % 3]);
            less([-y, x], 2.0 * area)
        };
        ([of(0), of(1), of(2)], area)
    }

    /// The triangle beyond the edge opposite corner `i`, and its corner opposite that edge
    pub fn beyond(&self, t: usize, i: usize) -> Option<(usize, usize)> {
        let sides = &self.edges[self.edges_of[t][i] as usize].sides;
        let other = if sides[0].0 == t as u32 { sides[1] } else { sides[0] };
        (other.0 != NONE).then_some((other.0 as usize, usize::from(other.1)))
    }

    pub fn corner(&self, t: usize, point: u32) -> Option<usize> {
        self.corners[t].iter().position(|p| *p == point)
    }
}
