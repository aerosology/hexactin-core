//! Parts of flat faces and cylinders along three directions at right angles: bricks, and around every cylinder a block of
//! rings that takes the place of the bricks.

use super::mirror;
use super::shapes::{Shapes, across};
use super::{
    Cells, Numbers, around, between, block_width, border, count, divided, even_out, far, in_cells, quality, ringed,
    rows, tidy, unique_edges,
};
use crate::Surface;
use crate::angle::{cos, sin};
use crate::place::tree::{MARGIN, Tree};
use crate::vector::{Vec3, add, cross, dot, length, scale, sub};
use std::cell::Cell;
use topo_core::job::Context;

/// Two faces closer than this lie at the same place, in hundredths of the part.
const SAME: f64 = 0.2;
/// How far from a right angle a face or an axis may be
const SLANT: f64 = 1e-4;

/// Cylinders around one axis, by the frame.
struct Round {
    /// Of the frame
    along: usize,
    center: [f64; 2],
    /// From the smallest on
    radii: Vec<f64>,
    /// Lines on the four sides of its block: two across the first of the other axes, two across the second.
    sides: [f64; 4],
}

impl Round {
    fn others(&self) -> [usize; 2] {
        [(self.along + 1) % 3, (self.along + 2) % 3]
    }

    fn outer(&self) -> f64 {
        self.radii[self.radii.len() - 1]
    }

    fn holds(&self, p: Vec3) -> bool {
        let [u, v] = self.others();
        let [a, b, c, d] = self.sides;
        p[u] > a && p[u] < b && p[v] > c && p[v] < d
    }
}

/// Three directions at right angles: those of the largest face and of the largest one across it.
fn frame(shapes: &Shapes) -> Result<[Vec3; 3], String> {
    let planes = shapes.planes.iter().map(|p| (p.area, p.normal));
    let cylinders = shapes.cylinders.iter().map(|c| (c.area, c.axis));
    let mut directions: Vec<(f64, Vec3)> = planes.chain(cylinders).collect();
    directions.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (_, first) = *directions.first().ok_or("it has neither flat faces nor cylinders")?;
    let second = directions.iter().find(|(_, d)| dot(*d, first).abs() < SLANT);
    let second = second.map_or(across(first), |(_, d)| {
        super::normalized(sub(*d, scale(first, dot(*d, first))))
    });
    let (first, second) = (tidy(first), tidy(second));
    Ok([first, second, cross(first, second)])
}

fn unique(mut all: Vec<f64>) -> Vec<f64> {
    all.sort_by(f64::total_cmp);
    all.dedup_by(|b, a| *b - *a <= SAME);
    all
}

type Lines = [Vec<f64>; 3];

/// The places of the flat faces along each axis with the ends of the part, those without them, and the cylinders,
/// largest first.
fn features(surface: &Surface, shapes: &Shapes, axes: [Vec3; 3]) -> Result<(Lines, Lines, Vec<Round>), String> {
    let along = |direction: Vec3| axes.iter().position(|a| dot(*a, direction).abs() > 1.0 - SLANT);
    let ends = axes.map(|axis| {
        let places = surface.points.iter().map(|p| dot(*p, axis));
        places
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], x| [a.min(x), b.max(x)])
            .to_vec()
    });
    let mut flat = [vec![], vec![], vec![]];
    for plane in &shapes.planes {
        let axis = along(plane.normal).ok_or("a flat face is on a slant")?;
        flat[axis].push(plane.at * dot(axes[axis], plane.normal).signum());
    }
    let mut rounds: Vec<Round> = vec![];
    for c in &shapes.cylinders {
        let axis = along(c.axis).ok_or("a cylinder is on a slant")?;
        let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
        let center = [u, v].map(|d| dot(c.center, axes[d]));
        match rounds
            .iter_mut()
            .find(|r| r.along == axis && far(r.center, center) < SAME)
        {
            Some(round) => round.radii.push(c.radius),
            None => rounds.push(Round {
                along: axis,
                center,
                radii: vec![c.radius],
                sides: [0.0; 4],
            }),
        }
    }
    for round in &mut rounds {
        round.radii = unique(std::mem::take(&mut round.radii));
    }
    rounds.sort_by(|a, b| b.outer().total_cmp(&a.outer()));
    let planes = std::array::from_fn(|d| unique([&ends[d][..], &flat[d]].concat()));
    Ok((planes, flat, rounds))
}

/// Puts a block around every cylinder; its sides take over lines that are close, and become lines otherwise.
fn lay_out(planes: &Lines, flat: &Lines, rounds: &mut [Round], size: f64) -> Lines {
    let mut lines = planes.clone();
    for i in 0..rounds.len() {
        let round = &rounds[i];
        let (radius, others) = (round.outer(), round.others());
        let sides = std::array::from_fn(|side| {
            let (k, sign) = (side / 2, if side % 2 == 0 { -1.0 } else { 1.0 });
            let (axis, center) = (others[k], round.center[k]);
            // Free room to the ends of the part and halfway to other cylinders of the same direction
            let ends = [planes[axis][0], planes[axis][planes[axis].len() - 1]];
            let to_ends = ends
                .into_iter()
                .map(|x| sign * (x - center) - radius)
                .filter(|r| *r >= -SAME);
            let beside = rounds.iter().enumerate().filter(|(j, other)| {
                *j != i
                    && other.along == round.along
                    && sign * (other.center[k] - center) > 0.0
                    && (other.center[1 - k] - round.center[1 - k]).abs() < other.outer() + radius
            });
            let to_others = beside.map(|(_, o)| (sign * (o.center[k] - center) - o.outer() - radius) / 2.0);
            let room = to_ends.chain(to_others).fold(f64::INFINITY, f64::min);
            // Without room the cylinder ends the part, and what lies beyond is left out: as little as possible, for it
            // counts for the cells around.
            let wide = if in_cells(room, size) > 0.3 {
                block_width(room, size)
            } else {
                let end = center + sign * radius;
                lines[axis].retain(|x| (x - end).abs() > SAME || flat[axis].iter().any(|f| (x - f).abs() <= SAME));
                0.3 * size
            };
            let wanted = center + sign * (radius + wide);
            let near = lines[axis]
                .iter()
                .copied()
                .filter(|x| {
                    in_cells((x - wanted).abs(), size) < 0.6 && in_cells((x - center).abs() - radius, size) > 0.25
                })
                .min_by(|a, b| (a - wanted).abs().total_cmp(&(b - wanted).abs()));
            near.unwrap_or_else(|| {
                lines[axis].push(wanted);
                wanted
            })
        });
        lines.iter_mut().for_each(|l| l.sort_by(f64::total_cmp));
        rounds[i].sides = sides;
    }
    lines
}

/// The lines divided into cells, with as many along both sides of every block.
fn divide(lines: &Lines, rounds: &[Round], size: f64) -> Result<Lines, String> {
    let firsts = [0, lines[0].len() - 1, lines[0].len() + lines[1].len() - 2];
    let stretches: Vec<(usize, [f64; 2])> = (0..3)
        .flat_map(|axis| lines[axis].windows(2).map(move |l| (axis, [l[0], l[1]])))
        .collect();
    let lengths: Vec<f64> = stretches.iter().map(|(_, [a, b])| in_cells(b - a, size)).collect();
    let sums: Vec<_> = rounds
        .iter()
        .map(|round| {
            let [u, v] = round.others();
            let [a, b, c, d] = round.sides;
            [(u, a, b), (v, c, d)].map(|(axis, from, to)| {
                let within = |(own, [a, b]): &(usize, [f64; 2])| *own == axis && a + b > 2.0 * from && a + b < 2.0 * to;
                (0..stretches.len())
                    .filter(|i| within(&stretches[*i]))
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    // What is mirrored stays mirrored.
    let mut equal = vec![];
    for (first, lines) in firsts.into_iter().zip(lines) {
        let count = lines.len() - 1;
        let pairs = (0..count / 2).map(|i| [first + i, first + count - 1 - i]);
        if pairs
            .clone()
            .all(|[a, b]| (lengths[a] - lengths[b]).abs() * size < SAME)
        {
            equal.extend(pairs);
        }
    }
    let counts = rows::divide(&lengths, &equal, &sums).ok_or("the rows cannot be divided so that they match")?;
    let cells: f64 = (0..3)
        .map(|a| counts[firsts[a]..][..lines[a].len() - 1].iter().sum::<usize>() as f64)
        .product();
    if cells > 4.0 * super::MOST_CELLS {
        return Err("the cells are too small for this part".into());
    }
    Ok(std::array::from_fn(|a| {
        divided(&lines[a], &counts[firsts[a]..][..lines[a].len() - 1])
    }))
}

/// Seen along the axis: a square in the middle, rings to each radius, and rings that turn into the sides of the block.
/// `u` and `v` are the lines through the block.
fn section(round: &Round, u: &[f64], v: &[f64], size: f64) -> Vec<[[f64; 2]; 4]> {
    let center = round.center;
    let side = u.len() - 1;
    let ring = |radius: f64| -> Vec<[f64; 2]> {
        let at = |i| around(i, side);
        (0..4 * side)
            .map(|i| [center[0] + radius * cos(at(i)), center[1] + radius * sin(at(i))])
            .collect()
    };
    let blend = |rings: &mut Vec<Vec<[f64; 2]>>, to: Vec<[f64; 2]>, count: usize| {
        let from = rings[rings.len() - 1].clone();
        rings.extend((1..=count).map(|k| {
            let share = k as f64 / count as f64;
            from.iter()
                .zip(&to)
                .map(|(a, b)| between(*a, *b, share))
                .collect::<Vec<_>>()
        }));
    };
    let least = round.radii[0];
    let [x, y] = center.map(|c| super::spaced(c - 0.5 * least, c + 0.5 * least, side).collect::<Vec<_>>());
    let mut quads = vec![];
    for i in 0..side {
        for j in 0..side {
            quads.push([[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]].map(|[i, j]| [x[i], y[j]]));
        }
    }
    let mut rings = vec![border(&x, &y)];
    blend(&mut rings, ring(least), count(0.45 * least, size));
    for pair in round.radii.windows(2) {
        blend(&mut rings, ring(pair[1]), count(pair[1] - pair[0], size));
    }
    let edge = border(u, v);
    let last = &rings[rings.len() - 1];
    let gap = last.iter().zip(&edge).map(|(a, b)| far(*a, *b)).sum::<f64>() / edge.len() as f64;
    blend(&mut rings, edge, count(gap, size));
    quads.extend(ringed(&rings));
    quads
}

/// With `mirrored` lines follow the mirror planes of the part.
pub fn mesh(surface: &Surface, shapes: &Shapes, mirrored: bool, size: f64, cx: &Context<'_>) -> Result<Cells, String> {
    let axes = frame(shapes)?;
    let (mut planes, flat, mut rounds) = features(surface, shapes, axes)?;
    let mirrors = if mirrored {
        mirror::planes(surface, axes, cx).map_err(|e| e.to_string())?
    } else {
        [None; 3]
    };
    for (planes, mirror) in planes.iter_mut().zip(mirrors) {
        if let Some(at) = mirror
            .map(|m| m.at)
            .filter(|at| planes.iter().all(|x| (x - at).abs() > SAME))
        {
            planes.push(at);
            planes.sort_by(f64::total_cmp);
        }
    }
    let lines = lay_out(&planes, &flat, &mut rounds, size);
    let grid = divide(&lines, &rounds, size)?;

    let turned: Vec<Vec3> = surface.points.iter().map(|p| axes.map(|a| dot(*p, a))).collect();
    let corners = |t: u32| surface.triangles[t as usize].map(|p| turned[p as usize]);
    let tree = Tree::new(surface.triangles.len(), &corners, cx).map_err(|e| e.to_string())?;
    // Counts the triangles on a line that is parallel to nothing in the part.
    let inside = |p: Vec3| {
        let crossed = Cell::new(false);
        let to = add(p, [7.3, 11.9, 400.0]);
        tree.along(p, to, MARGIN, &|t| {
            crossed.set(crossed.get() ^ crosses(p, to, corners(t)));
            false
        });
        crossed.get()
    };

    let [nx, ny, nz] = [0, 1, 2].map(|d| grid[d].len() - 1);
    let spots = |k: usize| (0..ny).flat_map(move |j| (0..nx).map(move |i| [i, j, k]));
    let corner = |[i, j, k]: [usize; 3], d: [usize; 3]| [grid[0][i + d[0]], grid[1][j + d[1]], grid[2][k + d[2]]];
    let middle = |spot| scale(add(corner(spot, [0; 3]), corner(spot, [1; 3])), 0.5);
    let held = |spot| rounds.iter().filter(|r| r.holds(middle(spot))).count();
    // Before the part is filled, which takes long with fine cells.
    if (0..nz)
        .flat_map(spots)
        .any(|spot| held(spot) > 1 && inside(middle(spot)))
    {
        return Err("cylinders cross or are too close to each other".into());
    }

    let mut numbers = Numbers::default();
    let mut cells: Vec<[u32; 8]> = vec![];
    let mut add_cell = |corners: [Vec3; 8]| {
        let middle = scale(corners.into_iter().fold([0.0; 3], add), 1.0 / 8.0);
        if inside(middle) {
            cells.push(corners.map(|p| numbers.of(p)));
        }
    };
    for k in 0..nz {
        cx.check_cancelled().map_err(|e| e.to_string())?;
        for spot in spots(k).filter(|spot| held(*spot) == 0) {
            add_cell(std::array::from_fn(|c| {
                let [a, b] = [[0, 0], [1, 0], [1, 1], [0, 1]][c % 4];
                corner(spot, [a, b, c / 4])
            }));
        }
    }
    for round in &rounds {
        cx.check_cancelled().map_err(|e| e.to_string())?;
        let [u, v] = round.others();
        let [a, b, c, d] = round.sides;
        let within = |axis: usize, from: f64, to: f64| -> Vec<f64> {
            let near = Numbers::NEAR;
            grid[axis]
                .iter()
                .copied()
                .filter(|x| *x > from - near && *x < to + near)
                .collect()
        };
        for quad in section(round, &within(u, a, b), &within(v, c, d), size) {
            for ends in grid[round.along].windows(2) {
                add_cell(std::array::from_fn(|c| {
                    let mut p = [0.0; 3];
                    (p[u], p[v], p[round.along]) = (quad[c % 4][0], quad[c % 4][1], ends[c / 4]);
                    p
                }));
            }
        }
    }
    let mut points = numbers.points;
    if cells.is_empty() {
        return Err("no cell of this size lies in it".into());
    }

    // A point keeps the coordinate of a flat face it lies on, and its place on a round one.
    let held: Vec<[bool; 3]> = points
        .iter()
        .map(|p| {
            let mut held = std::array::from_fn(|d| planes[d].iter().any(|x| (x - p[d]).abs() < Numbers::NEAR));
            for round in &rounds {
                let [u, v] = round.others();
                let off = far([p[u], p[v]], round.center);
                if off > round.radii[0] - Numbers::NEAR && off < round.outer() + Numbers::NEAR {
                    (held[u], held[v]) = (true, true);
                }
            }
            held
        })
        .collect();
    let edges = unique_edges(cells.iter().flat_map(|c| {
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        EDGES.map(|e| e.map(|i| c[i]))
    }));
    let worst = |points: &[Vec3]| cells.iter().map(|c| quality(points, c)).fold(1.0, f64::min);
    let mut even = points.clone();
    even_out(
        &mut even,
        &edges,
        40,
        |from, to| sub(to, from),
        |i, by| std::array::from_fn(|d| if held[i][d] { 0.0 } else { by[d] }),
    );
    if worst(&even) >= worst(&points) {
        points = even;
    }
    let back = |p: &Vec3| add(add(scale(axes[0], p[0]), scale(axes[1], p[1])), scale(axes[2], p[2]));
    Ok(Cells {
        points: points.iter().map(back).collect(),
        cells,
    })
}

/// Whether the line from `a` to `b` passes the triangle.
fn crosses(a: Vec3, b: Vec3, [p, q, r]: [Vec3; 3]) -> bool {
    let way = sub(b, a);
    let (e, f) = (sub(q, p), sub(r, p));
    let n = cross(way, f);
    let determinant = dot(e, n);
    if determinant.abs() <= 1e-14 * length(way) {
        return false;
    }
    let from = sub(a, p);
    let u = dot(from, n) / determinant;
    let m = cross(from, e);
    let v = dot(way, m) / determinant;
    let t = dot(f, m) / determinant;
    u >= 0.0 && v >= 0.0 && u + v < 1.0 && t > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_rows_get_equal_numbers() {
        // 2, 1 and 3 cells would match the 6 on the other side best.
        let lines = [vec![0.0, 2.5, 3.5, 6.0], vec![0.0, 6.0], vec![0.0, 1.0]];
        let round = Round {
            along: 2,
            center: [3.0; 2],
            radii: vec![1.0],
            sides: [0.0, 6.0, 0.0, 6.0],
        };
        let [x, y, _] = divide(&lines, &[round], 1.0).unwrap();
        assert_eq!(x.len(), y.len());
        for (a, b) in x.iter().zip(x.iter().rev()) {
            assert!((a + b - 6.0).abs() < 1e-12, "{x:?}");
        }
    }
}
