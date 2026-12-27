//! The cubes inside a part, chosen so that a layer of cells fits around them.

use super::ledges::Ledge;
use super::shapes::{Cylinder, Shapes};
use super::{corners, count, in_cells, spaced};
use crate::vector::{Vec3, bounds, cross, dot, length, scale, sub};
use crate::{Faces, Surface};
use topo_core::job::Context;

/// Cells of the grid around the part, empty ones too
const MOST_CELLS: f64 = 2e7;
/// Samples along each edge of a cell
const FINE: usize = 4;
/// Around the grid lies an empty layer.
const RIM: usize = 1;

pub struct Voxels {
    pub lines: [Vec<f64>; 3],
    /// With the empty layer around
    size: [usize; 3],
    full: Vec<bool>,
}

/// Grid lines through the places in `mirrors` and the large flat faces that lie across an axis, evenly in between.
fn lines(points: &[Vec3], shapes: &Shapes, mirrors: [Option<f64>; 3], size: f64) -> [Vec<f64>; 3] {
    let (min, max) = bounds(points);
    std::array::from_fn(|d| {
        let across: f64 = (0..3).filter(|i| *i != d).map(|i| max[i] - min[i]).product();
        let mut planes: Vec<(f64, f64)> = shapes
            .planes
            .iter()
            .filter(|p| p.normal[d].abs() > 1.0 - 1e-6 && p.area > 0.005 * across)
            .map(|p| (p.area, p.at * p.normal[d].signum()))
            .collect();
        planes.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)));
        let mut through = vec![min[d], max[d]];
        through.extend(mirrors[d]);
        for (_, at) in planes {
            if through.iter().all(|x| in_cells((x - at).abs(), size) > 0.6) {
                through.push(at);
            }
        }
        through.sort_by(f64::total_cmp);
        let mut lines = vec![through[0]];
        for ends in through.windows(2) {
            lines.extend(spaced(ends[0], ends[1], count(ends[1] - ends[0], size)).skip(1));
        }
        if let Some(at) = mirrors[d] {
            lines.retain(|x| *x <= at);
            let beyond: Vec<f64> = lines.iter().rev().skip(1).map(|x| 2.0 * at - x).collect();
            lines.extend(beyond);
        }
        lines
    })
}

/// What the lines along z meet at a triangle
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Plain,
    /// Neither flat across the lines nor a wall
    Slope,
    /// What a line goes through from or to it does not count.
    Ledge,
}

struct Shares {
    /// Of each cell, how much is inside the closed surface
    inside: Vec<f32>,
    /// Whether a slope is in the cell
    slopes: Vec<bool>,
    /// For each column of cells the heights of the ledges in it
    ledges: Vec<Vec<f64>>,
}

/// By lines along z
fn shares(surface: &Surface, lines: &[Vec<f64>; 3], kinds: &[Kind]) -> Shares {
    let [xs, ys, zs] = [0, 1, 2].map(|d| {
        let between = |ends: &[f64]| {
            let (a, b) = (ends[0], ends[1]);
            (0..FINE).map(move |i| a + (b - a) * (i as f64 + 0.5) / FINE as f64)
        };
        lines[d].windows(2).flat_map(between).collect::<Vec<f64>>()
    });
    let mut heights = vec![];
    for t in 0..surface.triangles.len() as u32 {
        let at = corners(surface, t);
        let range = |line: &[f64], d: usize| {
            let (low, high) = at.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| {
                (l.min(p[d]), h.max(p[d]))
            });
            line.partition_point(|x| *x < low)..line.partition_point(|x| *x <= high)
        };
        for i in range(&xs, 0) {
            for j in range(&ys, 1) {
                // Twice the areas beside the sides. A side gives both of its triangles the same number, up to the sign,
                // so that no line slips through between them.
                let beside = [0, 1, 2].map(|k| {
                    let (mut a, mut b) = (at[(k + 1) % 3], at[(k + 2) % 3]);
                    let turn = (a[0], a[1]) > (b[0], b[1]);
                    if turn {
                        (a, b) = (b, a);
                    }
                    let area = (b[0] - a[0]) * (ys[j] - a[1]) - (b[1] - a[1]) * (xs[i] - a[0]);
                    (area, (area >= 0.0) != turn)
                });
                if beside.iter().all(|b| b.1) || beside.iter().all(|b| !b.1) {
                    let whole: f64 = beside.iter().map(|b| b.0.abs()).sum();
                    if whole > 0.0 {
                        let z: f64 = (0..3).map(|k| at[k][2] * beside[k].0.abs() / whole).sum();
                        heights.push(((i * ys.len() + j) as u32, z, kinds[t as usize]));
                    }
                }
            }
        }
    }
    heights.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let [_, ny, nz] = [0, 1, 2].map(|d| lines[d].len() - 1);
    let mut shares = vec![0.0; (lines[0].len() - 1) * ny * nz];
    let mut slopes = vec![false; shares.len()];
    let mut ledges = vec![vec![]; (lines[0].len() - 1) * ny];
    for column in heights.chunk_by(|a, b| a.0 == b.0) {
        let (i, j) = (column[0].0 as usize / ys.len(), column[0].0 as usize % ys.len());
        let start = (i / FINE * ny + j / FINE) * nz;
        for (_, z, _) in column.iter().filter(|c| c.2 == Kind::Slope) {
            let k = zs.partition_point(|x| x < z) / FINE;
            slopes[start + k.min(nz - 1)] = true;
        }
        let here = column.iter().filter(|c| c.2 == Kind::Ledge).map(|c| c.1);
        ledges[i / FINE * ny + j / FINE].extend(here);
        let ledge = |ends: &&[(u32, f64, Kind); 2]| ends.iter().any(|e| e.2 == Kind::Ledge);
        for inside in column.as_chunks::<2>().0.iter().filter(|ends| !ledge(ends)) {
            let from = zs.partition_point(|z| *z < inside[0].1);
            let to = zs.partition_point(|z| *z < inside[1].1);
            for k in from..to {
                shares[start + k / FINE] += 1.0 / (FINE * FINE * FINE) as f32;
            }
        }
    }
    Shares {
        inside: shares,
        slopes,
        ledges,
    }
}

/// Evens out the shares of cells above each other between two flat faces, at the heights `flat`, unless that moves the
/// surface by a cell or there are slopes: a wall with a slight draft gets straight columns instead of a step here and
/// there.
fn upright(shares: Shares, lines: &[Vec<f64>; 3], flat: &[f64]) -> Vec<f32> {
    let Shares {
        inside: shares,
        slopes,
        ledges,
    } = shares;
    let [nx, ny, nz] = [0, 1, 2].map(|d| lines[d].len() - 1);
    let mut even = shares.clone();
    for i in 0..nx {
        for j in 0..ny {
            // A wall goes on straight past the ledge on it.
            let on_wall = |at: f64| ledges[i * ny + j].iter().any(|l| (l - at).abs() < 1e-3);
            let is_flat = |k: usize| flat.iter().any(|at| (at - lines[2][k]).abs() < 1e-3 && !on_wall(*at));
            let levels: Vec<usize> = (0..=nz).filter(|k| *k == 0 || *k == nz || is_flat(*k)).collect();
            for ends in levels.windows(2) {
                let own = &shares[(i * ny + j) * nz..][ends[0]..ends[1]];
                let mean = own.iter().sum::<f32>() / own.len() as f32;
                let full = mean > 0.5;
                // A cell that changes has the surface in it or in a cell beside it.
                let close = |k: usize| {
                    let gone = if full { 0.0 } else { 1.0 };
                    let mut around = (i.max(1) - 1..=(i + 1).min(nx - 1))
                        .flat_map(|i| (j.max(1) - 1..=(j + 1).min(ny - 1)).map(move |j| (i * ny + j) * nz + k));
                    around.any(|n| shares[n] != gone)
                };
                let steep = !slopes[(i * ny + j) * nz..][ends[0]..ends[1]].contains(&true);
                if steep && (ends[0]..ends[1]).all(|k| (own[k - ends[0]] > 0.5) == full || close(k)) {
                    even[(i * ny + j) * nz..][ends[0]..ends[1]].fill(mean);
                }
            }
        }
    }
    // Beside a ledge the wall is full up to the ledge, also where its draft leaves less than half of the cells.
    const SOME: f32 = 0.2;
    for i in 0..nx {
        for j in 0..ny {
            let column = i * ny + j;
            let around = (i.max(1) - 1..=(i + 1).min(nx - 1))
                .flat_map(|i| (j.max(1) - 1..=(j + 1).min(ny - 1)).map(move |j| i * ny + j));
            for at in around.filter(|_| ledges[column].is_empty()).flat_map(|c| &ledges[c]) {
                let Some(k) = (1..nz).find(|k| (at - lines[2][*k]).abs() < 1e-3) else {
                    continue;
                };
                let own = &mut even[column * nz..][..nz];
                let share = own[k - 1].min(own[k]);
                if share > SOME && share <= 0.5 && own[k - 1].max(own[k]) > 0.5 {
                    let (below, above) = own.split_at_mut(k);
                    let same = |x: &&mut f32| **x == share;
                    if below[k - 1] == share {
                        below.iter_mut().rev().take_while(same).for_each(|x| *x = 1.0);
                    } else {
                        above.iter_mut().take_while(same).for_each(|x| *x = 1.0);
                    }
                }
            }
        }
    }
    even
}

/// The eight cells around a corner, as bits: whether the full or the empty ones among them touch only in an edge or a
/// corner. The layer around such cells would touch itself.
fn torn(cells: u8) -> bool {
    [cells, !cells].iter().any(|set| {
        let mut seen = *set & set.wrapping_neg();
        loop {
            let grown = (0..8).filter(|i| seen >> i & 1 == 1).fold(seen, |grown, i| {
                grown | (set & (1 << (i ^ 1) | 1 << (i ^ 2) | 1 << (i ^ 4)))
            });
            if grown == seen {
                return seen != *set;
            }
            seen = grown;
        }
    })
}

/// Whether the cell in the middle of 3 x 3 x 3 can become empty without tearing or joining anything.
fn removable(around: &[bool; 27]) -> bool {
    const MIDDLE: usize = 13;
    let full = |i: usize| i != MIDDLE && around[i];
    for corner in 0..8 {
        let first = (corner >> 2 & 1) * 9 + (corner >> 1 & 1) * 3 + (corner & 1);
        let cells = (0..8).filter(|i| full(first + (i >> 2 & 1) * 9 + (i >> 1 & 1) * 3 + (i & 1)));
        if torn(cells.fold(0, |bits, i| bits | 1 << i)) {
            return false;
        }
    }
    let place = |i: usize| [i / 9, i / 3 % 3, i % 3];
    let away = |i: usize| place(i).iter().filter(|x| **x != 1).count();
    [true, false].iter().all(|kind| {
        let of_kind = |i: usize| i != MIDDLE && away(i) < 3 && full(i) == *kind;
        let sides = (0..27).filter(|i| away(*i) == 1 && of_kind(*i));
        let Some(start) = sides.clone().next() else {
            return false;
        };
        let (mut seen, mut to_do) = ([false; 27], vec![start]);
        seen[start] = true;
        while let Some(i) = to_do.pop() {
            for (j, seen) in seen.iter_mut().enumerate() {
                let (a, b) = (place(i), place(j));
                let steps: usize = (0..3).map(|d| a[d].abs_diff(b[d])).sum();
                if steps == 1 && !*seen && of_kind(j) {
                    *seen = true;
                    to_do.push(j);
                }
            }
        }
        sides.clone().all(|i| seen[i])
    })
}

impl Voxels {
    /// For `rows` along walls: straight columns, without the cells over or under the ledges.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        surface: &Surface,
        faces: &Faces,
        narrow: &[bool],
        shapes: &Shapes,
        rows: Option<&Vec<Ledge>>,
        mirrors: [Option<f64>; 3],
        size: f64,
        cx: &Context<'_>,
    ) -> Result<Self, String> {
        let lines = lines(&surface.points, shapes, mirrors, size);
        let inner = [0, 1, 2].map(|d| lines[d].len() - 1);
        if inner.iter().map(|n| *n as f64).product::<f64>() > MOST_CELLS {
            return Err("the cells are too small for this part".into());
        }
        let kinds = (0..).zip(&faces.of_triangle).map(|(t, face)| {
            let [a, b, c] = corners(surface, t);
            let normal = cross(sub(b, a), sub(c, a));
            let up = normal[2].abs() / length(normal).max(1e-300);
            if rows.is_some_and(|ledges| ledges.iter().any(|l| l.face == *face)) {
                Kind::Ledge
            } else if up > 0.2 && up < 0.98 && !narrow[*face as usize] {
                Kind::Slope
            } else {
                Kind::Plain
            }
        });
        let shares = shares(surface, &lines, &kinds.collect::<Vec<_>>());
        let flat = shapes.planes.iter().filter(|p| p.normal[2].abs() > 1.0 - 1e-6);
        let flat: Vec<f64> = flat.map(|p| p.at * p.normal[2].signum()).collect();
        let shares = if rows.is_some() {
            upright(shares, &lines, &flat)
        } else {
            shares.inside
        };
        let size = inner.map(|n| n + 2 * RIM);
        let mut voxels = Self {
            lines,
            size,
            full: vec![false; size.iter().product()],
        };
        let mut share = vec![0.0; voxels.full.len()];
        for n in 0..shares.len() {
            let at = [n / (inner[1] * inner[2]), n / inner[2] % inner[1], n % inner[2]];
            let i = voxels.number(at.map(|x| x + RIM));
            // Beyond a mirror plane a cell gets what its image has.
            let [x, y, z] = std::array::from_fn(|d| match mirrors[d] {
                Some(_) => at[d].min(inner[d] - 1 - at[d]),
                None => at[d],
            });
            let s = shares[(x * inner[1] + y) * inner[2] + z];
            share[i] = s;
            voxels.full[i] = s > 0.5;
        }
        voxels.mend(&share, cx)?;
        voxels.keep_largest()?;
        Ok(voxels)
    }

    fn number(&self, [i, j, k]: [usize; 3]) -> usize {
        (i * self.size[1] + j) * self.size[2] + k
    }

    fn place(&self, n: usize) -> [usize; 3] {
        let [_, ny, nz] = self.size;
        [n / (ny * nz), n / nz % ny, n % nz]
    }

    /// The eight cells around the last corner of cell `n`, as in [`torn`].
    fn around_corner(&self, n: usize) -> [usize; 8] {
        let [_, ny, nz] = self.size;
        std::array::from_fn(|i| n + (i >> 2 & 1) * ny * nz + (i >> 1 & 1) * nz + (i & 1))
    }

    /// Fills or empties cells until none touch only in an edge or a corner. All places of a turn at once: what is
    /// symmetric stays so.
    fn mend(&mut self, share: &[f32], cx: &Context<'_>) -> Result<(), String> {
        /// After these turns cells are only filled, which comes to an end.
        const BOTH_WAYS: usize = 12;
        let inside = |voxels: &Self, n: usize| {
            let at = voxels.place(n);
            (0..3).all(|d| at[d] >= RIM && at[d] < voxels.size[d] - RIM)
        };
        let corners: Vec<usize> = (0..self.full.len())
            .filter(|n| {
                let at = self.place(*n);
                (0..3).all(|d| at[d] + 1 < self.size[d])
            })
            .collect();
        for turn in 0.. {
            if cx.check_cancelled().is_err() {
                return Err("canceled".into());
            }
            let mut change = vec![];
            for n in &corners {
                let cells = self.around_corner(*n);
                let bits = (0..8).fold(0, |bits, i| bits | u8::from(self.full[cells[i]]) << i);
                if !torn(bits) {
                    continue;
                }
                let far = |c: usize| {
                    if turn < BOTH_WAYS {
                        (share[c] - 0.5).abs()
                    } else {
                        1.0 - share[c]
                    }
                };
                let can: Vec<usize> = cells
                    .into_iter()
                    .filter(|c| inside(self, *c) && (turn < BOTH_WAYS || !self.full[*c]))
                    .collect();
                let least = can.iter().map(|c| far(*c)).fold(f32::INFINITY, f32::min);
                change.extend(can.into_iter().filter(|c| far(*c) == least));
            }
            if change.is_empty() {
                break;
            }
            change.sort_unstable();
            change.dedup();
            for c in change {
                self.full[c] = !self.full[c];
            }
        }
        Ok(())
    }

    fn keep_largest(&mut self) -> Result<(), String> {
        /// Share of the cells that may lie apart from the others.
        const LOST: f64 = 0.01;
        let all = self.full.iter().filter(|f| **f).count();
        let mut piece = vec![0u32; self.full.len()];
        let mut largest = (0, 0);
        let mut number = 0;
        for start in 0..self.full.len() {
            if !self.full[start] || piece[start] > 0 {
                continue;
            }
            number += 1;
            let (mut cells, mut to_do) = (0, vec![start]);
            piece[start] = number;
            while let Some(n) = to_do.pop() {
                cells += 1;
                let [_, ny, nz] = self.size;
                for m in [n - ny * nz, n - nz, n - 1, n + 1, n + nz, n + ny * nz] {
                    if self.full[m] && piece[m] == 0 {
                        piece[m] = number;
                        to_do.push(m);
                    }
                }
            }
            if cells > largest.0 {
                largest = (cells, number);
            }
        }
        if (all - largest.0) as f64 > LOST * all as f64 || all == 0 {
            return Err("its thin walls need smaller cells".into());
        }
        for (full, piece) in self.full.iter_mut().zip(&piece) {
            *full = *full && *piece == largest.1;
        }
        Ok(())
    }

    /// Takes out the cells within `deep` of a hole, as far as nothing breaks: there is room for even rows then.
    pub fn widen(&mut self, holes: &[(&Cylinder, [f64; 2])], deep: f64, size: f64) {
        let mut near = vec![];
        for n in (0..self.full.len()).filter(|n| self.full[*n]) {
            let at = self.place(n);
            let middle = [0, 1, 2].map(|d| (self.lines[d][at[d] - RIM] + self.lines[d][at[d] - RIM + 1]) / 2.0);
            let off = |(c, ends): &(&Cylinder, [f64; 2])| {
                let along = dot(middle, c.axis);
                let from = sub(middle, c.center);
                let off = length(sub(from, scale(c.axis, dot(from, c.axis)))) - c.radius;
                (along > ends[0] && along < ends[1] && off > -size && off < deep).then_some(off)
            };
            if let Some(off) = holes.iter().filter_map(off).min_by(f64::total_cmp) {
                near.push((in_cells(off, size), n));
            }
        }
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        loop {
            let before = near.len();
            near.retain(|(_, n)| {
                let [i, j, k] = self.place(*n);
                let around =
                    std::array::from_fn(|m| self.full[self.number([i + m / 9 - 1, j + m / 3 % 3 - 1, k + m % 3 - 1])]);
                let out = removable(&around);
                if out {
                    self.full[*n] = false;
                }
                !out
            });
            if near.len() == before {
                break;
            }
        }
    }

    /// Points and corners, the first four of a cell around one side and the others opposite.
    pub fn cells(&self) -> super::Cells {
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ];
        let mut number = vec![u32::MAX; self.full.len()];
        let mut made = super::Cells::default();
        for n in (0..self.full.len()).filter(|n| self.full[*n]) {
            let at = self.place(n).map(|x| x - RIM);
            made.cells.push(CORNERS.map(|c| {
                let p = [0, 1, 2].map(|d| at[d] + c[d]);
                let known = &mut number[self.number(p)];
                if *known == u32::MAX {
                    *known = made.points.len() as u32;
                    made.points.push([0, 1, 2].map(|d| self.lines[d][p[d]]));
                }
                *known
            }));
        }
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::Pool;

    #[test]
    fn cells_that_touch_in_an_edge_are_torn() {
        assert!(!torn(0) && !torn(255) && !torn(0b1) && !torn(0b11) && !torn(0b1111));
        assert!(torn(0b1001) && torn(0b1000_0001) && torn(!0b1001));
    }

    #[test]
    fn cells_that_touch_in_an_edge_are_joined_the_same_way_on_both_sides() {
        let lines = [0, 1, 2].map(|_| vec![0.0, 1.0, 2.0]);
        let mut voxels = Voxels {
            lines,
            size: [4; 3],
            full: vec![false; 64],
        };
        let mut share = vec![0.0; 64];
        for (at, s) in [([1, 1, 1], 1.0), ([2, 2, 1], 1.0), ([1, 2, 1], 0.4), ([2, 1, 1], 0.4)] {
            let n = voxels.number(at);
            share[n] = s;
            voxels.full[n] = s > 0.5;
        }
        let (pool, cancel) = (Pool::new(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        voxels.mend(&share, &cx).unwrap();
        let full: Vec<_> = (0..64).filter(|n| voxels.full[*n]).map(|n| voxels.place(n)).collect();
        assert_eq!(full, [[1, 1, 1], [1, 2, 1], [2, 1, 1], [2, 2, 1]]);
    }

    #[test]
    fn a_cell_comes_out_only_if_nothing_breaks() {
        let around = |full: &dyn Fn([usize; 3]) -> bool| std::array::from_fn(|i| full([i / 9, i / 3 % 3, i % 3]));
        assert!(removable(&around(&|[_, _, k]| k < 2)), "from the top of a block");
        assert!(!removable(&around(&|_| true)), "a hollow");
        assert!(!removable(&around(&|[i, j, _]| i == 1 && j == 1)), "a bar in two");
        assert!(!removable(&around(&|[i, _, _]| i == 1)), "a hole through a wall");
    }
}
