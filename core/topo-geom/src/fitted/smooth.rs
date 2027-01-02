//! Moves the points of a mesh so that its sides lie on the faces of the part and its cells are close to cubes.
//!
//! The measure of a cell's corner is the one of Garanzha and Kaporin, regularized so that cells turned inside out are
//! turned back (Garanzha, Kaporin, Kudryavtseva, Protais, Ray, Sokolov: Foldover-free maps in 50 lines of code, 2021).

use super::skin::{Question, Skin};
use super::{CLOSE, Cells, EDGES, Few, OFF, Sides, WORST, is_close, normalized, upright_quality};
use crate::Surface;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use std::simd::num::SimdFloat;
use std::simd::{StdFloat, f64x8, simd_swizzle};
use topo_core::job::{Context, JobError};
use topo_core::pool::{Parts, Pool};
use topo_core::vector::{change, dot as dot_of};

/// Turns in which the sides are drawn to their faces more and more.
const TURNS: usize = 10;
/// Turns more in which bad cells may leave their faces a little.
const EXTRA: usize = 6;
const STEPS: usize = 30;
/// Below it a corner counts as bad: 1 is a right angle, 0 is flat.
const BAD: f64 = 0.2;
const GOOD_ENOUGH: f64 = 0.12;
/// First turn in which the sides are held so strongly that the mesh can be the final one.
const FIRM: usize = 6;
/// Turn in which a mesh that has to be close to the part is given up if it is not: later ones rarely get there.
const LAST_CHANCE: usize = 8;
/// Cells between a point that has to move and those that stay where they are. With 3 to 12 the meshes are as good.
const DEPTH: usize = 6;
/// How much the volume of a cell counts against its shape.
const VOLUME: f64 = 0.03;
/// Cells to one part of the work; the sums of the parts are added in order.
const CHUNK: usize = 256;

/// A point is drawn to a plane.
struct Pull {
    point: u32,
    normal: Vec3,
    at: f64,
    weight: f64,
}

struct Energy<'a> {
    cells: &'a [[u32; 8]],
    /// For each point the corners of cells that lie there, as eight times the cell and the corner
    uses: Vec<u32>,
    first_use: Vec<u32>,
    pulls: Vec<Pull>,
    /// Points on mirror planes and at the rim of what moves, with the direction in which they stay where they are
    held: Vec<(u32, usize)>,
    epsilon: f64,
}

/// A vector at each corner of a cell
type Wide = [f64x8; 3];

fn wide_dot(a: Wide, b: Wide) -> f64x8 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn wide_cross(a: Wide, b: Wide) -> Wide {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn all_dot(pool: &Pool, a: &[Vec3], b: &[Vec3]) -> f64 {
    dot_of(pool, a.as_flattened(), b.as_flattened())
}

/// `to` = `a` + `by` `b`
fn sum_of(pool: &Pool, to: &mut [Vec3], a: &[Vec3], b: &[Vec3], by: f64) {
    let (a, b) = (a.as_flattened(), b.as_flattened());
    change(pool, [to.as_flattened_mut()], |piece, [to]| {
        let from = a[piece.clone()].iter().zip(&b[piece]);
        to.iter_mut().zip(from).for_each(|(to, (a, b))| *to = a + by * b);
    });
}

impl Energy<'_> {
    /// Also writes the gradient; `forces` is room for it at every corner of the cells.
    fn at(&self, points: &[Vec3], gradient: &mut [Vec3], forces: &mut [[Vec3; 8]], cx: &Context<'_>) -> f64 {
        let chunks = self.cells.len().div_ceil(CHUNK);
        let mut sums = vec![0.0; chunks];
        {
            let (sums, forces) = (Parts::new(&mut sums), Parts::new(forces));
            cx.pool.run(chunks, 1, &|n| {
                let first = n * CHUNK;
                let cells = &self.cells[first..self.cells.len().min(first + CHUNK)];
                // SAFETY: every item has its own cells and its own sum.
                let (sum, forces) = unsafe { (&mut sums.part(n, 1)[0], forces.part(first, cells.len())) };
                for (cell, force) in cells.iter().zip(forces) {
                    *sum += self.cell(cell.map(|p| points[p as usize]), force);
                }
            });
        }
        let parts = Parts::new(gradient);
        cx.pool.run(points.len(), 4 * CHUNK, &|p| {
            let uses = &self.uses[self.first_use[p] as usize..self.first_use[p + 1] as usize];
            let force = |u: &u32| forces[*u as usize / 8][*u as usize % 8];
            // SAFETY: every item has its own point.
            unsafe { parts.part(p, 1)[0] = uses.iter().fold([0.0; 3], |sum, u| add(sum, force(u))) };
        });
        let mut energy = sums.iter().sum::<f64>();
        for pull in &self.pulls {
            let p = pull.point as usize;
            let off = dot(points[p], pull.normal) - pull.at;
            energy += pull.weight * off * off;
            gradient[p] = add(gradient[p], scale(pull.normal, 2.0 * pull.weight * off));
        }
        self.held.iter().for_each(|(p, d)| gradient[*p as usize][*d] = 0.0);
        energy
    }

    /// All corners of a cell at once.
    #[inline(always)]
    fn cell(&self, at: [Vec3; 8], force: &mut [Vec3; 8]) -> f64 {
        let at: Wide = std::array::from_fn(|d| f64x8::from_array(at.map(|p| p[d])));
        // The other end of each of the edges in `EDGES`. Going there twice ends at the start for the last, and going the way
        // of the first is the way back for the second.
        let next = |x: f64x8| simd_swizzle!(x, [1, 2, 3, 0, 7, 4, 5, 6]);
        let previous = |x: f64x8| simd_swizzle!(x, [3, 0, 1, 2, 5, 6, 7, 4]);
        let across = |x: f64x8| simd_swizzle!(x, [4, 5, 6, 7, 0, 1, 2, 3]);
        let a = at.map(|x| next(x) - x);
        let b = at.map(|x| previous(x) - x);
        let c = at.map(|x| across(x) - x);
        let normals = [wide_cross(b, c), wide_cross(c, a), wide_cross(a, b)];
        let [half, one, three] = [0.5, 1.0, 3.0].map(f64x8::splat);
        let weight = f64x8::splat(VOLUME);
        let volume = wide_dot(a, normals[0]);
        let root = (f64x8::splat(self.epsilon * self.epsilon) + volume * volume).sqrt();
        let positive = (volume + root) * half;
        let slope = (one + volume / root) * half;
        let square = (wide_dot(a, a) + wide_dot(b, b) + wide_dot(c, c)) / three;
        let long = square.sqrt();
        let shape = square * long / positive;
        let size = weight * (volume * volume + one) * half / positive;
        let by_edge = long / positive;
        let by_volume = (weight * volume - (shape + size) * slope) / positive;
        let mut sums: Wide = [f64x8::splat(0.0); 3];
        for d in 0..3 {
            let g = |edge: Wide, normal: Wide| edge[d] * by_edge + normal[d] * by_volume;
            let (a, b, c) = (g(a, normals[0]), g(b, normals[1]), g(c, normals[2]));
            sums[d] = previous(a) + next(b) + across(c) - (a + b + c);
        }
        let sums = sums.map(f64x8::to_array);
        *force = std::array::from_fn(|i| sums.map(|x| x[i]));
        (shape + size).reduce_sum()
    }

    /// Goes downhill (L-BFGS).
    fn lower(&self, points: &mut Vec<Vec3>, cx: &Context<'_>) -> Result<(), JobError> {
        const KEPT: usize = 5;
        let pool = cx.pool;
        let mut forces = vec![[[0.0; 3]; 8]; self.cells.len()];
        let mut gradient = vec![[0.0; 3]; points.len()];
        let mut energy = self.at(points, &mut gradient, &mut forces, cx);
        // Steps, changes of the gradient, and 1 / their product
        let mut known: Vec<(Vec<Vec3>, Vec<Vec3>, f64)> = vec![];
        let mut next = points.clone();
        let mut next_gradient = gradient.clone();
        let mut way = gradient.clone();
        let onto = |way: &mut [Vec3], other: &[Vec3], by: f64| {
            let other = other.as_flattened();
            change(pool, [way.as_flattened_mut()], |piece, [way]| {
                way.iter_mut().zip(&other[piece]).for_each(|(w, o)| *w += by * o);
            });
        };
        for _ in 0..STEPS {
            cx.check_cancelled()?;
            way.copy_from_slice(&gradient);
            let mut shares = vec![];
            for (step, change, by) in known.iter().rev() {
                let share = by * all_dot(pool, step, &way);
                onto(&mut way, change, -share);
                shares.push(share);
            }
            let first = match known.last() {
                Some((_, change, by)) => 1.0 / (by * all_dot(pool, change, change)),
                None => 0.1 / all_dot(pool, &gradient, &gradient).sqrt().max(1e-300),
            };
            change(pool, [way.as_flattened_mut()], |_, [way]| {
                way.iter_mut().for_each(|w| *w *= first)
            });
            for ((step, change, by), share) in known.iter().zip(shares.iter().rev()) {
                let back = by * all_dot(pool, change, &way);
                onto(&mut way, step, share - back);
            }
            let slope = -all_dot(pool, &way, &gradient);
            if slope >= 0.0 {
                known.clear();
                continue;
            }
            let mut by = 1.0;
            let gain = loop {
                sum_of(pool, &mut next, points, &way, -by);
                let reached = self.at(&next, &mut next_gradient, &mut forces, cx);
                if reached <= energy + 1e-4 * by * slope {
                    let gain = energy - reached;
                    energy = reached;
                    break Some(gain);
                }
                by /= 2.0;
                if by < 1e-6 {
                    break None;
                }
            };
            let Some(gain) = gain else {
                break;
            };
            let (mut step, mut change) = match known.len() {
                KEPT => {
                    let (step, change, _) = known.remove(0);
                    (step, change)
                }
                _ => (vec![[0.0; 3]; points.len()], vec![[0.0; 3]; points.len()]),
            };
            sum_of(pool, &mut step, &next, points, -1.0);
            sum_of(pool, &mut change, &next_gradient, &gradient, -1.0);
            let product = all_dot(pool, &step, &change);
            if product > 0.0 {
                known.push((step, change, 1.0 / product));
            }
            std::mem::swap(points, &mut next);
            std::mem::swap(&mut gradient, &mut next_gradient);
            if gain < 1e-5 * energy {
                break;
            }
        }
        Ok(())
    }
}

/// Whether the mesh with these points lies along `part`, but for a `few` of them. Of a halved mesh only its own half counts.
fn follows(
    points: &[Vec3],
    sides: &Sides,
    (part, few): (&Surface, Few),
    mirrors: [Option<f64>; 3],
    size: f64,
    cx: &Context<'_>,
) -> Result<bool, JobError> {
    let mut number = vec![u32::MAX; points.len()];
    let mut own = Surface {
        points: vec![],
        triangles: vec![],
    };
    for side in &sides.corners {
        let [a, b, c, d] = side.map(|p| {
            let number = &mut number[p as usize];
            if *number == u32::MAX {
                *number = own.points.len() as u32;
                own.points.push(scale(points[p as usize], size));
            }
            *number
        });
        own.triangles.extend([[a, b, c], [a, c, d]]);
    }
    let (min, max) = bounds(&own.points);
    let beyond = |p: Vec3| {
        (0..3).any(|d| {
            mirrors[d].is_some_and(|at| {
                if min[d] + max[d] > 2.0 * at {
                    p[d] < at
                } else {
                    p[d] > at
                }
            })
        })
    };
    let near = CLOSE.map(|x| x * size);
    Ok(is_close(&own, part, near, few, &|_| false, cx)? && is_close(part, &own, near, few, &beyond, cx)?)
}

/// What takes part in the smoothing: the cells with a point that may move.
struct Moving {
    /// Number of each point in the whole mesh
    points: Vec<u32>,
    cells: Vec<[u32; 8]>,
    sides: Sides,
}

impl Moving {
    fn new(moves: &[bool], cells: &[[u32; 8]], sides: &Sides) -> Self {
        let any = |corners: &[u32]| corners.iter().any(|p| moves[*p as usize]);
        let cells: Vec<[u32; 8]> = cells.iter().filter(|c| any(*c)).copied().collect();
        let mut points: Vec<u32> = cells.as_flattened().to_vec();
        points.sort_unstable();
        points.dedup();
        let mut number = vec![u32::MAX; moves.len()];
        (0..).zip(&points).for_each(|(n, p)| number[*p as usize] = n);
        let (corners, faces) = sides
            .corners
            .iter()
            .zip(&sides.faces)
            .filter(|(corners, _)| any(*corners))
            .map(|(corners, face)| (corners.map(|p| number[p as usize]), *face))
            .unzip();
        Self {
            cells: cells.iter().map(|c| c.map(|p| number[p as usize])).collect(),
            points,
            sides: Sides { corners, faces },
        }
    }
}

/// The points that may move: those up to [`DEPTH`] cells from one that has to, off its face or at a cell that is not nearly
/// a cube.
fn moving(
    points: &[Vec3],
    cells: &[[u32; 8]],
    sides: &Sides,
    skin: &Skin<'_>,
    size: f64,
    cx: &Context<'_>,
) -> Vec<bool> {
    /// In cells, and for the corners of a box as a share
    const NEARLY: f64 = 1e-3;
    /// The longest edge of a cell to the shortest. A layer on a flat face starts as two rows of 0.6 and 0.4.
    const EVEN: f64 = 1.2;
    let is_even = |cell: &[u32; 8]| {
        let ends = (0..8).flat_map(|i| EDGES[i].map(|j| (cell[i], cell[j])));
        let (short, long) = ends
            .map(|(a, b)| length(sub(points[a as usize], points[b as usize])))
            .fold((f64::INFINITY, 0.0), |(short, long): (f64, f64), x| {
                (short.min(x), long.max(x))
            });
        long <= EVEN * short
    };
    let mut moves = vec![false; points.len()];
    for pull in pulls(points, sides, skin, size, cx) {
        moves[pull.point as usize] |= (dot(points[pull.point as usize], pull.normal) - pull.at).abs() > NEARLY;
    }
    for cell in cells
        .iter()
        .filter(|c| upright_quality(points, c) < 1.0 - NEARLY || !is_even(c))
    {
        cell.iter().for_each(|p| moves[*p as usize] = true);
    }
    for _ in 0..DEPTH {
        let before = moves.clone();
        for cell in cells.iter().filter(|c| c.iter().any(|p| before[*p as usize])) {
            cell.iter().for_each(|p| moves[*p as usize] = true);
        }
    }
    moves
}

/// `size` is that of the cells that the part should get. Points at the places in `mirrors` along x, y and z stay there.
/// The mesh has to lie along the surface in `close`, if any: bad cells leave their faces in the last turns, so it stays as it was when it
/// last did.
pub fn smooth(
    made: &mut Cells,
    sides: &Sides,
    skin: &Skin<'_>,
    mirrors: [Option<f64>; 3],
    close: Option<(&Surface, Few)>,
    size: f64,
    cx: &Context<'_>,
) -> Result<(), JobError> {
    let all: Vec<Vec3> = made.points.iter().map(|p| scale(*p, 1.0 / size)).collect();
    let moves = moving(&all, &made.cells, sides, skin, size, cx);
    let part = Moving::new(&moves, &made.cells, sides);
    let count = part.points.len();
    let mut points: Vec<Vec3> = part.points.iter().map(|p| all[*p as usize]).collect();
    let mut first_use = vec![0u32; count + 1];
    part.cells
        .as_flattened()
        .iter()
        .for_each(|p| first_use[*p as usize + 1] += 1);
    (0..count).for_each(|p| first_use[p + 1] += first_use[p]);
    let mut uses = vec![0; part.cells.len() * 8];
    let mut free = first_use.clone();
    for (u, p) in part.cells.as_flattened().iter().enumerate() {
        uses[free[*p as usize] as usize] = u as u32;
        free[*p as usize] += 1;
    }
    let mut held = vec![];
    for (d, at) in (0..).zip(mirrors).filter_map(|(d, at)| Some((d, at? / size))) {
        for (p, point) in (0..).zip(&mut points) {
            if (point[d] - at).abs() < 1e-3 {
                point[d] = at;
                held.push((p, d));
            }
        }
    }
    for (n, p) in (0..).zip(&part.points) {
        if !moves[*p as usize] {
            held.extend([(n, 0), (n, 1), (n, 2)]);
        }
    }
    let mut energy = Energy {
        cells: &part.cells,
        uses,
        first_use,
        pulls: vec![],
        held,
        epsilon: 0.0,
    };
    let mut share = vec![1.0; count];
    let mut weight = 5.0;
    // Meshes without a bad cell, the last one at the end.
    let mut good: Vec<Vec<Vec3>> = vec![];
    let moved = |points: &[Vec3]| {
        let mut all = all.clone();
        part.points
            .iter()
            .zip(points)
            .for_each(|(p, at)| all[*p as usize] = *at);
        all
    };
    let last_close = |good: &[Vec<Vec3>], part: (&Surface, Few)| {
        for (n, points) in good.iter().enumerate().rev() {
            if follows(&moved(points), sides, part, mirrors, size, cx)? {
                return Ok(Some(n));
            }
        }
        Ok::<_, JobError>(None)
    };
    for turn in 0..TURNS + EXTRA {
        if turn >= FIRM {
            let mut worst = 1.0f64;
            let mut bad = vec![false; count];
            for cell in &part.cells {
                let q = upright_quality(&points, cell);
                worst = worst.min(q);
                if q < BAD {
                    cell.iter().for_each(|p| bad[*p as usize] = true);
                }
            }
            if let Some(surface) = close {
                if worst > WORST {
                    good.push(points.clone());
                }
                if turn == LAST_CHANCE && last_close(&good, surface)?.is_none() {
                    return Err(JobError::BadInput(OFF.into()));
                }
            }
            if turn >= TURNS && worst > GOOD_ENOUGH {
                break;
            }
            (0..count).filter(|p| bad[*p]).for_each(|p| share[p] *= 0.1);
        }
        energy.pulls = pulls(&points, &part.sides, skin, size, cx);
        energy
            .pulls
            .iter_mut()
            .for_each(|p| p.weight = weight * share[p.point as usize]);
        weight = f64::min(2.5 * weight, 5000.0);
        let least = part.cells.iter().flat_map(|cell| {
            let at = cell.map(|p| points[p as usize]);
            (0..8).map(move |i| {
                let [a, b, c] = EDGES[i].map(|j| sub(at[j], at[i]));
                dot(a, cross(b, c))
            })
        });
        let least = least.fold(f64::INFINITY, f64::min);
        energy.epsilon = (1e-6 + 0.04 * least.min(0.0) * least.min(0.0)).sqrt();
        energy.lower(&mut points, cx)?;
    }
    if let Some(surface) = close
        && let Some(n) = last_close(&good, surface)?
    {
        points = good.swap_remove(n);
    }
    made.points = moved(&points).iter().map(|p| scale(*p, size)).collect();
    Ok(())
}

/// One for each point and each face it lies on. Where a face turns sharply at the point, one for each way its sides face.
fn pulls(points: &[Vec3], sides: &Sides, skin: &Skin<'_>, size: f64, cx: &Context<'_>) -> Vec<Pull> {
    const SHARP: f64 = 0.88;
    let normals: Vec<Vec3> = sides.corners.iter().map(|s| side_normal(points, s)).collect();
    let questions: Vec<Question> = (0..normals.len())
        .map(|s| Question {
            place: scale(side_middle(points, &sides.corners[s]), size),
            face: sides.faces[s],
            normal: normals[s],
        })
        .collect();
    let on_face = skin.ask(&questions, cx);
    // Point, face, and the corner of the side
    let mut corners: Vec<(u32, u32, u32)> = vec![];
    for (s, side) in sides.corners.iter().enumerate() {
        corners.extend(side.iter().map(|p| (*p, sides.faces[s], s as u32)));
    }
    corners.sort_unstable();
    let mut wanted: Vec<(u32, u32, Vec3)> = vec![];
    for group in corners.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let faces = |s: u32| on_face[s as usize].normal;
        let sum = group.iter().fold([0.0; 3], |sum, c| add(sum, faces(c.2)));
        let mean = scale(sum, 1.0 / length(sum).max(1e-30));
        let sharp = group.iter().any(|c| dot(mean, faces(c.2)) < SHARP);
        let way = |s: u32| {
            if !sharp {
                return 0;
            }
            let n = faces(s);
            let d = (0..3).fold(0, |m, d| if n[d].abs() > n[m].abs() { d } else { m });
            1 + 2 * d + usize::from(n[d] > 0.0)
        };
        for kind in 0..7 {
            let mut of_kind = group.iter().filter(|c| way(c.2) == kind).peekable();
            if of_kind.peek().is_some() {
                let sum = of_kind.fold([0.0; 3], |sum, c| add(sum, normals[c.2 as usize]));
                let normal = scale(sum, 1.0 / length(sum).max(1e-30));
                wanted.push((group[0].0, group[0].1, normal));
            }
        }
    }
    let questions: Vec<Question> = wanted
        .iter()
        .map(|(p, face, normal)| Question {
            place: scale(points[*p as usize], size),
            face: *face,
            normal: *normal,
        })
        .collect();
    let answers = skin.ask(&questions, cx);
    let pull = |((point, _, _), answer): (&(u32, u32, Vec3), &super::skin::Answer)| Pull {
        point: *point,
        normal: answer.normal,
        at: dot(answer.place, answer.normal) / size,
        weight: 0.0,
    };
    wanted.iter().zip(&answers).map(pull).collect()
}

pub fn side_middle(points: &[Vec3], side: &[u32; 4]) -> Vec3 {
    scale(side.iter().fold([0.0; 3], |sum, p| add(sum, points[*p as usize])), 0.25)
}

/// Zero for a side without an area.
pub fn side_normal(points: &[Vec3], side: &[u32; 4]) -> Vec3 {
    let [a, b, c, d] = side.map(|p| points[p as usize]);
    let normal = cross(sub(c, a), sub(d, b));
    if dot(normal, normal) > 0.0 {
        normalized(normal)
    } else {
        normal
    }
}
