//! The distances to the surface of a result that may move, kept near it, and the surface at another distance.

use super::thickness::inwards;
use crate::Surface;
use crate::fitted::is_nearly_mirrored;
use crate::iso::iso_surface_of;
use crate::memory::make_room;
use crate::place::{Allowed, Body, FaceCondition, symmetries};
use crate::recalculate::found_on;
use crate::scan::bad;
use crate::struts::{Region, Triangles, outside, zones};
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use std::sync::{Arc, Mutex, OnceLock};
use topo_core::discretization::Grid;
use topo_core::job::{Context, JobError, try_vec};

/// Nodes along each edge of a block. Only blocks near the surface keep values.
const BLOCK: usize = 8;
const IN_BLOCK: usize = BLOCK * BLOCK * BLOCK;
/// With more nodes than this the grid is as coarse as that of the result instead of twice as fine.
const MOST: f64 = 6e7;
/// The density goes from 0 to 2 within so many cells on both sides of the surface.
const SOFT: f64 = 2.0;
/// A triangle lower than this share of the part has no clear direction and is left out. What is beside it stands in for it.
const NEEDLE: f64 = 1e-4;

/// The surface of a result seen from the middle of the part, and which of its triangles may move
pub struct Sheet<'a> {
    pub points: Vec<Vec3>,
    pub triangles: &'a [[u32; 3]],
    pub is_free: Vec<bool>,
}

/// At a node: the distance to the surface, negative in the material, and how far the surface may move there, inwards and outwards
type At = [f32; 3];

enum Block {
    Solid,
    Empty,
    Near(Vec<At>),
}

pub struct Shifting {
    /// Seen from the middle of the part
    grid: Grid,
    middle: Vec3,
    /// What moves, as it was
    free: Triangles,
    blocks: Vec<Block>,
    count: [usize; 3],
    reach: f64,
    area: f64,
}

/// A result whose surface is to be moved
pub struct Shape<'a> {
    /// Closed, and cut with the part
    pub surface: &'a Surface,
    pub part: &'a Surface,
    pub conditions: &'a [FaceCondition],
    /// Loads, as for [`PartInGrid`](crate::run::PartInGrid)
    pub together: &'a [Vec<usize>],
    /// What the cut with the part takes out of it beside: their walls stay, as the sides of the part do.
    pub pockets: &'a [Body],
    /// Edge of the cells of the optimization
    pub cell: f64,
}

/// The triangles that the optimization has made: those that do not lie on the part.
pub(crate) fn sheet<'a>(shape: &Shape<'a>, middle: Vec3, cx: &Context<'_>) -> Result<Sheet<'a>, JobError> {
    let Surface { points, triangles } = shape.surface;
    if triangles.as_flattened().iter().any(|p| *p as usize >= points.len()) {
        return bad("a triangle has a point that does not exist");
    }
    let (min, max) = bounds(&shape.part.points);
    let low = NEEDLE * (0..3).fold(0.0f64, |m, d| m.max(max[d] - min[d]));
    let found = found_on(shape.surface, shape.part, cx)?;
    let is_free = triangles.iter().zip(found).map(|(t, on)| {
        let [a, b, c] = t.map(|p| points[p as usize]);
        let edges = [sub(b, a), sub(c, a), sub(c, b)];
        let middle = scale(add(add(a, b), c), 1.0 / 3.0);
        let in_wall = |body: &Body| outside(body, middle).abs() < low;
        let longest = edges.iter().fold(0.0f64, |m, e| m.max(length(*e)));
        on.is_none() && length(cross(edges[0], edges[1])) > low * longest && !shape.pockets.iter().any(in_wall)
    });
    Ok(Sheet {
        is_free: is_free.collect(),
        points: points.iter().map(|p| sub(*p, middle)).collect(),
        triangles,
    })
}

impl Shifting {
    /// `least`: the least thickness that moving inwards may leave; what is thinner already stays as it is. `reach`: the farthest that the
    /// surface is going to move, both ways.
    pub fn new(shape: &Shape<'_>, least: f64, reach: f64, cx: &Context<'_>) -> Result<Self, JobError> {
        if !(shape.cell.is_finite() && shape.cell > 0.0) {
            return bad("the cells need a size above zero");
        }
        if !(least.is_finite() && least >= 0.0 && reach.is_finite() && reach > 0.0) {
            return bad("the least thickness must not be below zero, and the surface needs room to move");
        }
        let (min, max) = bounds(&shape.part.points);
        let middle = scale(add(min, max), 0.5);
        let sheet = sheet(shape, middle, cx)?;
        let corners = shape
            .surface
            .triangles
            .iter()
            .map(|t| t.map(|p| sheet.points[p as usize]));
        let corners: Vec<[Vec3; 3]> = corners.collect();
        let free = (0..corners.len()).filter(|t| sheet.is_free[*t]);
        let free: Vec<u32> = free.map(|t| t as u32).collect();
        let Some(surface) = Triangles::new(free.iter().map(|t| corners[*t as usize]).collect(), free, cx)? else {
            return bad("the result fills the part, so there is no surface to move");
        };
        let sides = surface
            .corners
            .iter()
            .map(|[a, b, c]| 0.5 * length(cross(sub(*b, *a), sub(*c, *a))));
        let area = sides.sum();
        let room = inwards(&sheet, &corners, least, reach, cx)?;

        let size = shape.cell;
        // The middle of the grid is that of the part, so that a symmetric result stays symmetric.
        let half = |size: f64| sub(max, min).map(|e| (0.5 * e / size).ceil() + 2.0);
        let nodes = |size: f64| half(size).iter().map(|n| 2.0 * n + 1.0).product::<f64>();
        let size = if nodes(0.5 * size) > MOST { size } else { 0.5 * size };
        if nodes(size) > 64.0 * MOST {
            return bad("the cells are too small for the size of the part");
        }
        let half = half(size);
        let grid = Grid {
            cells: half.map(|n| 2 * n as usize),
            size: [size; 3],
            origin: half.map(|n| -n * size),
        };

        let mut zones = zones(shape.part, shape.conditions, middle, cx)?;
        let allowed = symmetries(shape.part, shape.conditions, shape.together, cx)?;
        for d in 0..3 {
            if matches!(allowed[d], Allowed::ByAll | Allowed::Reversing | Allowed::ByEach)
                && is_nearly_mirrored(shape.surface, d, middle[d], size, cx)?
            {
                zones.mirror(d, 0.01 * size, cx)?;
            }
        }
        // Beyond these no value is asked for.
        let beside = reach + SOFT * size;
        let empty: Vec<_> = zones.empty.iter().map(|zone| (zone.bounds(beside), zone)).collect();
        let solid: Vec<_> = zones.solid.iter().map(|zone| (zone.bounds(beside), zone)).collect();
        let outside = |zones: &[((Vec3, Vec3), &Arc<Region>)], p: Vec3| {
            let near = zones
                .iter()
                .filter(|((min, max), _)| (0..3).all(|d| min[d] <= p[d] && p[d] <= max[d]));
            near.fold(f64::INFINITY, |least, (_, zone)| least.min(zone.outside(p).0))
        };
        let at = |p: Vec3, limit: f64| -> (f64, At) {
            let Some(nearest) = surface.nearest_point(p, &[], limit) else {
                return (f64::INFINITY, [f32::INFINITY, 0.0, 0.0]);
            };
            let off = if dot(nearest.way, nearest.normal) > 0.0 {
                nearest.off
            } else {
                -nearest.off
            };
            let ends = shape.surface.triangles[surface.ids[nearest.triangle as usize] as usize];
            let room: f64 = ends
                .iter()
                .zip(nearest.weights)
                .map(|(p, w)| w * room[*p as usize])
                .sum();
            // Not out of a solid zone, and not into an empty one.
            let inwards = room.min((outside(&solid, p) - off).max(0.0));
            let outwards = (off + outside(&empty, p)).clamp(0.0, reach);
            (nearest.off, [off as f32, inwards as f32, outwards as f32])
        };

        let count = grid.cells.map(|c| (c + 1).div_ceil(BLOCK));
        let place = |n: [usize; 3]| [0, 1, 2].map(|d| grid.origin[d] + size * n[d] as f64);
        let across = 0.5 * (BLOCK - 1) as f64 * size * 3f64.sqrt();
        let fill = |b: usize| -> Result<Block, JobError> {
            cx.check_cancelled()?;
            let first = [b % count[0], b / count[0] % count[1], b / count[0] / count[1]].map(|n| BLOCK * n);
            let center = add(place(first), [0.5 * (BLOCK - 1) as f64 * size; 3]);
            let Some(nearest) = surface.nearest_point(center, &[], f64::INFINITY) else {
                return Ok(Block::Empty);
            };
            if nearest.off > across + beside {
                let is_outside = dot(nearest.way, nearest.normal) > 0.0;
                return Ok(if is_outside { Block::Empty } else { Block::Solid });
            }
            let mut all = try_vec([0.0; 3], IN_BLOCK)?;
            // From node to node the distance changes at most as much as the place.
            let mut limit = nearest.off + across;
            for (n, to) in all.iter_mut().enumerate() {
                let [i, j, k] = [n % BLOCK, n / BLOCK % BLOCK, n / BLOCK / BLOCK];
                if i == 0 {
                    limit = nearest.off + across;
                }
                let off;
                (off, *to) = at(
                    place([first[0] + i, first[1] + j, first[2] + k]),
                    (limit + size) * (1.0 + 1e-6),
                );
                limit = off;
            }
            Ok(Block::Near(all))
        };
        let filled: Vec<OnceLock<Result<Block, JobError>>> =
            (0..count.iter().product()).map(|_| OnceLock::new()).collect();
        cx.pool.run(filled.len(), 4, &|b| {
            let _ = filled[b].set(fill(b));
        });
        let mut blocks = vec![];
        make_room(&mut blocks, filled.len())?;
        for block in filled {
            blocks.push(block.into_inner().unwrap_or(Err(JobError::Cancelled))?);
        }
        Ok(Self {
            grid,
            middle,
            free: surface,
            blocks,
            count,
            reach,
            area,
        })
    }

    /// Edge of the cells of the grid that the surface is made on
    pub fn size(&self) -> f64 {
        self.grid.size[0]
    }

    /// Of the surface that moves
    pub fn area(&self) -> f64 {
        self.area
    }

    /// The solid with its surface moved outwards by `shift`, inwards below 0. Not cut with the part yet: it goes on beyond its sides.
    pub fn surface(&self, shift: f64, cx: &Context<'_>) -> Result<Surface, JobError> {
        if shift.is_nan() || shift.abs() > self.reach {
            return bad(format!("the surface cannot move by {shift}"));
        }
        let (shift, soft) = (shift as f32, (SOFT * self.size()) as f32);
        let [nx, ny, _] = self.grid.cells.map(|c| c + 1);
        let mut surface = iso_surface_of(&self.grid, 1.0, cx, &mut |k, values| {
            let rows: Vec<Mutex<&mut [f64]>> = values.chunks_mut(nx).map(Mutex::new).collect();
            cx.pool.run(ny, 16, &|j| {
                let Ok(mut row) = rows[j].lock() else { return };
                for (b, to) in row.chunks_mut(BLOCK).enumerate() {
                    let block = b + self.count[0] * (j / BLOCK + self.count[1] * (k / BLOCK));
                    match &self.blocks[block] {
                        Block::Solid => to.fill(2.0),
                        Block::Empty => to.fill(0.0),
                        Block::Near(all) => {
                            let from = &all[BLOCK * (j % BLOCK + BLOCK * (k % BLOCK))..];
                            for (to, [off, inwards, outwards]) in to.iter_mut().zip(from) {
                                let off = off - shift.clamp(-inwards, *outwards);
                                *to = f64::from((1.0 - off / soft).clamp(0.0, 2.0));
                            }
                        }
                    }
                }
            });
        })?;
        surface.points.iter_mut().for_each(|p| *p = add(*p, self.middle));
        Ok(surface)
    }

    /// From where the points of a part whose surface has moved by `shift` have come, to where they are; 0 away from what has moved.
    /// Right beside it the sides of the part follow.
    pub fn ways(&self, points: &[Vec3], shift: f64, cx: &Context<'_>) -> Result<Vec<Vec3>, JobError> {
        const AT_ONCE: usize = 1024;
        let mut ways = try_vec([0.0; 3], points.len())?;
        // The mesh of the part follows the surface to a small share of a cell.
        let limit = shift.abs() + 0.1 * self.size();
        let pieces: Vec<Mutex<&mut [Vec3]>> = ways.chunks_mut(AT_ONCE).map(Mutex::new).collect();
        cx.pool.run(pieces.len(), 1, &|k| {
            let Ok(mut piece) = pieces[k].lock() else { return };
            for (to, p) in piece.iter_mut().zip(&points[k * AT_ONCE..]) {
                if let Some(nearest) = self.free.nearest_point(sub(*p, self.middle), &[], limit) {
                    *to = nearest.way;
                }
            }
        });
        Ok(ways)
    }
}
