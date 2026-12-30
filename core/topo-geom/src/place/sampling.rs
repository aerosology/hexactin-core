//! The density on a mesh, read off at the nodes of a grid: for showing and saving a result, which work with grids.

use super::on_mesh::{OwnMesh, nodes_of, starts};
use super::zone::closest;
use super::{BEYOND, MOST_CELLS};
use crate::mesh::{measure, sides};
use crate::scan::bad;
use crate::vector::{Vec3, add, bounds, cross, dot, length, scale, sub};
use crate::{Surface, Volume};
use topo_core::discretization::{CellKind, Grid, Mesh, number};
use topo_core::job::{Context, JobError, try_vec};
use topo_core::math;

/// Edge of a cell of the grid, as a share of the mean distance between the nodes of the mesh. Measured.
const FINER: f64 = 0.4;
/// Each takes 16 bytes here and 9 in the page.
const MOST_NODES: usize = 2_000_000;

pub fn sampling_grid(surface: &Surface, volume: &Volume) -> Result<Grid, JobError> {
    // Two layers at least: the page takes a single one for a plane problem.
    grid_for(surface, volume, |_, share| [math::pow(share, 1.0 / 3.0); 3], 2.0)
}

/// The same for a mesh with a single layer of cells along z: one layer here as well, so that it is a plane problem.
pub fn sampling_layer(surface: &Surface, volume: &Volume) -> Result<Grid, JobError> {
    let edges = |thick: f64, share: f64| {
        // Two nodes above each other share what is around them.
        let edge = (2.0 * share / thick).sqrt();
        [edge, edge, f64::INFINITY]
    };
    grid_for(surface, volume, edges, 1.0)
}

/// `edges` follow from the thickness along z and the volume for each node.
fn grid_for(
    surface: &Surface,
    volume: &Volume,
    edges: impl Fn(f64, f64) -> Vec3,
    least: f64,
) -> Result<Grid, JobError> {
    let (nodes, size) = mesh_size(&volume.mesh)?;
    let (min, max) = bounds(&surface.points);
    let extent = sub(max, min);
    let share = size / nodes as f64;
    if !(share.is_finite() && share > 0.0) {
        return bad("the mesh has no volume");
    }
    let mut edges = scale(edges(extent[2], share), FINER);
    let count = |edges: Vec3| -> Vec3 { std::array::from_fn(|d| (extent[d] / edges[d] - BEYOND).ceil().max(least)) };
    while count(edges).iter().map(|n| n + 1.0).product::<f64>() > MOST_NODES as f64 {
        edges = scale(edges, 1.02);
    }
    let cells = count(edges);
    let size = edges.map(|edge| if edge.is_finite() { edge } else { extent[2] });
    let grid = Grid {
        cells: cells.map(|n| n as usize),
        size,
        // What the cells are longer than the part is shared between both ends.
        origin: std::array::from_fn(|d| min[d] - 0.5 * (cells[d] * size[d] - extent[d])),
    };
    grid.check()?;
    Ok(grid)
}

#[derive(Clone, Copy)]
struct Place {
    /// Cell and piece of it, or [`OUTSIDE`] and a triangle of the surface, or [`NOWHERE`].
    from: u32,
    /// Those of the last three ends of the piece, the first gets what is missing to 1; or those of the corners of the
    /// triangle.
    weights: [f32; 3],
}

/// Bits for the piece of a cell; a hexahedron has the most, 24.
const PIECES: u32 = 5;
const OUTSIDE: u32 = 1 << 31;
const NOWHERE: Place = Place {
    from: u32::MAX,
    weights: [0.0; 3],
};

pub struct Sampling {
    places: Vec<Place>,
    kinds: Vec<CellKind>,
    nodes: Vec<u32>,
    start: Vec<u32>,
    /// Of the surface.
    triangles: Vec<[u32; 3]>,
    count: usize,
    pieces: [Vec<Piece>; 4],
}

/// A side of a cell and, unless that is a triangle, the edge of it that the piece stands on.
type Piece = (&'static [usize], Option<usize>);

/// The tetrahedra that a cell is cut into, from its middle to each side and there around the middle of the side: the
/// same on both sides of a bent one, so the density has no steps. By kind of cell.
fn pieces() -> [Vec<Piece>; 4] {
    use CellKind::{Hexahedron, Prism, Pyramid, Tetrahedron};
    let kinds = [Tetrahedron, Pyramid, Prism, Hexahedron];
    debug_assert!(kinds.iter().enumerate().all(|(i, kind)| *kind as usize == i));
    kinds.map(|kind| {
        let of_side = |side: &&'static [usize]| {
            let side = *side;
            let around = if side.len() == 3 { 0..1 } else { 0..4 };
            around.map(move |edge| (side, (side.len() == 4).then_some(edge)))
        };
        sides(kind).iter().flat_map(of_side).collect()
    })
}

/// What lies at the four ends of a piece, from what lies at the corners of the cell and in its middle.
fn ends<const N: usize>((side, edge): Piece, middle: [f64; N], at: impl Fn(usize) -> [f64; N]) -> [[f64; N]; 4] {
    match edge {
        None => [middle, at(side[0]), at(side[1]), at(side[2])],
        Some(edge) => [
            middle,
            mean(side.iter().map(|c| at(*c))),
            at(side[edge]),
            at(side[(edge + 1) % 4]),
        ],
    }
}

fn mean<const N: usize>(values: impl ExactSizeIterator<Item = [f64; N]>) -> [f64; N] {
    let share = 1.0 / values.len() as f64;
    let mut sum = [0.0; N];
    values.for_each(|value| sum.iter_mut().zip(value).for_each(|(s, v)| *s += v));
    sum.map(|s| s * share)
}

/// As the weights of its ends, which grow evenly along each direction.
struct Tetrahedron {
    first: Vec3,
    /// How the weights of the last three ends grow. No numbers for a flat one, in which nothing lies then.
    slopes: [Vec3; 3],
}

impl Tetrahedron {
    fn new([a, b, c, d]: [Vec3; 4]) -> Self {
        let (b, c, d) = (sub(b, a), sub(c, a), sub(d, a));
        let volume = dot(b, cross(c, d));
        Self {
            first: a,
            slopes: [cross(c, d), cross(d, b), cross(b, c)].map(|s| scale(s, 1.0 / volume)),
        }
    }

    /// The weights of the last three ends at `p`, or none if it lies outside.
    fn inside(&self, p: Vec3) -> Option<[f64; 3]> {
        /// A place on a border belongs to both sides; rounding must not lose it.
        const MARGIN: f64 = 1e-9;
        let p = sub(p, self.first);
        let weights = self.slopes.map(|s| dot(p, s));
        let first = 1.0 - weights[0] - weights[1] - weights[2];
        (first >= -MARGIN && weights.iter().all(|w| *w >= -MARGIN)).then_some(weights)
    }

    /// Whether something of it may lie in a box, by the largest weight of each end there.
    fn may_reach(&self, center: Vec3, half: Vec3) -> bool {
        /// Rather too large a piece than one too few.
        const MARGIN: f64 = 1e-6;
        let p = sub(center, self.first);
        let [u, v, w] = self.slopes;
        let first = scale(add(add(u, v), w), -1.0);
        [(1.0, first), (0.0, u), (0.0, v), (0.0, w)]
            .iter()
            .all(|(at, s)| at + dot(p, *s) + dot(half, s.map(f64::abs)) >= -MARGIN)
    }
}

#[derive(Clone, Copy)]
struct Nodes {
    first: [usize; 3],
    end: [usize; 3],
}

impl Nodes {
    /// Those in a box around points, `more` larger on each side.
    fn around(grid: &Grid, points: &[Vec3], more: f64) -> Self {
        let (min, max) = bounds(points);
        let place = |x: f64, d: usize| (x - grid.origin[d]) / grid.size[d];
        Self {
            first: [0, 1, 2].map(|d| (place(min[d] - more, d) - 1e-6).ceil().max(0.0) as usize),
            end: [0, 1, 2].map(|d| {
                let end = (place(max[d] + more, d) + 1e-6).floor() + 1.0;
                (end.max(0.0) as usize).min(grid.cells[d] + 1)
            }),
        }
    }

    /// Calls `visit` with the number and the place of each node. Large boxes are halved, and halves that `may_reach`
    /// denies from their middle and half their size are left out: a long oblique cell has a large box, but few nodes.
    fn visit(
        self,
        grid: &Grid,
        cx: &Context<'_>,
        may_reach: &dyn Fn(Vec3, Vec3) -> bool,
        visit: &mut dyn FnMut(usize, Vec3),
    ) -> Result<(), JobError> {
        const FEW: usize = 32;
        let Self { first, end } = self;
        let count = [0, 1, 2].map(|d| end[d].saturating_sub(first[d]));
        let at = |i: [usize; 3]| [0, 1, 2].map(|d| grid.origin[d] + i[d] as f64 * grid.size[d]);
        if count.iter().product::<usize>() <= FEW {
            let row = grid.cells.map(|c| c + 1);
            for k in first[2]..end[2] {
                for j in first[1]..end[1] {
                    (first[0]..end[0]).for_each(|i| visit(number(row, [i, j, k]), at([i, j, k])));
                }
            }
            return Ok(());
        }
        cx.check_cancelled()?;
        let half = [0, 1, 2].map(|d| 0.5 * (count[d] - 1) as f64 * grid.size[d]);
        if !may_reach(add(at(first), half), half) {
            return Ok(());
        }
        let longest = (0..3).fold(0, |a, b| if count[b] > count[a] { b } else { a });
        let (mut low, mut high) = (self, self);
        low.end[longest] = first[longest] + count[longest] / 2;
        high.first[longest] = low.end[longest];
        low.visit(grid, cx, may_reach, visit)?;
        high.visit(grid, cx, may_reach, visit)
    }
}

/// Nodes that a cell uses, and the volume of all cells.
pub fn mesh_size(mesh: &Mesh) -> Result<(usize, f64), JobError> {
    let nodes = topo_core::mesh::used(mesh)?.iter().filter(|used| **used).count();
    let start = starts(&mesh.kinds)?;
    let cells = mesh.kinds.iter().enumerate();
    let volume = cells
        .map(|(c, kind)| measure(*kind, nodes_of(&mesh.nodes, &start, c), &mesh.points).0)
        .sum();
    Ok((nodes, volume))
}

impl Sampling {
    /// Nodes of the grid inside of the mesh take the density there. Those outside, but at a cell of the grid that the
    /// part reaches into, take that of the nearest place on the surface, so the density is right up to the surface.
    pub fn new(surface: &Surface, volume: Volume, grid: &Grid, cx: &Context<'_>) -> Result<Self, JobError> {
        cx.check_cancelled()?;
        grid.check()?;
        if grid.cell_count() as f64 > MOST_CELLS {
            return bad("the grid for the result has more than 20 million cells");
        }
        let own = OwnMesh::new(surface, &volume)?;
        let mesh = &volume.mesh;
        if mesh.kinds.len() >= (OUTSIDE >> PIECES) as usize || surface.triangles.len() >= OUTSIDE as usize - 1 {
            return bad("the mesh has too many cells");
        }
        let pieces = pieces();
        let mut places = try_vec(NOWHERE, grid.node_count())?;
        for (cell, kind) in mesh.kinds.iter().enumerate() {
            if cell % 1024 == 0 {
                cx.check_cancelled()?;
            }
            let nodes = own.cell(cell);
            let mut corners = [[0.0; 3]; 8];
            corners
                .iter_mut()
                .zip(nodes)
                .for_each(|(to, n)| *to = mesh.points[*n as usize]);
            let middle = own.center(cell);
            for (i, piece) in pieces[*kind as usize].iter().enumerate() {
                let ends = ends(*piece, middle, |c| corners[c]);
                let tetrahedron = Tetrahedron::new(ends);
                Nodes::around(grid, &ends, 0.0).visit(
                    grid,
                    cx,
                    &|center, half| tetrahedron.may_reach(center, half),
                    &mut |node, p| {
                        if places[node].from != NOWHERE.from {
                            return;
                        }
                        if let Some(weights) = tetrahedron.inside(p) {
                            places[node] = Place {
                                from: (cell as u32) << PIECES | i as u32,
                                weights: weights.map(|w| w as f32),
                            };
                        }
                    },
                )?;
            }
        }

        // From a corner of a cell of the grid to anywhere in it.
        let reach = length(grid.size) * (1.0 + 1e-6);
        let mut nearest = try_vec(f64::INFINITY, places.len())?;
        let mut triangles = try_vec([0; 3], surface.triangles.len())?;
        for (t, nodes) in triangles.iter_mut().enumerate() {
            if t % 1024 == 0 {
                cx.check_cancelled()?;
            }
            *nodes = own.triangle(t);
            let corners = surface.triangles[t].map(|p| surface.points[p as usize]);
            Nodes::around(grid, &corners, reach).visit(
                grid,
                cx,
                &|center, half| closest(center, corners).0 <= reach + length(half),
                &mut |node, p| {
                    let place = &mut places[node];
                    if place.from < OUTSIDE {
                        return;
                    }
                    let (distance, weights) = closest(p, corners);
                    if distance <= reach && distance < nearest[node] {
                        nearest[node] = distance;
                        *place = Place {
                            from: OUTSIDE | t as u32,
                            weights: weights.map(|w| w as f32),
                        };
                    }
                },
            )?;
        }
        let start = own.start;
        let count = mesh.points.len();
        let Mesh { kinds, nodes, .. } = volume.mesh;
        Ok(Self {
            places,
            kinds,
            nodes,
            start,
            triangles,
            count,
            pieces,
        })
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// From `N` values per node of the mesh to as many per node of the grid, 0 where the part does not reach.
    pub fn read<const N: usize>(&self, values: &[[f64; N]], to: &mut [[f32; N]]) {
        assert!(values.len() == self.count && to.len() == self.places.len());
        for (to, Place { from, weights }) in to.iter_mut().zip(&self.places) {
            let [u, v, w] = weights.map(f64::from);
            *to = if *from == NOWHERE.from {
                [0.0; N]
            } else if *from >= OUTSIDE {
                let [a, b, c] = self.triangles[(from - OUTSIDE) as usize].map(|n| values[n as usize]);
                std::array::from_fn(|i| (u * a[i] + v * b[i] + w * c[i]) as f32)
            } else {
                let cell = (from >> PIECES) as usize;
                let nodes = nodes_of(&self.nodes, &self.start, cell);
                let at = |c: usize| values[nodes[c] as usize];
                let middle = mean((0..nodes.len()).map(at));
                let piece = self.pieces[self.kinds[cell] as usize][(from & ((1 << PIECES) - 1)) as usize];
                let [a, b, c, d] = ends(piece, middle, at);
                std::array::from_fn(|i| (a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i]) + w * (d[i] - a[i])) as f32)
            };
        }
    }
}
