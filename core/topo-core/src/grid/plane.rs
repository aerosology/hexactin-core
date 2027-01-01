//! Grids with a single layer of cells, whose two planes of nodes move alike: along x and y by the same, along z by
//! opposite displacements. One plane then stands for both, and [`Fronts`] solves for it.

use super::elasticity::{Density, Elasticity, cell_matrices};
use super::layout::{Beam, Field, Layout, NOWHERE};
use super::multigrid::{Held, field};
use crate::discretization::number;
use crate::faces::Face;
use crate::fronts::{Fronts, LEAF, Part};
use crate::job::{Context, JobError, try_vec};
use crate::pool::Pool;
use crate::vector::{slices, slices_mut};
use std::ops::Range;
use std::simd::f64x4;

/// What differs by less than this share between the planes is the same on both, and counts with its mean.
const SAME: f64 = 1e-6;
/// For springs over faces and forces in the plane. On a curved wall both differ a little, as they are sums over points
/// that do not lie the same way in the upper and the lower half. The energy changes with the square of it.
const NEARLY_SAME: f64 = 1e-2;

/// Of a displacement along `component`, at a corner of a cell compared with the lower plane.
fn sign(component: usize, corner: usize) -> f64 {
    if component == 2 && corner >= 4 { -1.0 } else { 1.0 }
}

struct Cutter<'a> {
    nodes: [usize; 2],
    used: &'a [bool],
    parts: Vec<Part>,
}

impl Cutter<'_> {
    /// Returns the part of a rectangle of nodes, unless none of them is used.
    fn cut(&mut self, x: Range<usize>, y: Range<usize>) -> Option<usize> {
        let (width, height) = (x.len(), y.len());
        let (line, parts) = if width * height <= LEAF {
            ((x.clone(), y.clone()), vec![])
        } else if width >= height {
            let at = x.start + width / 2;
            let parts = vec![(x.start..at, y.clone()), (at + 1..x.end, y.clone())];
            ((at..at + 1, y.clone()), parts)
        } else {
            let at = y.start + height / 2;
            let parts = vec![(x.clone(), y.start..at), (x.clone(), at + 1..y.end)];
            ((x.clone(), at..at + 1), parts)
        };
        let children: Vec<usize> = parts.into_iter().filter_map(|(x, y)| self.cut(x, y)).collect();

        let [nx, ny] = self.nodes;
        let used = |x: Range<usize>, y: Range<usize>| {
            let all = y.flat_map(move |j| x.clone().map(move |i| i + nx * j));
            all.filter(|node| self.used[*node]).map(|node| node as u32)
        };
        let mut nodes: Vec<u32> = used(line.0, line.1).collect();
        let own = nodes.len();
        let wide = x.start.saturating_sub(1)..(x.end + 1).min(nx);
        if y.start > 0 {
            nodes.extend(used(wide.clone(), y.start - 1..y.start));
        }
        if x.start > 0 {
            nodes.extend(used(x.start - 1..x.start, y.clone()));
        }
        if x.end < nx {
            nodes.extend(used(x.end..x.end + 1, y.clone()));
        }
        if y.end < ny {
            nodes.extend(used(wide, y.end..y.end + 1));
        }
        if own == 0 && children.is_empty() {
            return None;
        }
        self.parts.push(Part {
            nodes,
            own,
            children,
            size: width * height,
        });
        Some(self.parts.len() - 1)
    }
}

/// Corner `c` lies at the far end along x if `c & 1`, along y if `c >> 1`.
fn corners(nx: usize, cell: usize) -> [usize; 4] {
    let first = cell + cell / (nx - 1);
    [first, first + 1, first + nx, first + nx + 1]
}

pub struct Plane {
    layout: Layout,
    fronts: Fronts,
    /// Those that each front eliminates first a node of, and which of its nodes their corners are.
    cells: Vec<Vec<(u32, [u32; 4])>>,
    unknowns: usize,
    x: Vec<f32>,
}

impl Plane {
    /// `unknowns` of each node, along x, y and z in this order. `None` for more than one layer, or if the memory is not
    /// enough.
    pub fn new(layout: &Layout, unknowns: usize, used: impl Fn(usize) -> bool) -> Option<Self> {
        let [nx, ny, nz] = layout.cells;
        if nz != 1 {
            return None;
        }
        let nodes = [nx + 1, ny + 1];
        let count = nodes[0] * nodes[1];
        let all = || (0..nx * ny).filter(|cell| used(*cell));
        let mut of_part = try_vec(false, count).ok()?;
        for node in all().flat_map(|cell| corners(nodes[0], cell)) {
            of_part[node] = true;
        }
        let mut cutter = Cutter {
            nodes,
            used: &of_part,
            parts: vec![],
        };
        cutter.cut(0..nodes[0], 0..nodes[1]);
        let fronts = Fronts::new(count, unknowns, &cutter.parts)?;
        let mut cells = vec![vec![]; fronts.count()];
        for cell in all() {
            let (front, at) = fronts.find(corners(nodes[0], cell));
            cells[front].push((cell as u32, at));
        }
        Some(Self {
            layout: layout.clone(),
            fronts,
            cells,
            unknowns,
            x: vec![0.0; unknowns * count],
        })
    }

    /// As [`Fronts::factorize`]. `matrix` fills in that of the four edges along z of a cell, row by row with the unknowns
    /// of an edge side by side, or returns false to give up.
    pub fn factorize(
        &mut self,
        cx: &Context<'_>,
        matrix: &(dyn Fn(usize, &mut [f64]) -> bool + Sync),
    ) -> Result<bool, JobError> {
        let (cells, d) = (&self.cells, self.unknowns);
        self.fronts.factorize(cx, &|front, a| {
            let n = a.len().isqrt();
            let mut of_cell = [0.0; 144];
            let of_cell = &mut of_cell[..16 * d * d];
            for (cell, at) in &cells[front] {
                if !matrix(*cell as usize, of_cell) {
                    return false;
                }
                for (row, from) in of_cell.chunks_exact(4 * d).enumerate() {
                    let to = &mut a[(d * at[row / d] as usize + row % d) * n..][..n];
                    for (at_column, from) in at.iter().zip(from.chunks_exact(d)) {
                        let to = &mut to[d * *at_column as usize..][..d];
                        to.iter_mut().zip(from).for_each(|(to, x)| *to += *x as f32);
                    }
                }
            }
            true
        })
    }

    /// Gives the nodes of both planes their mean value.
    pub fn level(&self, values: &mut [f64]) {
        for j in 0..=self.layout.cells[1] {
            for i in 0..=self.layout.cells[0] {
                let [low, high] = [0, 1].map(|k| self.layout.node(i, j, k));
                if low == NOWHERE {
                    continue;
                }
                let mean = 0.5 * (values[low] + values[high]);
                (values[low], values[high]) = (mean, mean);
            }
        }
    }

    /// `b` and `x` have at most the unknowns of a node, in the padded numbering; `x` is 0 for any more.
    pub fn solve<const N: usize>(&mut self, pool: &Pool, b: [&[f32]; N], x: [&mut [f32]; N]) {
        let Self {
            layout,
            fronts,
            x: both,
            ..
        } = self;
        for ([low, high], at) in nodes(layout, fronts) {
            for (c, (to, b)) in both[at].iter_mut().zip(b).enumerate() {
                *to = b[low] + sign(c, 4) as f32 * b[high];
            }
        }
        fronts.solve(pool, both);
        for (c, x) in x.into_iter().enumerate() {
            x.fill(0.0);
            for ([low, high], at) in nodes(layout, fronts) {
                if let Some(value) = both[at].get(c) {
                    (x[low], x[high]) = (*value, sign(c, 4) as f32 * value);
                }
            }
        }
    }
}

/// The places of those with a cell in both planes, and of their unknowns
fn nodes(layout: &Layout, fronts: &Fronts) -> impl Iterator<Item = ([usize; 2], Range<usize>)> {
    let columns = layout.cells[0] + 1;
    (0..columns * (layout.cells[1] + 1)).filter_map(move |node| {
        let both = [0, 1].map(|k| layout.node(node % columns, node / columns, k));
        Some((both, fronts.place(node)?))
    })
}

/// For both planes of nodes, by node and component
type OnPlanes<T> = [Vec<[T; 3]>; 2];

/// What is fixed, and the springs
fn on_planes(layout: &Layout, held: &Held<f64>) -> (OnPlanes<bool>, OnPlanes<f64>) {
    let nx = layout.cells[0] + 1;
    let nodes = nx * (layout.cells[1] + 1);
    let mut fixed = [vec![[false; 3]; nodes], vec![[false; 3]; nodes]];
    let mut springs = [vec![[0.0; 3]; nodes], vec![[0.0; 3]; nodes]];
    // Nodes without a place are on neither plane, and alike.
    let at = |place: u32| {
        let [i, j, k] = layout.position(place as usize);
        (k, i + nx * j)
    };
    for c in 0..3 {
        for place in &held.fixed[c] {
            let (k, node) = at(*place);
            fixed[k][node][c] = true;
        }
        for (place, stiffness) in &held.springs[c] {
            let (k, node) = at(*place);
            springs[k][node][c] = *stiffness;
        }
    }
    (fixed, springs)
}

fn fixed_unknowns([low, _]: &OnPlanes<bool>, unknowns: usize) -> Vec<bool> {
    low.iter().flat_map(|held| &held[..unknowns]).copied().collect()
}

fn springs_of_cells([low, high]: &OnPlanes<f64>, around: &[f64], unknowns: usize) -> Vec<f64> {
    low.iter()
        .zip(high)
        .zip(around)
        .flat_map(|((a, b), around)| (0..unknowns).map(move |c| (a[c] + b[c]) / f64::max(*around, 1.0)))
        .collect()
}

/// K of such a layer.
pub struct Sheet {
    plane: Plane,
    /// The matrices of the Gauss points of the lower half of a cell and of those above them, for stiffness 1.
    shares: [Vec<f64>; 4],
    /// How many cells use each node of a plane
    around: Vec<f64>,
    /// By unknown
    fixed: Vec<bool>,
    /// By unknown: what each cell around it has of the springs at a node.
    springs: Vec<f64>,
    /// The cells that have some of the faces, in order, and which.
    faces: Vec<(u32, u32)>,
    solution: Field<f32>,
}

impl Sheet {
    /// `None` where the planes are not held alike, and as for [`Plane::new`].
    pub fn new(layout: &Layout, size: [f64; 3], poisson: f64, held: &Held<f64>, inside: &[f32]) -> Option<Self> {
        if layout.cells[2] != 1 {
            return None;
        }
        let nx = layout.cells[0] + 1;
        let cells = layout.cells[0] * layout.cells[1];
        let used = |cell: usize| {
            let (i, j) = (cell % (nx - 1), cell / (nx - 1));
            let has_part = |at: Beam| inside.is_empty() || (0..8).any(|q| inside[at.eighth + q * at.row] > 0.0);
            layout.beam(i, j, 0).is_some_and(has_part)
        };
        let mut around = vec![0.0; nx * (layout.cells[1] + 1)];
        for node in (0..cells).filter(|cell| used(*cell)).flat_map(|cell| corners(nx, cell)) {
            around[node] += 1.0;
        }
        let (fixed, springs) = on_planes(layout, held);
        let same = |(a, b): (&f64, &f64)| (a - b).abs() <= SAME * (a + b);
        let [low, high] = springs.each_ref().map(|springs| springs.as_flattened());
        if fixed[0] != fixed[1] || !low.iter().zip(high).all(same) {
            return None;
        }
        // Where nothing moves along z, two unknowns do.
        let flat = around
            .iter()
            .zip(&fixed[0])
            .all(|(around, held)| *around == 0.0 || held[2]);
        let d = if flat { 2 } else { 3 };
        let stiffness = cell_matrices(size, poisson);
        let mut faces: Vec<_> = held
            .faces
            .iter()
            .enumerate()
            .map(|(f, face)| (number(layout.cells, face.cell) as u32, f as u32))
            .collect();
        faces.sort_unstable();
        Some(Self {
            plane: Plane::new(layout, d, used)?,
            shares: std::array::from_fn(|q| {
                let mut share = vec![0.0; 16 * d * d];
                for a in (0..24).filter(|a| a % 3 < d) {
                    for b in (0..24).filter(|b| b % 3 < d) {
                        let ((corner, r), (other, c)) = ((a / 3, a % 3), (b / 3, b % 3));
                        let to = &mut share[(d * (corner & 3) + r) * 4 * d + d * (other & 3) + c];
                        *to += sign(r, corner) * sign(c, other) * (stiffness[q][a][b] + stiffness[q + 4][a][b]) / 2.0;
                    }
                }
                share
            }),
            fixed: fixed_unknowns(&fixed, d),
            springs: springs_of_cells(&springs, &around, d),
            around,
            faces,
            solution: field(0.0, layout.len).ok()?,
        })
    }

    /// For other loads, under which mirror planes hold something else, the same on both planes of nodes. Takes effect with the
    /// next [`Sheet::update`].
    pub fn hold(&mut self, held: &Held<f64>) {
        let (fixed, springs) = on_planes(&self.plane.layout, held);
        self.fixed = fixed_unknowns(&fixed, self.plane.unknowns);
        self.springs = springs_of_cells(&springs, &self.around, self.plane.unknowns);
    }

    /// Returns whether [`Sheet::solve`] can be used: not where the planes differ in density, share or springs.
    pub fn update(
        &mut self,
        cx: &Context<'_>,
        material: &Elasticity<f64x4>,
        density: &Density<f64>,
        faces: &[Face<f64>],
    ) -> Result<bool, JobError> {
        let Self {
            plane,
            shares,
            fixed,
            springs,
            faces: order,
            ..
        } = self;
        let (layout, d) = (plane.layout.clone(), plane.unknowns);
        let nx = layout.cells[0] + 1;
        plane.factorize(cx, &|cell, matrix| {
            let (i, j) = (cell % (nx - 1), cell / (nx - 1));
            let Some(at) = layout.beam(i - i % 4, j, 0) else {
                return false;
            };
            let e = material.stiffness(&layout, density, &at).map(|e| e[i % 4]);
            let mean: [f64; 4] = std::array::from_fn(|q| e[q] + e[q + 4]);
            let mut same = (0..4).all(|q| (e[q] - e[q + 4]).abs() <= SAME * mean[q]);
            for (n, to) in matrix.iter_mut().enumerate() {
                *to = (0..4).map(|q| mean[q] * shares[q][n]).sum();
            }
            let first = order.partition_point(|(c, _)| (*c as usize) < cell);
            let here = order[first..].iter().take_while(|(c, _)| *c as usize == cell);
            for c in 0..if first < order.len() { d } else { 0 } {
                // How the forces on both planes follow from the same movement of both, and from the opposite one
                let (mut with, mut against) = ([[0.0; 4]; 4], [[0.0; 4]; 4]);
                for face in here.clone().map(|(_, f)| &faces[*f as usize]) {
                    for (a, row) in face.shape.iter().enumerate() {
                        for (b, share) in row.iter().enumerate() {
                            let force = face.stiffness[c] * share * sign(c, a) * sign(c, b);
                            with[a & 3][b & 3] += force;
                            against[a & 3][b & 3] += if b < 4 { force } else { -force };
                        }
                    }
                }
                let most = (0..4).map(|a| with[a][a]).fold(0.0, f64::max);
                same &= against.as_flattened().iter().all(|x| x.abs() <= NEARLY_SAME * most);
                for (a, row) in with.iter().enumerate() {
                    for (b, x) in row.iter().enumerate() {
                        matrix[(d * a + c) * 4 * d + d * b + c] += x;
                    }
                }
            }
            for (corner, node) in corners(nx, cell).into_iter().enumerate() {
                for c in 0..d {
                    let (at, unknown) = (d * corner + c, d * node + c);
                    matrix[at * (4 * d + 1)] += springs[unknown];
                    if fixed[unknown] {
                        for other in 0..4 * d {
                            matrix[at * 4 * d + other] = 0.0;
                            matrix[other * 4 * d + at] = 0.0;
                        }
                        matrix[at * (4 * d + 1)] = 1.0;
                    }
                }
            }
            same
        })
    }

    /// Whether a load moves both planes alike.
    pub fn carries(&self, load: &Field<f64>) -> bool {
        let layout = &self.plane.layout;
        let largest = load.iter().flatten().fold(0.0, |most: f64, f| most.max(f.abs()));
        load.iter().enumerate().all(|(c, load)| {
            let near = largest * if c == 2 { SAME } else { NEARLY_SAME };
            (0..=layout.cells[1]).all(|j| {
                (0..=layout.cells[0]).all(|i| {
                    let [low, high] = [0, 1].map(|k| load[layout.node(i, j, k)]);
                    (low - sign(c, 4) * high).abs() <= near
                })
            })
        })
    }

    pub fn solve(&mut self, pool: &Pool, b: &Field<f32>) -> &Field<f32> {
        self.plane.solve(pool, slices(b), slices_mut(&mut self.solution));
        &self.solution
    }
}
