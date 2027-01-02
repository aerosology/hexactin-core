//! What the stress in a finished part does to it while it bends, cell by cell: a strut under pressure is pushed further aside the farther it has
//! moved. Where that is as strong as its stiffness, it buckles.
//!
//! Written from publications:
//! - the matrix of the stress: R. D. Cook et al., "Concepts and Applications of Finite Element Analysis", 4th ed., Wiley 2002, chapter 18
//! - displacements within a cell that let it bend: R. L. Taylor, P. J. Beresford, E. L. Wilson, "A non-conforming element for stress analysis",
//!   Int. J. Numer. Methods Eng. 10 (1976), 1211-1219

use super::elasticity::{GAUSS, slopes};
use crate::discretization::{Grid, number, place};
use crate::job::{JobError, room_for, try_vec};
use crate::mesh::Groups;
use crate::pool::{Parts, Pool};
use crate::problem::Material;
use crate::symmetry::{Loads, Mirrored};
use crate::vector::change_by;

/// Of a cell with a smaller share of material nothing is counted.
const SLIVER: f64 = 0.01;
/// A part does not buckle any more where its mean strain would have to be a third.
const CRUSHED: f64 = 3.0;
/// From this share on a cell counts as full.
const WHOLE: f64 = 0.99;
/// Entries of a symmetric matrix with a row for each corner
const PAIRS: usize = 36;
/// Movements within a cell, 1 - ξ², 1 - η² and 1 - ζ² along each axis, with which it can bend
const WITHIN: usize = 9;
/// Along the axes, and across them
const WAYS: [[isize; 3]; 13] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
    [1, -1, 0],
    [1, 0, 1],
    [1, 0, -1],
    [0, 1, 1],
    [0, 1, -1],
    [1, 1, 1],
    [1, 1, -1],
    [1, -1, 1],
    [-1, 1, 1],
];

/// Where the density ends in the part: the share of each eighth of each cell of a grid
pub type Filled<'a> = &'a [[f64; 8]];

/// For movements with three values for each node at a cell with material
pub struct StressForces {
    /// The numbers of these cells in the grid
    cells: Vec<u32>,
    /// By the numbers of the nodes at them
    corners: Vec<[u32; 8]>,
    shares: Vec<[f32; 8]>,
    matrices: Vec<[f32; PAIRS]>,
    gradients: [[[f64; 3]; 8]; 8],
    /// Of a full cell
    rows: [[f64; 24]; WITHIN],
    groups: Groups,
    nodes: usize,
    /// No value below this is of interest.
    pub least: f64,
}

/// The cells with material, and the nodes at them by their numbers in the grid, in rising order
pub fn with_material(grid: &Grid, filled: Filled<'_>) -> Result<(Vec<u32>, Vec<u32>), JobError> {
    let mut at = try_vec(false, grid.node_count())?;
    let mut cells = room_for(filled.len())?;
    for (cell, eighths) in filled.iter().enumerate() {
        if eighths.iter().sum::<f64>() > 8.0 * SLIVER {
            cells.push(cell as u32);
            super::corners(grid.cells, cell)
                .into_iter()
                .for_each(|node| at[node] = true);
        }
    }
    let mut nodes = room_for(at.iter().filter(|at| **at).count())?;
    nodes.extend((0u32..).zip(&at).filter(|(_, at)| **at).map(|(node, _)| node));
    Ok((cells, nodes))
}

/// Derivatives (xx, xy, …) of the movement of a cell with these corners
fn derive(gradient: &[[f64; 3]; 8], own: &[[f64; 3]; 8]) -> [[f64; 3]; 3] {
    let mut d = [[0.0; 3]; 3];
    for (g, u) in gradient.iter().zip(own) {
        for (d, u) in d.iter_mut().zip(u) {
            d.iter_mut().zip(g).for_each(|(d, g)| *d += u * g);
        }
    }
    d
}

/// xx, yy, zz, xy, yz, zx, of which the last three count twice in the energy
fn strain([[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]]: [[f64; 3]; 3]) -> [f64; 6] {
    [xx, yy, zz, (xy + yx) / 2.0, (yz + zy) / 2.0, (zx + xz) / 2.0]
}

fn lame(material: Material) -> (f64, f64) {
    let Material { young, poisson } = material;
    (
        young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
        material.shear(),
    )
}

impl StressForces {
    /// `cells` and the number of each node of the grid among those at them: as from [`with_material`]. `moved`: three values for each node of the
    /// grid under the load.
    pub fn new(
        pool: &Pool,
        grid: &Grid,
        material: Material,
        filled: Filled<'_>,
        moved: &[f64],
        cells: Vec<u32>,
        (own, nodes): (&dyn Fn(usize) -> u32, usize),
    ) -> Result<Self, JobError> {
        let gradients: [_; 8] = std::array::from_fn(|q| slopes(grid.size, q));
        let weight = grid.size.iter().product::<f64>() / 8.0;
        let (lambda, mu) = lame(material);
        let (mut corners, mut shares) = (room_for(cells.len())?, room_for(cells.len())?);
        for cell in &cells {
            corners.push(super::corners(grid.cells, *cell as usize).map(own));
            shares.push(filled[*cell as usize].map(|share| share as f32));
        }
        let moved = moved.as_chunks::<3>().0;
        let mut matrices = try_vec([0.0f32; PAIRS], cells.len())?;
        let sums = change_by(pool, 256, 1, [&mut matrices], |piece, [to]| {
            let (mut squares, mut whole) = (0.0, 0.0);
            for (cell, to) in cells[piece].iter().zip(to) {
                let u = super::corners(grid.cells, *cell as usize).map(|node| moved[node]);
                let mut matrix = [0.0; PAIRS];
                for (gradient, share) in gradients.iter().zip(&filled[*cell as usize]) {
                    let share = weight * share;
                    let e = strain(derive(gradient, &u));
                    squares += share * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                    squares += 2.0 * share * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]);
                    whole += share;
                    let all = lambda * (e[0] + e[1] + e[2]);
                    let [sx, sy, sz] = [0, 1, 2].map(|c| all + 2.0 * mu * e[c]);
                    let [xy, yz, zx] = [3, 4, 5].map(|c| 2.0 * mu * e[c]);
                    let mut entries = matrix.iter_mut();
                    for (a, g) in gradient.iter().enumerate() {
                        // Pressure is negative, and pushes aside.
                        let f = [
                            -share * (sx * g[0] + xy * g[1] + zx * g[2]),
                            -share * (xy * g[0] + sy * g[1] + yz * g[2]),
                            -share * (zx * g[0] + yz * g[1] + sz * g[2]),
                        ];
                        for (g, to) in gradient[..=a].iter().zip(&mut entries) {
                            *to += f[0] * g[0] + f[1] * g[1] + f[2] * g[2];
                        }
                    }
                }
                *to = matrix.map(|x| x as f32);
            }
            [squares, whole]
        });
        let [squares, whole] = [0, 1].map(|n| sums.iter().map(|sum| sum[n]).sum::<f64>());
        Ok(Self {
            groups: Groups::new(cells.len(), nodes, |cell| &corners[cell])?,
            rows: excess_rows(&gradients, grid.size, material),
            least: if whole > 0.0 {
                CRUSHED * (squares / whole).sqrt()
            } else {
                0.0
            },
            cells,
            corners,
            shares,
            matrices,
            gradients,
            nodes,
        })
    }

    /// For each cell what it makes of the movement of its corners, added up at the nodes
    fn added<const N: usize>(
        &self,
        pool: &Pool,
        u: &[f64],
        of_cell: impl Fn(usize, [[f64; 3]; 8]) -> [[f64; N]; 8] + Sync,
    ) -> Result<Vec<[f64; N]>, JobError> {
        let u = u.as_chunks::<3>().0;
        assert!(u.len() == self.nodes);
        let mut sum = try_vec([0.0; N], self.nodes)?;
        let to = Parts::new(&mut sum);
        self.groups.run(pool, &|cells| {
            for cell in cells {
                let corners = &self.corners[cell];
                let own = of_cell(cell, corners.map(|node| u[node as usize]));
                for (node, own) in corners.iter().zip(own) {
                    // SAFETY: nobody else touches the nodes of these cells meanwhile, and each is below their number.
                    let to = unsafe { &mut to.part(*node as usize, 1)[0] };
                    to.iter_mut().zip(own).for_each(|(to, x)| *to += x);
                }
            }
        });
        Ok(sum)
    }

    /// The forces of the stress under the load on the part, moved by `u`
    pub fn on(&self, pool: &Pool, u: &[f64]) -> Result<Vec<f64>, JobError> {
        let of_cell = |cell: usize, own: [[f64; 3]; 8]| {
            let mut to = [[0.0; 3]; 8];
            let mut entries = self.matrices[cell].iter().map(|g| f64::from(*g));
            for a in 0..8 {
                for (b, g) in (0..=a).zip(&mut entries) {
                    for c in 0..3 {
                        to[a][c] += g * own[b][c];
                        if a != b {
                            to[b][c] += g * own[a][c];
                        }
                    }
                }
            }
            to
        };
        Ok(self.added(pool, u, of_cell)?.into_flattened())
    }

    /// The forces that the cells need too much when moved by `u`: their sides stay straight, so they are too stiff to bend, the more the fewer lie
    /// across a strut. It is what movements within the cells would take away. Of a cell that is partly filled only the share that all of it has
    /// counts: a thin layer in a cell bends stiffly enough only by this fault.
    pub fn excess_on(&self, pool: &Pool, u: &[f64]) -> Result<Vec<f64>, JobError> {
        let of_cell = |cell: usize, own: [[f64; 3]; 8]| {
            let share = f64::from(self.shares[cell].into_iter().fold(1.0f32, f32::min));
            let mut to = [[0.0; 3]; 8];
            if share > 0.0 {
                for row in &self.rows {
                    let x: f64 = row.iter().zip(own.as_flattened()).map(|(a, b)| a * b).sum();
                    let to = to.as_flattened_mut().iter_mut().zip(row);
                    to.for_each(|(to, a)| *to += share * x * a);
                }
            }
            to
        };
        Ok(self.added(pool, u, of_cell)?.into_flattened())
    }

    /// How much the material is deformed at each of the nodes when moved by `u`: the strain after von Mises, of the mean over the eighths of cells
    /// around it. A strut that buckles gives way where this is largest, not where it moves most. `beyond`: how the part goes on at a node as the
    /// image of what is before it.
    pub fn strain_at(&self, pool: &Pool, u: &[f64], beyond: impl Fn(usize) -> Mirrored) -> Result<Vec<f32>, JobError> {
        let of_cell = |cell: usize, own: [[f64; 3]; 8]| {
            std::array::from_fn(|q| {
                let share = f64::from(self.shares[cell][q]);
                let e = strain(derive(&self.gradients[q], &own));
                std::array::from_fn(|n| if n < 6 { share * e[n] } else { share })
            })
        };
        let sums: Vec<[f64; 7]> = self.added(pool, u, of_cell)?;
        let mut strains = room_for(sums.len())?;
        strains.extend(sums.into_iter().enumerate().map(|(node, [mut e @ .., whole])| {
            let beyond = beyond(node);
            for (e, axes) in e.iter_mut().zip([[0, 0], [1, 1], [2, 2], [0, 1], [1, 2], [2, 0]]) {
                // Both sides together
                let cancels = |d: usize| {
                    beyond[d].is_some_and(|like| ((axes[0] == d) != (axes[1] == d)) == (like == Loads::Kept))
                };
                if (0..3).any(cancels) {
                    *e = 0.0;
                }
            }
            let [xx, yy, zz, xy, yz, zx] = e;
            let apart = ((xx - yy).powi(2) + (yy - zz).powi(2) + (zz - xx).powi(2)) / 2.0;
            let squares = apart + 3.0 * (xy * xy + yz * yz + zx * zx);
            if whole > 0.0 {
                (2.0 / 3.0 * squares.sqrt() / whole) as f32
            } else {
                0.0
            }
        }));
        Ok(strains)
    }

    /// How many cells thick the part is where the stress works most on the movement `u`, that is where it buckles: the mean over these places.
    /// `None` where it ends on borders between cells, which are then exact. Beyond the end of the axes that are `halved` is the image.
    pub fn thickness_at(
        &self,
        pool: &Pool,
        count: [usize; 3],
        u: &[f64],
        halved: [bool; 3],
    ) -> Result<Option<f64>, JobError> {
        let (forces, u) = (&self.matrices, u.as_chunks::<3>().0);
        let mut work = try_vec(0.0, self.cells.len())?;
        change_by(pool, 256, 1, [&mut work], |piece, [to]| {
            for (cell, to) in piece.zip(to) {
                let own = self.corners[cell].map(|node| u[node as usize]);
                let mut entries = forces[cell].iter().map(|g| f64::from(*g));
                for a in 0..8 {
                    for (b, g) in (0..=a).zip(&mut entries) {
                        let times: f64 = own[a].iter().zip(own[b]).map(|(x, y)| x * y).sum();
                        *to += if a == b { g * times } else { 2.0 * g * times };
                    }
                }
            }
        });
        let most = work.iter().copied().fold(0.0, f64::max);
        if most == 0.0 {
            return Ok(None);
        }
        let mut share = try_vec(0.0f32, count.iter().product())?;
        for (cell, eighths) in self.cells.iter().zip(&self.shares) {
            share[*cell as usize] = eighths.iter().sum::<f32>() / 8.0;
        }
        let share_at = |at: [isize; 3]| {
            let mut there = [0; 3];
            for d in 0..3 {
                let n = count[d] as isize;
                there[d] = match at[d] {
                    i if (0..n).contains(&i) => i as usize,
                    i if halved[d] && (n..2 * n).contains(&i) => (2 * n - 1 - i) as usize,
                    _ => return 0.0,
                };
            }
            f64::from(share[number(count, there)])
        };
        let (mut sum, mut all, mut cut) = (0.0, 0.0, 0.0);
        for (cell, weight) in self.cells.iter().zip(&work).filter(|(_, work)| **work >= 0.1 * most) {
            let at = place(count, *cell as usize).map(|i| i as isize);
            let (mut thinnest, mut is_cut) = (f64::INFINITY, false);
            for way in WAYS.iter().filter(|way| count[2] > 1 || way[2] == 0) {
                let (mut through, mut whole) = (share_at(at), true);
                for side in [1, -1] {
                    let mut last = share_at(at);
                    for n in 1.. {
                        let next = share_at([0, 1, 2].map(|d| at[d] + side * n * way[d]));
                        if next == 0.0 {
                            break;
                        }
                        through += next;
                        last = next;
                    }
                    whole &= last > WHOLE;
                }
                let thick = through * (way.iter().map(|x| x * x).sum::<isize>() as f64).sqrt();
                if thick < thinnest {
                    (thinnest, is_cut) = (thick, !whole);
                }
            }
            sum += weight * thinnest;
            all += weight;
            cut += if is_cut { *weight } else { 0.0 };
        }
        Ok((cut > 0.1 * all).then_some(sum / all))
    }
}

/// For a full cell nine rows for its 24 displacements, whose squares add up to the energy (twice) it has too much
fn excess_rows(gradients: &[[[f64; 3]; 8]; 8], size: [f64; 3], material: Material) -> [[f64; 24]; WITHIN] {
    let (lambda, mu) = lame(material);
    let weight = size.iter().product::<f64>() / 8.0;
    // Of 1 - ξ² and so on at each Gauss point, along its axis
    let slope = |q: usize, d: usize| 4.0 * GAUSS / size[d] * if q >> d & 1 == 0 { 1.0 } else { -1.0 };
    let same = |a: usize, b: usize| f64::from(u8::from(a == b));
    // Row and column are a function and the axis it moves along.
    let mut lower = [[0.0; WITHIN]; WITHIN];
    for (row, entries) in lower.iter_mut().enumerate() {
        for (column, to) in entries.iter_mut().enumerate() {
            let ((m, a), (n, b)) = ((row / 3, row % 3), (column / 3, column % 3));
            let product: f64 = (0..8).map(|q| weight * slope(q, m) * slope(q, n)).sum();
            // λ ∂a ∂b + μ (∂b ∂a + δab ∂·∂), where the function m has a derivative along m only
            let entry = lambda * same(a, m) * same(b, n) + mu * (same(b, m) * same(a, n) + same(a, b) * same(m, n));
            *to = entry * product;
        }
    }
    // L Lᵀ in its place, after Cholesky
    for i in 0..WITHIN {
        for j in 0..=i {
            let left = lower[i][j] - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            lower[i][j] = if i == j { left.sqrt() } else { left / lower[j][j] };
        }
    }
    let mut rows = [[0.0; 24]; WITHIN];
    for k in 0..24 {
        let (corner, c) = (k / 3, k % 3);
        let mut found = [0.0; WITHIN];
        for row in 0..WITHIN {
            let (m, a) = (row / 3, row % 3);
            let of = |q: usize| {
                let g = gradients[q][corner];
                let across = same(c, a) * g[m] + same(c, m) * g[a];
                weight * (lambda * same(a, m) * g[c] + mu * across) * slope(q, m)
            };
            let left = (0..8).map(of).sum::<f64>() - (0..row).map(|n| lower[row][n] * found[n]).sum::<f64>();
            found[row] = left / lower[row][row];
            rows[row][k] = found[row];
        }
    }
    rows
}
