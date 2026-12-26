use super::carries;
use super::clip::Polygon;
use super::groups::{around, distance};
use super::shape::{Shape, in_grid};
use crate::scan::bad;
use crate::vector::{Vec3, add, cross, length, scale, sub};
use topo_core::discretization::{Grid, number};
use topo_core::job::{Context, JobError};

pub type Cell = [usize; 3];

/// Twelve places in a triangle as shares of its corners, each with its share of the area, exact up to the sixth degree
/// (Dunavant 1985): that of the product of two shape functions. So a load or spring does not depend on how the triangles
/// divide a face.
const PLACES: [([f64; 3], f64); 12] = {
    let [far, near] = [
        [0.501_426_509_658_179, 0.249_286_745_170_910],
        [0.873_821_971_016_996, 0.063_089_014_491_502],
    ];
    let [a, b, c] = [0.636_502_499_121_399, 0.310_352_451_033_784, 0.053_145_049_844_817];
    let [inner, outer, rest] = [0.116_786_275_726_379, 0.050_844_906_370_207, 0.082_851_075_618_374];
    [
        ([far[0], far[1], far[1]], inner),
        ([far[1], far[0], far[1]], inner),
        ([far[1], far[1], far[0]], inner),
        ([near[0], near[1], near[1]], outer),
        ([near[1], near[0], near[1]], outer),
        ([near[1], near[1], near[0]], outer),
        ([a, b, c], rest),
        ([b, c, a], rest),
        ([c, a, b], rest),
        ([a, c, b], rest),
        ([c, b, a], rest),
        ([b, a, c], rest),
    ]
};

/// Cuts triangles at the borders of cells.
///
/// Every piece belongs to a cell in the part, so all nodes of that cell have an equation. A piece in a cell with less
/// than a sliver of the part goes to the nearest cell that has more, whose shape functions go on beyond it: sum and
/// moment stay exact.
pub struct Spread<'a> {
    shape: &'a Shape,
    pub grid: &'a Grid,
    pub inside: &'a [[f32; 8]],
    cx: &'a Context<'a>,
}

impl<'a> Spread<'a> {
    pub fn new(shape: &'a Shape, grid: &'a Grid, inside: &'a [[f32; 8]], cx: &'a Context<'a>) -> Self {
        Self {
            shape,
            grid,
            inside,
            cx,
        }
    }

    pub fn corners(&self, triangles: &[u32]) -> impl Iterator<Item = [Vec3; 3]> + Clone {
        triangles.iter().map(|t| self.shape.triangles[*t as usize])
    }

    /// Calls `visit` with places on the triangles: the cell, the shape functions of its corners there, and the area the
    /// place stands for. `carrier` may name another cell for the piece around a point.
    pub fn over(
        &self,
        triangles: impl Iterator<Item = [Vec3; 3]>,
        place: &str,
        carrier: &dyn Fn(Cell, Vec3) -> Result<Cell, JobError>,
        visit: &mut dyn FnMut(Cell, [f64; 8], f64) -> Result<(), JobError>,
    ) -> Result<(), JobError> {
        let Grid { cells, size, .. } = *self.grid;
        for (n, corners) in triangles.enumerate() {
            if n % 256 == 0 {
                self.cx.check_cancelled()?;
            }
            let corners = in_grid(self.grid, corners);
            let area = |[a, b, c]: [Vec3; 3]| {
                let [ab, ac] = [sub(b, a), sub(c, a)].map(|v| [0, 1, 2].map(|d| v[d] * size[d]));
                0.5 * length(cross(ab, ac))
            };
            if area(corners) == 0.0 {
                continue;
            }
            let mut pieces = 0;
            Polygon::new(&corners).cells(cells, |_, part| {
                if pieces % 1024 == 0 {
                    self.cx.check_cancelled()?;
                }
                pieces += 1;
                for piece in part.triangles() {
                    let area = area(piece);
                    if area == 0.0 {
                        continue;
                    }
                    let [a, b, c] = piece;
                    let center = scale(add(add(a, b), c), 1.0 / 3.0);
                    let Some(cell) = self.home(center) else {
                        return bad(format!(
                            "{place} lies where the part is too thin for cells of this size"
                        ));
                    };
                    let cell = carrier(cell, center)?;
                    for ([u, v, w], share) in PLACES {
                        let p = add(add(scale(a, u), scale(b, v)), scale(c, w));
                        let at = [0, 1, 2].map(|d| p[d] - cell[d] as f64);
                        let shape = std::array::from_fn(|corner| {
                            (0..3)
                                .map(|d| if corner >> d & 1 == 1 { at[d] } else { 1.0 - at[d] })
                                .product()
                        });
                        visit(cell, shape, area * share)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The cell at `p`, or the nearest one around it, that has more than a sliver of the part.
    fn home(&self, p: Vec3) -> Option<Cell> {
        let count = self.grid.cells;
        let used = |cell: &Cell| carries(&self.inside[number(count, *cell)]);
        let at = [0, 1, 2].map(|d| (p[d].floor() as usize).min(count[d] - 1));
        if used(&at) {
            return Some(at);
        }
        around(at, count)
            .filter(used)
            .map(|cell| (distance(cell, p), cell))
            .reduce(|a, b| if b.0 < a.0 { b } else { a })
            .map(|(_, cell)| cell)
    }
}
