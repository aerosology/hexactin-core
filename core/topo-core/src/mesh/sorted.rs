//! The mesh as the solver keeps it: checked, without a unit, and with neighbors in space close in memory.

use super::cells::{Shapes, by_kind};
use crate::discretization::{CellKind, Mesh};
use crate::job::{JobError, try_vec};

/// A cell whose volume is a smaller share of the box spanned by its edges counts as flat.
const FLAT: f64 = 1e-10;
pub const NONE: u32 = u32::MAX;

pub struct Sorted {
    /// From the middle of the part, in units of [`Sorted::length`].
    pub points: Vec<[f64; 3]>,
    pub length: f64,
    pub kinds: Vec<CellKind>,
    /// Where the nodes of each cell start in `corners`, and at the end their number.
    pub first: Vec<u32>,
    pub corners: Vec<u32>,
    /// The number in the file of each node and cell here.
    pub node: Vec<u32>,
    pub cell: Vec<u32>,
    /// The place here of each node of the file; [`NONE`] for one without a cell, which has no equation.
    pub place: Vec<u32>,
}

/// The place on a curve through all of space that rarely jumps (Morton 1966), for coordinates from 0 to 1.
fn along_curve(x: [f64; 3]) -> u64 {
    const BITS: u32 = 21;
    let steps = x.map(|x| (x * f64::from((1 << BITS) - 1)) as u64);
    (0..3 * BITS).fold(0, |all, b| all | (steps[b as usize % 3] >> (b / 3) & 1) << b)
}

/// The numbers from 0 on, in the order of their keys.
fn order(keys: Vec<u64>) -> Vec<u32> {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.sort_by_key(|&i| keys[i as usize]);
    order
}

/// Where the nodes of each cell start, and at the end their number. Refuses lists that do not fit together.
fn starts(mesh: &Mesh) -> Result<Vec<u32>, JobError> {
    let bad = |what: String| Err(JobError::BadInput(what));
    if mesh.kinds.is_empty() {
        return bad("the mesh has no cells".into());
    }
    let count: usize = mesh.kinds.iter().map(|k| k.nodes()).sum();
    if count != mesh.nodes.len() {
        return bad(format!("{} nodes for the cells, {count} needed", mesh.nodes.len()));
    }
    if u32::try_from(count).is_err() || u32::try_from(3 * mesh.points.len()).is_err() {
        return bad("the mesh has too many cells".into());
    }
    if let Some(node) = mesh.nodes.iter().find(|n| **n as usize >= mesh.points.len()) {
        return bad(format!(
            "a cell has the node {node}, but there are only {}",
            mesh.points.len()
        ));
    }
    let mut first = try_vec(0, mesh.kinds.len() + 1)?;
    for (cell, kind) in mesh.kinds.iter().enumerate() {
        first[cell + 1] = first[cell] + kind.nodes() as u32;
    }
    Ok(first)
}

/// Whether each node belongs to a cell.
pub fn used(mesh: &Mesh) -> Result<Vec<bool>, JobError> {
    starts(mesh)?;
    let mut used = try_vec(false, mesh.points.len())?;
    mesh.nodes.iter().for_each(|n| used[*n as usize] = true);
    Ok(used)
}

impl Sorted {
    pub fn new(mesh: &Mesh, shapes: &Shapes) -> Result<Self, JobError> {
        let bad = |what: String| Err(JobError::BadInput(what));
        let starts = starts(mesh)?;
        let used = used(mesh)?;
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for (x, _) in mesh.points.iter().zip(&used).filter(|(_, used)| **used) {
            if !x.iter().all(|x| x.is_finite()) {
                return bad("the position of a node is not a number".into());
            }
            for d in 0..3 {
                low[d] = low[d].min(x[d]);
                high[d] = high[d].max(x[d]);
            }
        }
        let length = (0..3).map(|d| high[d] - low[d]).fold(0.0, f64::max);
        if !(length > 0.0 && length.is_finite()) {
            return bad("the mesh has no size".into());
        }
        let from_corner = |x: [f64; 3]| std::array::from_fn(|d| (x[d] - low[d]) / length);

        let mut node: Vec<u32> = (0..mesh.points.len() as u32).filter(|n| used[*n as usize]).collect();
        let sorted = order(
            node.iter()
                .map(|n| along_curve(from_corner(mesh.points[*n as usize])))
                .collect(),
        );
        node = sorted.iter().map(|i| node[*i as usize]).collect();
        let mut place = try_vec(NONE, mesh.points.len())?;
        for (i, n) in node.iter().enumerate() {
            place[*n as usize] = i as u32;
        }
        let nodes_of = |c: usize| &mesh.nodes[starts[c] as usize..starts[c + 1] as usize];
        let cell = order(
            (0..mesh.kinds.len())
                .map(|c| {
                    let mut center = [0.0; 3];
                    for n in nodes_of(c) {
                        let x: [f64; 3] = from_corner(mesh.points[*n as usize]);
                        (0..3).for_each(|d| center[d] += x[d] / nodes_of(c).len() as f64);
                    }
                    along_curve(center)
                })
                .collect(),
        );

        let (mut corners, mut first) = (try_vec(0, mesh.nodes.len())?, try_vec(0, cell.len() + 1)?);
        let mut end = 0;
        for (i, c) in cell.iter().enumerate() {
            for n in nodes_of(*c as usize) {
                corners[end] = place[*n as usize];
                end += 1;
            }
            first[i + 1] = end as u32;
        }
        let middle: [f64; 3] = std::array::from_fn(|d| (high[d] - low[d]) / length / 2.0);
        let centered = |n: &u32| {
            let x: [f64; 3] = from_corner(mesh.points[*n as usize]);
            std::array::from_fn(|d| x[d] - middle[d])
        };
        let sorted = Self {
            points: node.iter().map(centered).collect(),
            length,
            kinds: cell.iter().map(|c| mesh.kinds[*c as usize]).collect(),
            first,
            corners,
            node,
            cell,
            place,
        };
        let is_sound = |c: &usize| {
            by_kind!(shapes, sorted.kinds[*c], |shape| shape.is_sound(
                &sorted.points,
                sorted.corners(*c),
                FLAT
            ))
        };
        let unsound = (0..sorted.cells()).filter(|c| !is_sound(c)).map(|c| sorted.cell[c]);
        // The numbers of the file itself are not known here.
        match (unsound.clone().min(), unsound.count()) {
            (Some(first), count) => bad(format!(
                "{count} cells of the mesh are flat or turned inside out; the first is number {} in the order of the file",
                first + 1
            )),
            _ => Ok(sorted),
        }
    }

    pub fn cells(&self) -> usize {
        self.kinds.len()
    }

    #[inline(always)]
    pub fn corners(&self, cell: usize) -> &[u32] {
        &self.corners[self.first[cell] as usize..self.first[cell + 1] as usize]
    }
}
