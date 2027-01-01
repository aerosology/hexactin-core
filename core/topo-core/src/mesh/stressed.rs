//! What the stress of a design needs of a free mesh: which cells count, and the mean of the stress with its derivatives.

use super::Free;
use super::cells::by_kind;
use crate::discretization::StressMean;
use crate::job::{Context, JobError, try_vec};
use crate::math::pow;
use crate::pool::Parts;
use crate::vector::{change_by, largest, sum};

/// As [`Discretization::cells_beside`](crate::discretization::Discretization::cells_beside)
pub fn cells_beside(on: &Free, spared: &[bool]) -> Result<Vec<bool>, JobError> {
    let mesh = &on.mesh;
    let mut beside = try_vec(false, mesh.cells())?;
    for cell in 0..mesh.cells() {
        let mut nodes = mesh.corners(cell).iter().map(|place| mesh.node[*place as usize]);
        beside[mesh.cell[cell] as usize] = nodes.any(|node| !spared[node as usize]);
    }
    Ok(beside)
}

/// As [`Discretization::stress_mean`](crate::discretization::Discretization::stress_mean)
pub fn stress_mean(
    on: &Free,
    cx: &Context<'_>,
    weights: &[f64],
    u: &[f64],
    by_u: &mut [f64],
    by_density: &mut [f64],
) -> Result<Option<StressMean>, JobError> {
    let (pool, mesh) = (cx.pool, &on.mesh);
    let u = u.as_chunks::<3>().0;
    let node = |place: u32| mesh.node[place as usize] as usize;
    let weight = |cell: usize| weights[mesh.cell[cell] as usize];
    let mut each = try_vec(0.0, mesh.cells())?;
    change_by(pool, 256, 1, [&mut each], |cells, [to]| {
        for (cell, to) in cells.zip(to) {
            let corners = mesh.corners(cell);
            *to = weight(cell)
                * by_kind!(on.shapes, mesh.kinds[cell], |shape| {
                    let u = std::array::from_fn(|a| u[node(corners[a])]);
                    shape.largest_stress(&mesh.points, corners, &on.physical, &u)
                });
        }
    });
    let square = largest(each.iter().copied());
    if !(square > 0.0 && square < f64::INFINITY) {
        return Ok(None);
    }
    let (mut forces, mut change) = (try_vec([0.0; 3], u.len())?, try_vec(0.0, u.len())?);
    let (sums, to_u, to_density) = (Parts::new(&mut each), Parts::new(&mut forces), Parts::new(&mut change));
    on.groups.run(pool, &|cells| {
        for cell in cells {
            // SAFETY: every cell has its own element.
            let own = unsafe { &mut sums.part(cell, 1)[0] };
            let corners = mesh.corners(cell);
            by_kind!(on.shapes, mesh.kinds[cell], |shape| {
                let u = std::array::from_fn(|a| u[node(corners[a])]);
                let (sum, by_u, by_density) =
                    shape.stress_mean(&mesh.points, corners, &on.physical, square / weight(cell), &u);
                *own = sum;
                for (a, corner) in corners.iter().enumerate() {
                    // SAFETY: no other item of the group touches this node.
                    let (u, density) = unsafe {
                        (
                            &mut to_u.part(node(*corner), 1)[0],
                            &mut to_density.part(node(*corner), 1)[0],
                        )
                    };
                    u.iter_mut().zip(by_u[a]).for_each(|(to, x)| *to += x);
                    *density += by_density[a];
                }
            });
        }
    });
    let all = sum(pool, each.len(), |cells| each[cells].iter().sum());
    // Of (all)^(1/12)
    let factor = 1.0 / (12.0 * all);
    for (to, x) in by_u.iter_mut().zip(forces.as_flattened()) {
        *to += factor * x;
    }
    for (to, x) in by_density.iter_mut().zip(&change) {
        *to += factor * x;
    }
    let largest = on.shear * square.sqrt();
    let mean = largest * pow(all / on.volume, 1.0 / 12.0);
    Ok(Some(StressMean { largest, mean }))
}
