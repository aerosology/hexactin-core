//! Between a grid and the one with cubes half as large. `coarse` is the number of large cubes along x, y and z.

use topo_core::discretization::{number, place};
use topo_core::job::{JobError, try_vec};

pub fn node_count(coarse: [usize; 3]) -> usize {
    coarse.iter().map(|c| 2 * c + 1).product()
}

/// For one array after the other: every small cube gets the value of the large one around it.
pub fn cells(coarse: [usize; 3], values: &[f64]) -> Result<Vec<f64>, JobError> {
    let (fine, large) = (coarse.map(|c| 2 * c), coarse.iter().product::<usize>());
    let mut refined = try_vec(0.0, 8 * values.len())?;
    for (to, from) in refined.chunks_mut(8 * large).zip(values.chunks(large)) {
        for (cell, to) in to.iter_mut().enumerate() {
            *to = from[number(coarse, place(fine, cell).map(|i| i / 2))];
        }
    }
    Ok(refined)
}

/// What [`cells`] was made from; `None` if it was not.
pub fn cells_back(coarse: [usize; 3], values: &[f64]) -> Result<Option<Vec<f64>>, JobError> {
    let (fine, large) = (coarse.map(|c| 2 * c), coarse.iter().product::<usize>());
    if !values.len().is_multiple_of(8 * large) {
        return Ok(None);
    }
    let mut back = try_vec(0.0, values.len() / 8)?;
    for (to, from) in back.chunks_mut(large).zip(values.chunks(8 * large)) {
        for (cell, to) in to.iter_mut().enumerate() {
            *to = from[number(fine, place(coarse, cell).map(|i| 2 * i))];
        }
    }
    Ok((cells(coarse, &back)? == values).then_some(back))
}

/// Linear between the nodes of the large cubes.
pub fn nodes<const N: usize>(coarse: [usize; 3], values: &[[f32; N]], shown: &mut [[f32; N]]) {
    let (count, fine) = (coarse.map(|c| c + 1), coarse.map(|c| 2 * c + 1));
    for (node, to) in shown.iter_mut().enumerate() {
        let at = place(fine, node);
        let mut sum = [0.0; N];
        for corner in 0..8 {
            let near = number(count, [0, 1, 2].map(|d| (at[d] + (corner >> d & 1)) / 2));
            for (sum, x) in sum.iter_mut().zip(values[near]) {
                *sum += f64::from(x);
            }
        }
        *to = sum.map(|x| (x / 8.0) as f32);
    }
}
