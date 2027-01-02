//! What the search does with several long vectors at a time, in pieces that stay in the nearest memory of a processor.

use crate::job::{JobError, try_vec};
use crate::pool::Pool;
use crate::vector::{change, change_all, lanes, sums_of};

/// So many values at a time of each vector: those of a few vectors stay in the nearest memory of a processor.
const TILE: usize = 512;

/// Adds to each of `to` all `vectors` times its own of the `shares`.
pub fn combine(pool: &Pool, vectors: &[Vec<f64>], shares: &[Vec<f64>], to: &mut [Vec<f64>]) {
    change_all(pool, to, |piece, to| {
        for start in (0..piece.len()).step_by(TILE) {
            let end = piece.len().min(start + TILE);
            for (i, vector) in vectors.iter().enumerate() {
                let vector = &vector[piece.start + start..piece.start + end];
                for (to, shares) in to.iter_mut().zip(shares) {
                    let share = shares.get(i).copied().unwrap_or(0.0);
                    to[start..end]
                        .iter_mut()
                        .zip(vector)
                        .for_each(|(to, x)| *to += share * x);
                }
            }
        }
    });
}

/// For each of `to` its products with all `vectors`
pub fn products(pool: &Pool, vectors: &[Vec<f64>], to: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, len) = (vectors.len(), to.first().map_or(0, Vec::len));
    if n * to.len() == 0 {
        return to.iter().map(|_| vec![]).collect();
    }
    let all = sums_of(pool, len, n * to.len(), |piece, sums| {
        for start in piece.clone().step_by(TILE) {
            let tile = start..piece.end.min(start + TILE);
            for (i, vector) in vectors.iter().enumerate() {
                let vector = &vector[tile.clone()];
                for (j, to) in to.iter().enumerate() {
                    let to = &to[tile.clone()];
                    sums[j * n + i] += lanes(to.len(), |k| vector[k] * to[k]);
                }
            }
        }
    });
    all.chunks_exact(n).map(<[f64]>::to_vec).collect()
}

/// Makes the vectors those that have these shares of them, of which there are not more.
pub fn replace(pool: &Pool, vectors: &mut Vec<Vec<f64>>, shares: &[Vec<f64>]) {
    change_all(pool, vectors, |piece, vectors| {
        let mut made = vec![0.0; TILE * shares.len()];
        for start in (0..piece.len()).step_by(TILE) {
            let tile = start..piece.len().min(start + TILE);
            made.fill(0.0);
            for (i, vector) in vectors.iter().enumerate() {
                for (made, shares) in made.chunks_exact_mut(TILE).zip(shares) {
                    let made = made.iter_mut().zip(&vector[tile.clone()]);
                    made.for_each(|(to, x)| *to += shares[i] * x);
                }
            }
            for (vector, made) in vectors.iter_mut().zip(made.chunks_exact(TILE)) {
                vector[tile.clone()].copy_from_slice(&made[..tile.len()]);
            }
        }
    });
    vectors.truncate(shares.len());
}

pub fn empty(count: usize, len: usize) -> Result<Vec<Vec<f64>>, JobError> {
    (0..count).map(|_| try_vec(0.0, len)).collect()
}

/// `to` += `factor` `x`
pub fn add(pool: &Pool, factor: f64, x: &[f64], to: &mut [f64]) {
    change(pool, [to], |piece, [to]| {
        to.iter_mut().zip(&x[piece]).for_each(|(to, x)| *to += factor * x);
    });
}
