//! Loops over long arrays in pieces of a fixed length, so that the order of every sum does not depend on the number of
//! threads.

use crate::pool::{Parts, Pool};
use std::ops::Range;

/// Elements per work item; a multiple of every number of SIMD lanes.
pub const PIECE: usize = 4096;

/// Calls `task(piece, parts)` for every piece, where `parts` are the elements of `arrays` in it. Returns the results in
/// the order of the pieces.
pub fn change<T: Send, R: Send + Clone + Default, const N: usize>(
    pool: &Pool,
    arrays: [&mut [T]; N],
    task: impl Fn(Range<usize>, [&mut [T]; N]) -> R + Sync,
) -> Vec<R> {
    change_by(pool, PIECE, 2, arrays, task)
}

/// [`change`] in pieces of `size` elements, `grain` of them at a time, for elements that take more work than a number.
pub fn change_by<T: Send, R: Send + Clone + Default, const N: usize>(
    pool: &Pool,
    size: usize,
    grain: usize,
    arrays: [&mut [T]; N],
    task: impl Fn(Range<usize>, [&mut [T]; N]) -> R + Sync,
) -> Vec<R> {
    let len = arrays.first().map_or(0, |a| a.len());
    assert!(arrays.iter().all(|a| a.len() == len));
    let arrays = arrays.map(Parts::new);
    let mut results = vec![R::default(); len.div_ceil(size)];
    let to = Parts::new(&mut results);
    pool.run(len.div_ceil(size), grain, &|i| {
        let piece = i * size..((i + 1) * size).min(len);
        // SAFETY: the pieces do not overlap.
        let parts = arrays.each_ref().map(|a| unsafe { a.part(piece.start, piece.len()) });
        // SAFETY: every piece has its own element.
        unsafe { to.part(i, 1)[0] = task(piece, parts) };
    });
    results
}

/// [`change`] for a number of arrays that is only known here.
pub fn change_all<T: Send>(pool: &Pool, arrays: &mut [Vec<T>], task: impl Fn(Range<usize>, &mut [&mut [T]]) + Sync) {
    let len = arrays.first().map_or(0, Vec::len);
    assert!(arrays.iter().all(|a| a.len() == len));
    let arrays: Vec<_> = arrays.iter_mut().map(|a| Parts::new(a)).collect();
    pool.run(len.div_ceil(PIECE), 2, &|i| {
        let piece = i * PIECE..((i + 1) * PIECE).min(len);
        // SAFETY: the pieces do not overlap.
        let mut parts: Vec<_> = arrays
            .iter()
            .map(|a| unsafe { a.part(piece.start, piece.len()) })
            .collect();
        task(piece, &mut parts);
    });
}

pub fn convert<A: Copy + Sync, B: Send, const N: usize>(
    pool: &Pool,
    from: [&[A]; N],
    to: [&mut [B]; N],
    one: impl Fn(A) -> B + Sync,
) {
    change(pool, to, |piece, to| {
        for (from, to) in from.iter().zip(to) {
            to.iter_mut()
                .zip(&from[piece.clone()])
                .for_each(|(to, x)| *to = one(*x));
        }
    });
}

/// `to` = `from`, scaled to the length 1: single precision has a small range. Returns the length of `from`.
pub fn to_single<const N: usize>(pool: &Pool, from: [&[f64]; N], to: [&mut [f32]; N]) -> f64 {
    let length = dots(pool, from, from).sqrt();
    let scale = if length > 0.0 { 1.0 / length } else { 1.0 };
    convert(pool, from, to, |x| (x * scale) as f32);
    length
}

pub fn sum(pool: &Pool, len: usize, task: impl Fn(Range<usize>) -> f64 + Sync) -> f64 {
    let [sum] = sums(pool, len, |piece| [task(piece)]);
    sum
}

pub fn sums<const N: usize>(pool: &Pool, len: usize, task: impl Fn(Range<usize>) -> [f64; N] + Sync) -> [f64; N] {
    let mut pieces = vec![[0.0; N]; len.div_ceil(PIECE)];
    let to = Parts::new(&mut pieces);
    pool.run(len.div_ceil(PIECE), 2, &|i| {
        // SAFETY: every piece has its own element.
        unsafe { to.part(i, 1)[0] = task(i * PIECE..((i + 1) * PIECE).min(len)) };
    });
    std::array::from_fn(|n| pieces.iter().map(|piece| piece[n]).sum())
}

/// [`sums`] for a number of sums that is only known here. `task` adds to them, from 0.
pub fn sums_of(pool: &Pool, len: usize, sums: usize, task: impl Fn(Range<usize>, &mut [f64]) + Sync) -> Vec<f64> {
    let mut pieces = vec![0.0; len.div_ceil(PIECE) * sums];
    let to = Parts::new(&mut pieces);
    pool.run(len.div_ceil(PIECE), 2, &|i| {
        // SAFETY: every piece has its own elements.
        task(i * PIECE..((i + 1) * PIECE).min(len), unsafe {
            to.part(i * sums, sums)
        });
    });
    let mut all = vec![0.0; sums];
    for piece in pieces.chunks_exact(sums) {
        all.iter_mut().zip(piece).for_each(|(all, x)| *all += x);
    }
    all
}

/// The largest value, at least 0; NaN if there is one.
pub fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values
        .into_iter()
        .fold(0.0, |a, b| if a.is_nan() || a >= b { a } else { b })
}

#[inline(always)]
pub fn lanes(len: usize, term: impl Fn(usize) -> f64) -> f64 {
    let mut lanes = [0.0; 8];
    let whole = len / 8 * 8;
    let mut i = 0;
    while i < whole {
        for (l, lane) in lanes.iter_mut().enumerate() {
            *lane += term(i + l);
        }
        i += 8;
    }
    let mut total: f64 = lanes.iter().sum();
    for i in whole..len {
        total += term(i);
    }
    total
}

pub fn dot(pool: &Pool, a: &[f64], b: &[f64]) -> f64 {
    dots(pool, [a], [b])
}

/// Over all `N` arrays, which have the same length.
pub fn dots<const N: usize>(pool: &Pool, a: [&[f64]; N], b: [&[f64]; N]) -> f64 {
    let len = a.first().map_or(0, |a| a.len());
    assert!(a.iter().chain(&b).all(|x| x.len() == len));
    sum(pool, len, |piece| {
        a.iter()
            .zip(b)
            .map(|(a, b)| {
                let (a, b) = (&a[piece.clone()], &b[piece.clone()]);
                lanes(a.len(), |i| a[i] * b[i])
            })
            .sum()
    })
}

pub fn slices<T, const N: usize>(arrays: &[Vec<T>; N]) -> [&[T]; N] {
    arrays.each_ref().map(|a| &a[..])
}

pub fn slices_mut<T, const N: usize>(arrays: &mut [Vec<T>; N]) -> [&mut [T]; N] {
    arrays.each_mut().map(|a| &mut a[..])
}

/// Factors of a Chebyshev iteration for eigenvalues from `low` to `high` (Saad, Iterative Methods for Sparse Linear
/// Systems, algorithm 12.1). Each step sets d = `keep` d + `add` r and adds d to the solution.
pub fn chebyshev(low: f64, high: f64) -> impl Iterator<Item = (f64, f64)> {
    let (center, radius) = ((high + low) / 2.0, (high - low) / 2.0);
    let sigma = center / radius;
    let mut rho = 1.0 / sigma;
    std::iter::once((0.0, 1.0 / center)).chain(std::iter::repeat_with(move || {
        let next = 1.0 / (2.0 * sigma - rho);
        let factors = (next * rho, 2.0 * next / radius);
        rho = next;
        factors
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::NativePool;

    #[test]
    fn sums_reach_every_element_and_ignore_the_threads() {
        let len = 3 * PIECE + 5;
        let a: Vec<f64> = (0..len).map(|i| i as f64).collect();
        let ones = vec![1.0; len];
        let exact = (len * (len - 1) / 2) as f64;
        let thirds: Vec<f64> = a.iter().map(|x| x / 3.0).collect();
        let one = dot(&Pool::new(), &thirds, &thirds);
        for threads in [1, 2, 5] {
            let pool = NativePool::new(threads).unwrap();
            assert_eq!(dot(&pool, &a, &ones), exact);
            assert_eq!(dot(&pool, &thirds, &thirds).to_bits(), one.to_bits());
        }
    }

    #[test]
    fn the_largest_value_may_be_a_nan() {
        assert_eq!(largest([1.0, 3.0, 2.0]), 3.0);
        assert!(largest([f64::NAN, 3.0]).is_nan() && largest([3.0, f64::NAN]).is_nan());
    }
}
