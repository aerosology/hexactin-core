//! Small dense matrices: Cholesky factors that leave out the zeros before the first entry of each row, and the largest
//! eigenvalues of a symmetric operator.

use std::simd::f64x8;
use std::simd::num::SimdFloat;

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a, b) = (&a[..a.len().min(b.len())], &b[..a.len().min(b.len())]);
    let ((a8, a1), (b8, b1)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let wide = a8.iter().zip(b8).fold(f64x8::splat(0.0), |sum, (x, y)| {
        sum + f64x8::from_array(*x) * f64x8::from_array(*y)
    });
    a1.iter().zip(b1).fold(wide.reduce_sum(), |sum, (x, y)| sum + x * y)
}

fn add_times(to: &mut [f64], factor: f64, from: &[f64]) {
    for (x, y) in to.iter_mut().zip(from) {
        *x += factor * y;
    }
}

/// `L` of a symmetric positive definite matrix `L Lᵀ`.
#[derive(Default)]
pub struct Cholesky {
    n: usize,
    /// Row by row, the lower half counts.
    rows: Vec<f64>,
    /// Column of the first entry of each row
    first: Vec<usize>,
}

impl Cholesky {
    /// `None` if the matrix, whose lower half counts, is not positive definite.
    pub fn new(mut rows: Vec<f64>, n: usize) -> Option<Self> {
        let first: Vec<usize> = (0..n)
            .map(|i| rows[i * n..][..i].iter().position(|x| *x != 0.0).unwrap_or(i))
            .collect();
        for i in 0..n {
            let (above, own) = rows.split_at_mut(i * n);
            let own = &mut own[..n];
            let whole = own[i];
            for j in first[i]..i {
                let from = first[i].max(first[j]);
                let other = &above[j * n..][..n];
                let sum = if from < j {
                    dot(&own[from..j], &other[from..j])
                } else {
                    0.0
                };
                own[j] = (own[j] - sum) / other[j];
            }
            let rest = whole - dot(&own[first[i]..i], &own[first[i]..i]);
            // The rounding of a singular matrix leaves about this much.
            if rest.is_nan() || rest <= 1e-13 * whole {
                return None;
            }
            own[i] = rest.sqrt();
        }
        Some(Self { n, rows, first })
    }

    /// `L⁻¹ x`
    pub fn forward(&self, x: &mut [f64]) {
        for i in 0..self.n {
            let row = &self.rows[i * self.n..][..=i];
            let from = self.first[i];
            x[i] = (x[i] - dot(&row[from..i], &x[from..i])) / row[i];
        }
    }

    /// `L⁻ᵀ x`
    pub fn backward(&self, x: &mut [f64]) {
        for i in (0..self.n).rev() {
            let row = &self.rows[i * self.n..][..=i];
            x[i] /= row[i];
            let (before, own) = x.split_at_mut(i);
            add_times(&mut before[self.first[i]..], -own[0], &row[self.first[i]..i]);
        }
    }

    pub fn solve(&self, x: &mut [f64]) {
        self.forward(x);
        self.backward(x);
    }
}

/// The entries of a matrix that are not zero
pub struct Sparse {
    /// Where each row starts
    starts: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl Sparse {
    pub fn new(rows: &[f64], columns: usize) -> Self {
        let (mut starts, mut entries) = (vec![0], vec![]);
        for row in rows.chunks_exact(columns) {
            entries.extend(row.iter().copied().enumerate().filter(|(_, x)| *x != 0.0));
            starts.push(entries.len());
        }
        Self { starts, entries }
    }

    fn rows(&self) -> impl Iterator<Item = &[(usize, f64)]> {
        self.starts.windows(2).map(|ends| &self.entries[ends[0]..ends[1]])
    }

    /// Adds the product with `x`.
    pub fn add(&self, x: &[f64], to: &mut [f64]) {
        for (to, row) in to.iter_mut().zip(self.rows()) {
            *to += row.iter().map(|(j, a)| a * x[*j]).sum::<f64>();
        }
    }

    /// Adds the product of the transposed matrix with `x`.
    pub fn add_turned(&self, x: &[f64], to: &mut [f64]) {
        for (x, row) in x.iter().zip(self.rows()) {
            row.iter().for_each(|(j, a)| to[*j] += a * x);
        }
    }
}

/// Eigenvalues and vectors (one row each) of a symmetric tridiagonal matrix, in any order, by the QL method.
fn tridiagonal(mut d: Vec<f64>, mut e: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let n = d.len();
    let mut vectors = vec![0.0; n * n];
    (0..n).for_each(|i| vectors[i * (n + 1)] = 1.0);
    e.push(0.0);
    for l in 0..n {
        for _ in 0..60 {
            let end = (l..n - 1)
                .find(|m| e[*m].abs() <= f64::EPSILON * (d[*m].abs() + d[m + 1].abs()))
                .unwrap_or(n - 1);
            if end == l {
                break;
            }
            let long = |a: f64, b: f64| (a * a + b * b).sqrt();
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = long(g, 1.0);
            g = d[end] - d[l] + e[l] / (g + if g < 0.0 { -r } else { r });
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut early = false;
            for i in (l..end).rev() {
                let (f, b) = (s * e[i], c * e[i]);
                let r = long(f, g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[end] = 0.0;
                    early = true;
                    break;
                }
                (s, c) = (f / r, g / r);
                g = d[i + 1] - p;
                let r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let (low, high) = vectors.split_at_mut((i + 1) * n);
                for (x, y) in low[i * n..].iter_mut().zip(&mut high[..n]) {
                    (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
                }
            }
            if !early {
                d[l] -= p;
                e[l] = g;
                e[end] = 0.0;
            }
        }
    }
    (d, vectors)
}

/// The `count` largest eigenvalues of a symmetric operator with unit vectors, the largest first, by the method of Lanczos. They are
/// exact to about `1e-10` of the largest in size, the vectors to `1e-5`. One that occurs several times may be given once only.
pub fn largest(n: usize, count: usize, least: f64, mut apply: impl FnMut(&[f64]) -> Vec<f64>) -> Vec<(f64, Vec<f64>)> {
    let most = n.min(200);
    // Any start that no symmetry of the part shares.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut v: Vec<f64> = (0..n).map(|_| random(&mut state) - 0.5).collect();
    let norm = dot(&v, &v).sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    let (mut basis, mut d, mut e): (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) = (vec![], vec![], vec![]);
    loop {
        let mut w = apply(&v);
        d.push(dot(&w, &v));
        basis.push(v);
        let mut left = dot(&w, &w).sqrt();
        loop {
            let before = left;
            for b in &basis {
                let along = dot(&w, b);
                add_times(&mut w, -along, b);
            }
            left = dot(&w, &w).sqrt();
            // What is left of a long vector is mostly rounding.
            if left >= 0.5 * before || left == 0.0 {
                break;
            }
        }
        let m = basis.len();
        let size = d.iter().chain(&e).fold(0.0f64, |a, x| a.max(x.abs()));
        let ends = m == most || left <= 1e-12 * size;
        if ends || m >= 12 && m.is_multiple_of(4) {
            let (values, vectors) = tridiagonal(d.clone(), e.clone());
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
            order.truncate(count);
            let is_known = |i: &usize| {
                let off = left * vectors[i * m + m - 1].abs();
                off <= 1e-5 * size || values[*i] + off < least
            };
            if ends || order.iter().all(is_known) {
                let whole = |i: usize| {
                    let mut sum = vec![0.0; n];
                    basis
                        .iter()
                        .zip(&vectors[i * m..][..m])
                        .for_each(|(b, s)| add_times(&mut sum, *s, b));
                    (values[i], sum)
                };
                return order.into_iter().map(whole).collect();
            }
        }
        e.push(left);
        v = w;
        v.iter_mut().for_each(|x| *x /= left);
    }
}

/// From 0 to 1, by xorshift64*
pub fn random(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `B Bᵀ + n`, with some zeros before the first entries
    fn matrix(n: usize) -> Vec<f64> {
        let mut state = 7;
        let b: Vec<f64> = (0..n * n).map(|_| random(&mut state) - 0.5).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let far = i.abs_diff(j) > n / 2;
                let own = if i == j { n as f64 } else { 0.0 };
                a[i * n + j] = if far {
                    0.0
                } else {
                    own + dot(&b[i * n..][..n], &b[j * n..][..n])
                };
            }
        }
        a
    }

    #[test]
    fn a_solution_solves() {
        let n = 37;
        let a = matrix(n);
        let right: Vec<f64> = (0..n).map(|i| i as f64 - 9.0).collect();
        let mut x = right.clone();
        Cholesky::new(a.clone(), n).unwrap().solve(&mut x);
        for i in 0..n {
            assert!((dot(&a[i * n..][..n], &x) - right[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn a_singular_matrix_is_refused() {
        assert!(Cholesky::new(vec![1.0, 1.0, 1.0, 1.0], 2).is_none());
    }

    #[test]
    fn the_largest_eigenvalues_have_their_vectors() {
        let n = 60;
        let a = matrix(n);
        let apply = |v: &[f64]| (0..n).map(|i| dot(&a[i * n..][..n], v)).collect::<Vec<_>>();
        let found = largest(n, 3, 0.0, apply);
        assert!(found[0].0 > found[1].0 && found[1].0 > found[2].0);
        for (value, vector) in &found {
            assert!((dot(vector, vector) - 1.0).abs() < 1e-10);
            for (x, y) in apply(vector).iter().zip(vector) {
                assert!((x - value * y).abs() < 1e-4 * found[0].0);
            }
        }
        // None is larger: the matrix less the largest value is negative.
        let mut below: Vec<f64> = a.iter().map(|x| -x).collect();
        (0..n).for_each(|i| below[i * (n + 1)] += found[0].0 * (1.0 + 1e-6));
        assert!(Cholesky::new(below, n).is_some());
    }
}
