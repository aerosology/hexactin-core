//! Small linear programs whose constraints may be broken at a price, by a primal-dual interior point method.

use super::dense::{Cholesky, dot};

/// Minimizes `cost · s + price Σ max(0, limit - rows s)` with `low ≤ s ≤ high`. `rows` has one row of `cost.len()` numbers per
/// limit. `None` if the numbers do not allow it.
pub fn minimize(cost: &[f64], rows: &[f64], limit: &[f64], price: f64, low: &[f64], high: &[f64]) -> Option<Vec<f64>> {
    let n = cost.len();
    // A variable without room would divide by zero.
    let least = low.iter().zip(high).map(|(l, h)| h - l).fold(0.0, f64::max) * 1e-9;
    let (low, high): (Vec<f64>, Vec<f64>) = low
        .iter()
        .zip(high)
        .map(|(l, h)| {
            if h - l < least {
                (0.5 * (l + h - least), 0.5 * (l + h + least))
            } else {
                (*l, *h)
            }
        })
        .unzip();
    let product = |s: &[f64]| -> Vec<f64> { rows.chunks_exact(n).map(|row| dot(row, s)).collect() };
    let back = |y: &[f64]| {
        let mut sum = vec![0.0; n];
        for (row, y) in rows.chunks_exact(n).zip(y) {
            sum.iter_mut().zip(row).for_each(|(s, a)| *s += a * y);
        }
        sum
    };
    // Everything is allowed from the start and stays so; only the products of pairs have to go to zero.
    let mut s: Vec<f64> = low.iter().zip(&high).map(|(l, h)| 0.5 * (l + h)).collect();
    let reached = product(&s);
    let mut lack: Vec<f64> = limit
        .iter()
        .zip(&reached)
        .map(|(b, a)| (b - a).max(0.0) + 0.1)
        .collect();
    let mut spare: Vec<f64> = (0..limit.len()).map(|i| reached[i] + lack[i] - limit[i]).collect();
    let mut y = vec![0.5 * price; limit.len()];
    let mut z = y.clone();
    let slope: Vec<f64> = cost.iter().zip(back(&y)).map(|(c, a)| c - a).collect();
    let scale = cost.iter().fold(1e-3f64, |m, c| m.max(c.abs()));
    let mut u: Vec<f64> = slope.iter().map(|g| g.max(0.0) + scale).collect();
    let mut v: Vec<f64> = u.iter().zip(&slope).map(|(u, g)| u - g).collect();
    let pairs = (2 * limit.len() + 2 * n) as f64;
    for _ in 0..60 {
        let to_low: Vec<f64> = s.iter().zip(&low).map(|(s, l)| s - l).collect();
        let to_high: Vec<f64> = s.iter().zip(&high).map(|(s, h)| h - s).collect();
        let gap = (dot(&spare, &y) + dot(&lack, &z) + dot(&to_low, &u) + dot(&to_high, &v)) / pairs;
        let value = dot(cost, &s).abs() + price * lack.iter().sum::<f64>();
        if gap * pairs <= 1e-7 * (value + scale * 1e-2) {
            break;
        }
        let weight: Vec<f64> = (0..y.len()).map(|i| 1.0 / (spare[i] / y[i] + lack[i] / z[i])).collect();
        let mut normal = vec![0.0; n * n];
        for (row, w) in rows.chunks_exact(n).zip(&weight) {
            for i in 0..n {
                let factor = w * row[i];
                if factor != 0.0 {
                    normal[i * n..][..=i]
                        .iter_mut()
                        .zip(row)
                        .for_each(|(to, a)| *to += factor * a);
                }
            }
        }
        (0..n).for_each(|i| normal[i * (n + 1)] += u[i] / to_low[i] + v[i] / to_high[i]);
        let factor = Cholesky::new(normal, n)?;
        // For pairs whose products shall change by what is given: y dw + w dy = r1, z dt + t dz = r2 and so on.
        let step = |[r1, r2, r3, r4]: [&[f64]; 4]| {
            let right: Vec<f64> = (0..y.len())
                .map(|i| weight[i] * (r1[i] / y[i] - r2[i] / z[i]))
                .collect();
            let mut ds = back(&right);
            (0..n).for_each(|i| ds[i] += r3[i] / to_low[i] - r4[i] / to_high[i]);
            factor.solve(&mut ds);
            let moved = product(&ds);
            let dy: Vec<f64> = (0..y.len()).map(|i| right[i] - weight[i] * moved[i]).collect();
            let dt: Vec<f64> = (0..y.len()).map(|i| (r2[i] + lack[i] * dy[i]) / z[i]).collect();
            let dw: Vec<f64> = moved.iter().zip(&dt).map(|(a, t)| a + t).collect();
            let du: Vec<f64> = (0..n).map(|i| (r3[i] - u[i] * ds[i]) / to_low[i]).collect();
            let dv: Vec<f64> = (0..n).map(|i| (r4[i] + v[i] * ds[i]) / to_high[i]).collect();
            (ds, dw, dt, dy, du, dv)
        };
        let longest = |x: &[f64], dx: &[f64]| {
            x.iter()
                .zip(dx)
                .fold(1.0f64, |t, (x, d)| if *d < 0.0 { t.min(-x / d) } else { t })
        };
        let less = |v: &[f64]| -> Vec<f64> { v.iter().map(|x| -x).collect() };
        let to = |a: &[f64], b: &[f64], da: &[f64], db: &[f64], goal: f64| -> Vec<f64> {
            (0..a.len()).map(|i| goal - a[i] * b[i] - da[i] * db[i]).collect()
        };
        let none = |k: usize| vec![0.0; k];
        let (m0, n0) = (none(y.len()), none(n));
        let straight = [
            to(&spare, &y, &m0, &m0, 0.0),
            to(&lack, &z, &m0, &m0, 0.0),
            to(&to_low, &u, &n0, &n0, 0.0),
            to(&to_high, &v, &n0, &n0, 0.0),
        ];
        let (ds, dw, dt, dy, du, dv) = step(straight.each_ref().map(Vec::as_slice));
        let (dz, dh) = (less(&dy), less(&ds));
        let primal = longest(&spare, &dw)
            .min(longest(&lack, &dt))
            .min(longest(&to_low, &ds))
            .min(longest(&to_high, &dh));
        let dual = longest(&y, &dy)
            .min(longest(&z, &dz))
            .min(longest(&u, &du))
            .min(longest(&v, &dv));
        let after = |a: &[f64], b: &[f64], da: &[f64], db: &[f64]| -> f64 {
            (0..a.len())
                .map(|i| (a[i] + primal * da[i]) * (b[i] + dual * db[i]))
                .sum()
        };
        let then = (after(&spare, &y, &dw, &dy)
            + after(&lack, &z, &dt, &dz)
            + after(&to_low, &u, &ds, &du)
            + after(&to_high, &v, &dh, &dv))
            / pairs;
        let share = then / gap;
        let goal = share * share * share * gap;
        let curved = [
            to(&spare, &y, &dw, &dy, goal),
            to(&lack, &z, &dt, &dz, goal),
            to(&to_low, &u, &ds, &du, goal),
            to(&to_high, &v, &dh, &dv, goal),
        ];
        let (ds, dw, dt, dy, du, dv) = step(curved.each_ref().map(Vec::as_slice));
        let (dz, dh) = (less(&dy), less(&ds));
        let primal = 0.995
            * longest(&spare, &dw)
                .min(longest(&lack, &dt))
                .min(longest(&to_low, &ds))
                .min(longest(&to_high, &dh));
        let dual = 0.995
            * longest(&y, &dy)
                .min(longest(&z, &dz))
                .min(longest(&u, &du))
                .min(longest(&v, &dv));
        let go = |x: &mut [f64], along: &[f64], far: f64| x.iter_mut().zip(along).for_each(|(x, d)| *x += far * d);
        go(&mut s, &ds, primal);
        go(&mut spare, &dw, primal);
        go(&mut lack, &dt, primal);
        go(&mut y, &dy, dual);
        go(&mut z, &dz, dual);
        go(&mut u, &du, dual);
        go(&mut v, &dv, dual);
        if !s.iter().all(|x| x.is_finite()) {
            return None;
        }
    }
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: &[f64], b: &[f64]) {
        assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} is not {b:?}");
    }

    #[test]
    fn a_corner_of_two_limits_is_found() {
        // x + 2 y ≥ 2 and 2 x + y ≥ 2
        let s = minimize(
            &[1.0, 1.0],
            &[1.0, 2.0, 2.0, 1.0],
            &[2.0, 2.0],
            10.0,
            &[0.0; 2],
            &[5.0; 2],
        )
        .unwrap();
        near(&s, &[2.0 / 3.0, 2.0 / 3.0]);
    }

    #[test]
    fn a_limit_is_broken_where_the_price_is_low_or_there_is_no_room() {
        let s = |price| minimize(&[1.0], &[1.0], &[2.0], price, &[0.0], &[1.0]).unwrap();
        near(&s(0.5), &[0.0]);
        near(&s(2.0), &[1.0]);
    }

    #[test]
    fn without_limits_the_bounds_decide() {
        let s = minimize(&[1.0, -1.0], &[], &[], 1.0, &[-1.0, 0.0], &[1.0, 0.5]).unwrap();
        near(&s, &[-1.0, 0.5]);
    }
}
