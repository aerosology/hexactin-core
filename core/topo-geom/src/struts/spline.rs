//! B-splines between 0 and 1 with even knots, through given points.

/// Smooth up to the fourth derivative
pub const DEGREE: usize = 5;

/// The splines of one number of spans, and what turns points on a curve into its poles
#[derive(Clone, Debug)]
pub struct Spline {
    pub spans: usize,
    knots: Vec<f64>,
    /// Where the points lie that decide the poles, one for each, both ends included
    pub at: Vec<f64>,
    /// By rows: the poles from the values at these places
    from_values: Vec<f64>,
}

impl Spline {
    pub fn new(spans: usize) -> Self {
        let inner = (0..=spans).map(|k| k as f64 / spans as f64);
        let knots: Vec<f64> = [0.0; DEGREE].into_iter().chain(inner).chain([1.0; DEGREE]).collect();
        let count = spans + DEGREE;
        let at = (0..count).map(|n| knots[n + 1..=n + DEGREE].iter().sum::<f64>() / DEGREE as f64);
        let mut of = Self {
            spans,
            at: at.collect(),
            knots,
            from_values: vec![],
        };
        // The first and the last place are the ends, up to rounding.
        of.at[0] = 0.0;
        of.at[count - 1] = 1.0;
        let mut rows = vec![0.0; count * count];
        for (row, t) in rows.chunks_mut(count).zip(&of.at) {
            let (first, values, _) = of.values(*t);
            row[first..first + values.len()].copy_from_slice(&values);
        }
        of.from_values = inverse(rows, count);
        of
    }

    pub fn count(&self) -> usize {
        self.at.len()
    }

    /// The splines that are not 0 there, by the number of the first one, with their slopes
    pub fn values(&self, t: f64) -> (usize, [f64; DEGREE + 1], [f64; DEGREE + 1]) {
        let span = ((t * self.spans as f64) as usize).min(self.spans - 1);
        let k = span + DEGREE;
        let (mut values, mut lower) = ([0.0; DEGREE + 1], [0.0; DEGREE + 1]);
        values[0] = 1.0;
        for degree in 1..=DEGREE {
            lower = values;
            let mut carried = 0.0;
            for n in 0..degree {
                let (from, to) = (self.knots[k + 1 + n - degree], self.knots[k + 1 + n]);
                let share = values[n] / (to - from);
                values[n] = carried + (to - t) * share;
                carried = (t - from) * share;
            }
            values[degree] = carried;
        }
        let mut slopes = [0.0; DEGREE + 1];
        for n in 0..DEGREE {
            let share = DEGREE as f64 * lower[n] / (self.knots[k + 1 + n] - self.knots[k + 1 + n - DEGREE]);
            slopes[n] -= share;
            slopes[n + 1] += share;
        }
        (k - DEGREE, values, slopes)
    }

    /// Poles of the curve through values at [`at`](Self::at)
    pub fn through<const N: usize>(&self, values: &[[f64; N]]) -> Vec<[f64; N]> {
        let rows = self.from_values.chunks(self.count());
        let sum = |row: &[f64]| {
            row.iter().zip(values).fold([0.0; N], |mut sum, (w, v)| {
                (0..N).for_each(|d| sum[d] += w * v[d]);
                sum
            })
        };
        rows.map(sum).collect()
    }
}

/// Of a matrix by rows. Those here are far from singular, and nearly all of their entries lie beside the diagonal.
fn inverse(mut rows: Vec<f64>, n: usize) -> Vec<f64> {
    let mut all = vec![0.0; n * n];
    (0..n).for_each(|k| all[k * n + k] = 1.0);
    for k in 0..n {
        let by = 1.0 / rows[k * n + k];
        for c in 0..n {
            rows[k * n + c] *= by;
            all[k * n + c] *= by;
        }
        for r in (0..n).filter(|r| *r != k) {
            let by = rows[r * n + k];
            if by != 0.0 {
                for c in 0..n {
                    rows[r * n + c] -= by * rows[k * n + c];
                    all[r * n + c] -= by * all[k * n + c];
                }
            }
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(spline: &Spline, poles: &[[f64; 1]], t: f64) -> (f64, f64) {
        let (first, values, slopes) = spline.values(t);
        let sum = |weights: [f64; DEGREE + 1]| weights.iter().zip(&poles[first..]).map(|(w, p)| w * p[0]).sum();
        (sum(values), sum(slopes))
    }

    #[test]
    fn a_curve_of_its_degree_is_exact_with_its_slope() {
        for spans in [1, 2, 7] {
            let spline = Spline::new(spans);
            let curve = |t: f64| t * t * t * t * t - 2.0 * t * t + 0.5;
            let values: Vec<_> = spline.at.iter().map(|t| [curve(*t)]).collect();
            let poles = spline.through(&values);
            for k in 0..=20 {
                let t = f64::from(k) / 20.0;
                let (off, slope) = value(&spline, &poles, t);
                assert!((off - curve(t)).abs() < 1e-13, "{spans}, {t}");
                assert!((slope - (5.0 * t * t * t * t - 4.0 * t)).abs() < 1e-11, "{spans}, {t}");
            }
        }
    }
}
