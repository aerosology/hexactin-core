//! The smoothed step that pushes filtered densities towards 0 and 1 (Heaviside projection, threshold 0.5).

use crate::math::tanh;
use crate::pool::Pool;
use crate::vector::change;

/// `physical` = (tanh(β/2) + tanh(β (ρ̃ - ½))) / (2 tanh(β/2)), and `slope` its derivative.
pub fn project(pool: &Pool, beta: f64, filtered: &[f64], physical: &mut [f64], slope: &mut [f64]) {
    let end = tanh(beta / 2.0);
    change(pool, [physical, slope], |piece, [physical, slope]| {
        for ((filtered, physical), slope) in filtered[piece].iter().zip(physical).zip(slope) {
            let t = tanh(beta * (filtered - 0.5));
            *physical = (end + t) / (2.0 * end);
            *slope = beta * (1.0 - t * t) / (2.0 * end);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ends_stay_and_the_slope_is_the_derivative() {
        for beta in [1.0, 8.0, 128.0] {
            let step = 1e-6 / beta;
            let points = [0.0, 0.3, 0.3 + step, 0.5, 0.51, 0.51 + step, 1.0];
            let (mut y, mut slope) = ([0.0; 7], [0.0; 7]);
            project(&Pool::new(), beta, &points, &mut y, &mut slope);
            assert_eq!((y[0], y[3], y[6]), (0.0, 0.5, 1.0));
            for i in [1, 4] {
                let difference = (y[i + 1] - y[i]) / step;
                assert!((difference - slope[i]).abs() < 1e-5 * beta, "{difference} {}", slope[i]);
            }
        }
    }
}
