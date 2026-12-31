//! Angles, the same on every machine: the standard library leaves the last digit open.

use std::f64::consts::{FRAC_PI_2, PI};

pub fn sin(x: f64) -> f64 {
    let quarters = (x / FRAC_PI_2).round();
    let x = x - quarters * FRAC_PI_2;
    // sin x, or cos x a quarter further
    let start = if quarters.rem_euclid(2.0) == 0.0 {
        (x, 1.0)
    } else {
        (1.0, 0.0)
    };
    let (mut term, mut sum) = (start.0, start.0);
    for k in 1..10 {
        let n = 2.0 * f64::from(k) + start.1;
        term *= -x * x / (n * (n - 1.0));
        sum += term;
    }
    if quarters.rem_euclid(4.0) >= 2.0 { -sum } else { sum }
}

pub fn cos(x: f64) -> f64 {
    sin(x + FRAC_PI_2)
}

/// Of the point (x, y) seen from the origin, from -π to π.
pub fn angle_of(x: f64, y: f64) -> f64 {
    let mut slope = y.abs().min(x.abs()) / y.abs().max(x.abs()).max(f64::MIN_POSITIVE);
    // Half the angle, three times: below π/32 the series ends early.
    for _ in 0..3 {
        slope /= 1.0 + (1.0 + slope * slope).sqrt();
    }
    let (mut power, mut sum) = (slope, slope);
    for k in 1..9 {
        power *= -slope * slope;
        sum += power / f64::from(2 * k + 1);
    }
    let angle = 8.0 * sum;
    let angle = if y.abs() > x.abs() { FRAC_PI_2 - angle } else { angle };
    let angle = if x < 0.0 { PI - angle } else { angle };
    if y < 0.0 { -angle } else { angle }
}

/// Of a value from -1 to 1; what lies outside counts as the nearer end.
pub fn arcsin(x: f64) -> f64 {
    let x = x.clamp(-1.0, 1.0);
    angle_of(((1.0 - x) * (1.0 + x)).sqrt(), x)
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod tests {
    use super::*;

    #[test]
    fn angles_agree_with_the_standard_library() {
        for i in -400..=400 {
            let x = f64::from(i) * 0.0317;
            assert!((sin(x) - x.sin()).abs() < 4e-15, "{x}");
            assert!((cos(x) - x.cos()).abs() < 4e-15, "{x}");
            let seen = angle_of(3.0 * x.cos(), 3.0 * x.sin());
            assert!((seen - x.sin().atan2(x.cos())).abs() < 2e-15, "{x}");
            let share = f64::from(i) / 400.0;
            assert!((arcsin(share) - share.asin()).abs() < 2e-15, "{share}");
        }
    }
}
