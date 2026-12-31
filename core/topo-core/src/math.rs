//! Exponential functions from operations that IEEE 754 rounds exactly. Those of the standard library give different
//! results natively and in the browser; `clippy.toml` forbids them.

/// ln 2 in two parts; the first has enough trailing zeros that its product with an exponent is exact.
const LN2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];

/// To about 1e-16 relative.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -708.0 {
        return 0.0;
    }
    let k = (x / std::f64::consts::LN_2 + 0.5).floor();
    let r = (x - k * LN2[0]) - k * LN2[1];
    // Taylor series; |r| < 0.35, so the first term left out is below 1e-17.
    let series = (1..=13).rev().fold(1.0, |sum, n| 1.0 + r / f64::from(n) * sum);
    series * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

/// To about 1e-16 absolute; exactly odd.
pub fn tanh(x: f64) -> f64 {
    let t = 1.0 - 2.0 / (exp(2.0 * x.abs()) + 1.0);
    if x < 0.0 { -t } else { t }
}

/// Of a positive, normal number.
fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut exponent = (bits >> 52) as i64 - 1023;
    let mut m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    // ln m = 2 artanh s with s² < 0.03
    let s = (m - 1.0) / (m + 1.0);
    let series = (0..=11)
        .rev()
        .fold(0.0, |sum, n| 1.0 / f64::from(2 * n + 1) + s * s * sum);
    let e = exponent as f64;
    e * LN2[0] + (2.0 * s * series + e * LN2[1])
}

/// xᵖ for x ≥ 0 and p ≥ 0. What is too small for a normal number counts as 0.
pub fn pow(x: f64, p: f64) -> f64 {
    if p == 0.0 {
        1.0
    } else if x < f64::MIN_POSITIVE {
        0.0
    } else {
        exp(p * ln(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_the_standard_library() {
        for i in -4000..=4000 {
            let x = f64::from(i) * 0.0173;
            let near = |a: f64, b: f64, by: f64| assert!((a - b).abs() <= by, "{x}: {a} {b}");
            near(exp(x) / x.exp(), 1.0, 1e-15);
            near(tanh(x), x.tanh(), 4e-16);
            if x > 0.0 {
                near(ln(x), x.ln(), 1e-15);
                near(pow(x / 70.0, 2.7) / (x / 70.0).powf(2.7), 1.0, 4e-15);
            }
        }
    }

    #[test]
    fn the_ends_are_exact() {
        assert_eq!((exp(0.0), exp(-1e4), exp(1e4)), (1.0, 0.0, f64::INFINITY));
        assert_eq!((tanh(0.0), tanh(400.0), tanh(-400.0)), (0.0, 1.0, -1.0));
        assert_eq!((pow(0.0, 2.5), pow(1.0, 2.5), pow(0.0, 0.0)), (0.0, 1.0, 1.0));
        assert!(exp(f64::NAN).is_nan());
    }
}
