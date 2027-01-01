//! Exponential functions and powers from operations that IEEE 754 rounds exactly. Those of the standard library give different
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
pub fn ln(x: f64) -> f64 {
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

/// xⁿ by repeated squaring, as `f64::powi` computes it in the browser.
pub fn powi(x: f64, mut n: u32) -> f64 {
    let (mut power, mut square) = (1.0, x);
    while n > 0 {
        if n % 2 == 1 {
            power *= square;
        }
        square *= square;
        n /= 2;
    }
    power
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

    /// On Windows the last bits of `f64::powi` are others.
    #[test]
    fn whole_powers_have_the_bits_of_the_browser() {
        let bits = |n: u32| powi(0.93, n).to_bits();
        assert_eq!((bits(0), bits(1)), (1f64.to_bits(), 0.93f64.to_bits()));
        assert_eq!((bits(5), bits(8)), (0x3fe6_4314_414b_3bfa, 0x3fe1_e818_1c7e_54c0));
        assert_eq!((bits(14), bits(23)), (0x3fd7_2bba_5605_f744, 0x3fc8_1ddf_b4f5_6884));
    }

    #[test]
    fn the_ends_are_exact() {
        assert_eq!((exp(0.0), exp(-1e4), exp(1e4)), (1.0, 0.0, f64::INFINITY));
        assert_eq!((tanh(0.0), tanh(400.0), tanh(-400.0)), (0.0, 1.0, -1.0));
        assert_eq!((pow(0.0, 2.5), pow(1.0, 2.5), pow(0.0, 0.0)), (0.0, 1.0, 1.0));
        assert!(exp(f64::NAN).is_nan());
    }
}
