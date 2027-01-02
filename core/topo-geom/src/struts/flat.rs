//! Directions and places in a plane.

use crate::angle::{angle_of, cos, sin};

pub type Flat = [f64; 2];

/// The direction on the way from one to another
pub fn towards([a, b]: Flat, [c, d]: Flat, t: f64) -> Flat {
    let [x, y] = [a + t * (c - a), b + t * (d - b)];
    let far = (x * x + y * y).sqrt().max(f64::MIN_POSITIVE);
    [x / far, y / far]
}

/// Above zero if the second one lies counterclockwise from the first one
pub fn turn(a: Flat, b: Flat) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

pub fn minus(a: Flat, b: Flat) -> Flat {
    [a[0] - b[0], a[1] - b[1]]
}

pub fn size([x, y]: Flat) -> f64 {
    (x * x + y * y).sqrt()
}

/// Counterclockwise
pub fn turned([x, y]: Flat, angle: f64) -> Flat {
    let (c, s) = (cos(angle), sin(angle));
    [c * x - s * y, s * x + c * y]
}

/// Counterclockwise from one direction to the other
pub fn angle(from: Flat, to: Flat) -> f64 {
    angle_of(from[0] * to[0] + from[1] * to[1], turn(from, to))
}
