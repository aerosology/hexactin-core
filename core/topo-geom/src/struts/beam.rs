//! A round beam between two nodes: what moving its ends takes, and how that changes with its length, direction and diameter.

use crate::vector::{Vec3, add, cross, dot, length, scale};

/// Displacement and rotation, or force and moment, at both ends of a beam
pub(super) type Ends = [Vec3; 4];
/// The same in its own axes
pub(super) type Local = [f64; 12];

/// What multiplies displacements and rotations of both ends of a beam in its own axes.
#[derive(Clone, Copy, Default)]
pub(super) struct Beam {
    axial: f64,
    torsion: f64,
    bending: [f64; 4],
}

impl Beam {
    pub(super) fn stiffness(long: f64, d: f64, poisson: f64) -> Self {
        let (area, inertia) = section(d);
        let t = inertia / long;
        Self {
            axial: area / long,
            torsion: t / (1.0 + poisson),
            bending: [12.0 * t / (long * long), 6.0 * t / long, 4.0 * t, 2.0 * t],
        }
    }

    pub(super) fn by_length(self, long: f64) -> Self {
        let Self {
            axial,
            torsion,
            bending: [a, b, c, d],
        } = self;
        Self {
            axial: -axial / long,
            torsion: -torsion / long,
            bending: [-3.0 * a / long, -2.0 * b / long, -c / long, -d / long],
        }
    }

    pub(super) fn by_diameter(self, d: f64) -> Self {
        Self {
            axial: 2.0 * self.axial / d,
            torsion: 4.0 * self.torsion / d,
            bending: self.bending.map(|b| 4.0 * b / d),
        }
    }

    /// What a pull of 1 adds to the stiffness
    pub(super) fn pulled(long: f64) -> Self {
        Self {
            bending: [36.0 / long, 3.0, 4.0 * long, -long].map(|b| b / 30.0),
            ..Self::default()
        }
    }

    pub(super) fn pulled_by_length(long: f64) -> Self {
        Self {
            bending: [-36.0 / (long * long), 0.0, 4.0, -1.0].map(|b| b / 30.0),
            ..Self::default()
        }
    }

    pub(super) fn apply(&self, u: &Local) -> Local {
        let mut f = [0.0; 12];
        let (pull, twist) = (self.axial * (u[6] - u[0]), self.torsion * (u[9] - u[3]));
        (f[0], f[6], f[3], f[9]) = (-pull, pull, -twist, twist);
        let [a, b, c, d] = self.bending;
        for (v, r, s) in [(1, 5, b), (2, 4, -b)] {
            let across = u[v] - u[v + 6];
            let force = a * across + s * (u[r] + u[r + 6]);
            (f[v], f[v + 6]) = (force, -force);
            f[r] = s * across + c * u[r] + d * u[r + 6];
            f[r + 6] = s * across + d * u[r] + c * u[r + 6];
        }
        f
    }
}

pub(super) fn section(d: f64) -> (f64, f64) {
    use std::f64::consts::PI;
    (PI * d * d / 4.0, PI * d * d * d * d / 64.0)
}

/// Its own axes, the first along the beam.
pub(super) type Axes = [Vec3; 3];

pub(super) fn axes(along_it: Vec3) -> (Axes, f64) {
    let long = length(along_it);
    let x = scale(along_it, 1.0 / long);
    let least = (0..3).fold(0, |a, b| if x[b].abs() < x[a].abs() { b } else { a });
    let mut other = [0.0; 3];
    other[least] = 1.0;
    let y = cross(other, x);
    let y = scale(y, 1.0 / length(y));
    ([x, y, cross(x, y)], long)
}

pub(super) fn to_local(axes: &Axes, u: &Ends) -> Local {
    std::array::from_fn(|i| dot(axes[i % 3], u[i / 3]))
}

pub(super) fn from_local(axes: &Axes, f: &Local) -> Ends {
    std::array::from_fn(|i| {
        let own = &f[3 * i..3 * i + 3];
        add(
            add(scale(axes[0], own[0]), scale(axes[1], own[1])),
            scale(axes[2], own[2]),
        )
    })
}

pub(super) fn work(a: &Ends, b: &Ends) -> f64 {
    a.iter().zip(b).map(|(a, b)| dot(*a, *b)).sum()
}

pub(super) fn sum(a: &Ends, factor: f64, b: &Ends) -> Ends {
    std::array::from_fn(|i| add(a[i], scale(b[i], factor)))
}

/// A bar with the values that all its beams share.
pub(super) struct Bar {
    pub(super) axes: Axes,
    /// Of a beam
    pub(super) long: f64,
    pub(super) beam: Beam,
    pub(super) d: f64,
    /// A bar in a plane of symmetry belongs to both sides.
    pub(super) weight: f64,
}

impl Bar {
    /// Of `beam` times `u`, for a change `by` of the vector along a beam
    pub(super) fn turned(&self, beam: &Beam, by_length: &Beam, u: &Ends, by: Vec3) -> Ends {
        let turn = scale(cross(self.axes[0], by), 1.0 / self.long);
        let apply = |beam: &Beam, u: &Ends| from_local(&self.axes, &beam.apply(&to_local(&self.axes, u)));
        let turned = apply(beam, u).map(|f| cross(turn, f));
        let back = apply(beam, &u.map(|u| cross(turn, u)));
        sum(&sum(&turned, -1.0, &back), dot(self.axes[0], by), &apply(by_length, u))
    }
}
