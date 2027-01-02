//! The lowest natural frequency of a finished part, against what the theory of bars gives.

mod support;

use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, Status};
use topo_core::pool::NativePool;
use topo_core::problem::Material;
use topo_geom::place::{FaceCondition, Per};
use topo_geom::recalculate::{Mass, Recalculation, Swinging};

const YOUNG: f64 = 70_000.0;
const DENSITY: f64 = 2.7e-9;

/// A bar of 1 x `wide` x 20 along z, clamped at z = 0
struct Bar {
    unit: f64,
    wide: f64,
    size: f64,
    /// At its end, and how far beyond it and beside its middle
    mass: Option<(f64, f64, f64)>,
    /// Pulls its end along x; 0 for no force at all.
    force: f64,
    threads: usize,
}

const BAR: Bar = Bar {
    unit: 1.0,
    wide: 1.0,
    size: 0.5,
    mass: None,
    force: 1.0,
    threads: 2,
};

impl Bar {
    /// Coordinates get larger by `unit`, and the material stays as it is in newtons.
    fn frequency(&self) -> f64 {
        let (pool, cancel) = (NativePool::new(self.threads).unwrap(), CancelWord::new());
        let cx = &Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let Self { unit, wide, .. } = *self;
        let size = [unit, wide * unit, 20.0 * unit];
        let bar = open("", &text(&cuboid([0.0; 3], size, 2))).unwrap().surface;
        let end = |at: f64| where_all(&bar, |p| (p[2] - at).abs() < 1e-6 * unit);
        let fixed = FaceCondition::Fixed {
            triangles: end(0.0),
            components: [true; 3],
        };
        let pull = |force: f64| FaceCondition::Force {
            triangles: end(size[2]),
            force: [force, 0.0, 0.0],
            per: Per::Total,
            aim: None,
        };
        let grid = Grid {
            cells: [4, 4, 40],
            size: size.map(|s| s / 4.0),
            origin: [0.0; 3],
        };
        let material = Material {
            young: YOUNG / (unit * unit),
            poisson: 0.3,
        };
        let swinging = Swinging {
            density: DENSITY / unit.powi(4),
            masses: Vec::from_iter(self.mass.map(|(mass, beyond, beside)| Mass {
                // In newtons by lengths and squared seconds
                mass: mass / unit,
                at: [0.5 * size[0], 0.5 * size[1] + beside * unit, size[2] + beyond * unit],
                pull: pull(1.0),
            })),
        };
        let size = self.size * unit;
        let job = Recalculation::new(
            bar.clone(),
            &bar,
            material,
            if self.force == 0.0 {
                vec![fixed]
            } else {
                vec![fixed, pull(self.force)]
            },
            size,
            grid,
            cx,
        )
        .unwrap();
        let mut job = job.once().swinging(swinging);
        let mut before = 0.0;
        while job.step(cx).unwrap() == Status::Running {
            assert!(
                job.fraction() >= before && job.fraction() < 1.0,
                "{before} {}",
                job.fraction()
            );
            before = job.fraction();
        }
        job.take().unwrap().frequency.unwrap()
    }
}

/// From the stiffness against `mass` at the end of the bar and 33/140 of its own
fn with_mass(mass: f64, beyond: f64) -> f64 {
    let (stiff, long) = (YOUNG / 12.0, 20.0f64);
    let soft = long.powi(3) / 3.0 + long * beyond * (long + beyond);
    (stiff / soft / (mass + 33.0 / 140.0 * DENSITY * long)).sqrt() / (2.0 * std::f64::consts::PI)
}

#[test]
fn a_clamped_bar_swings_as_in_theory_in_every_unit_and_with_smaller_cells() {
    // 1.8751² / (2π L²) √(E I / (ρ A)); shear and the clamped end change it by little.
    let exact = 3.5160 / (2.0 * std::f64::consts::PI * 400.0) * (YOUNG / (12.0 * DENSITY)).sqrt();
    let found = BAR.frequency();
    close(found, exact, 0.01);
    close(Bar { unit: 1e-3, ..BAR }.frequency(), found, 1e-6);
    close(Bar { size: 0.25, ..BAR }.frequency(), exact, 0.006);
    // The softer way is against one of the planes, whatever the load does.
    close(Bar { wide: 0.5, ..BAR }.frequency(), 0.5 * exact, 0.01);
    assert_eq!(Bar { threads: 5, ..BAR }.frequency(), found);
}

#[test]
fn a_mass_swings_along_also_beyond_its_faces() {
    let own = 20.0 * DENSITY;
    for beyond in [0.0, 5.0] {
        let found = Bar {
            mass: Some((10.0 * own, beyond, 0.0)),
            ..BAR
        };
        close(found.frequency(), with_mass(10.0 * own, beyond), 0.01);
    }
}

#[test]
fn a_share_of_a_symmetric_part_gives_what_the_whole_does() {
    let mass = |beside: f64| Bar {
        mass: Some((1e-7, 3.0, beside)),
        ..BAR
    };
    // So little beside the middle, the mass leaves only one plane, and the frequency is the same.
    close(mass(0.0).frequency(), mass(1e-4).frequency(), 1e-4);
    // The frequency does not ask for the load.
    close(
        Bar {
            force: 1e3,
            ..mass(0.0)
        }
        .frequency(),
        mass(0.0).frequency(),
        1e-9,
    );
    close(
        Bar {
            force: 0.0,
            ..mass(0.0)
        }
        .frequency(),
        mass(0.0).frequency(),
        1e-9,
    );
}

#[test]
fn a_mass_beside_the_bar_twists_it_too() {
    // Bending and twisting of the square bar add up: L³/(3 E I) + b² L/(G J) with J = 0.1406 a⁴.
    let (mass, beside, long) = (100.0 * 20.0 * DENSITY, 5.0, 20.0f64);
    let soft = (12.0 * long.powi(3) / 3.0 + beside * beside * long * 2.6 / 0.1406) / YOUNG;
    let exact = (1.0 / (soft * mass)).sqrt() / (2.0 * std::f64::consts::PI);
    let found = Bar {
        mass: Some((mass, 0.0, beside)),
        ..BAR
    };
    close(found.frequency(), exact, 0.02);
}
