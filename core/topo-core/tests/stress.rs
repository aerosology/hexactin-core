//! Stress and displacement of the solid part against exact solutions, against the same shape cut out of the grid, and
//! on a grid against the same cells as a free mesh.

mod common;

use common::{MATERIAL, SOLID, corners, index, iterate, points, unloaded};
use topo_core::discretization::{CellKind, Grid, Mesh};
use topo_core::job::{CancelWord, Context, Job, JobError};
use topo_core::opt::{Optimization, Solid};
use topo_core::pool::NativePool;
use topo_core::problem::{Block, Condition, Material, Parameters, Problem, Zone};

fn solid(job: &mut Optimization, steps: usize, threads: usize) -> Option<Solid> {
    try_solid(job, steps, threads).unwrap()
}

fn try_solid(job: &mut Optimization, steps: usize, threads: usize) -> Result<Option<Solid>, JobError> {
    iterate(job, steps).unwrap();
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    job.solid(&cx, 0.5, 0)
}

fn gauss() -> [f64; 2] {
    let half = 0.75f64.sqrt() / 3.0;
    [0.5 - half, 0.5 + half]
}

/// The stresses xx, yy and xy around a round hole of radius 1 in a wide plate that is pulled along x with 1 per area
/// (Kirsch 1898).
fn kirsch(x: f64, y: f64) -> [f64; 3] {
    let (q, angle) = (1.0 / (x * x + y * y), y.atan2(x));
    let ((sin2, cos2), (sin4, cos4)) = ((2.0 * angle).sin_cos(), (4.0 * angle).sin_cos());
    [
        1.0 - q * (1.5 * cos2 + cos4) + 1.5 * q * q * cos4,
        -q * (0.5 * cos2 - cos4) - 1.5 * q * q * cos4,
        -q * (0.5 * sin2 + sin4) + 1.5 * q * q * sin4,
    ]
}

/// With no strain across the plate.
fn von_mises([xx, yy, xy]: [f64; 3]) -> f64 {
    let zz = MATERIAL.poisson * (xx + yy);
    (0.5 * ((xx - yy).powi(2) + (yy - zz).powi(2) + (zz - xx).powi(2)) + 3.0 * xy * xy).sqrt()
}

/// A quarter of the plate, 4 by 4 with `n` cells each; the hole crosses the cells. Returns the mean error along the
/// wall of the hole and the largest stress there.
fn plate(n: usize) -> (f64, f64) {
    let h = 4.0 / n as f64;
    let grid = Grid {
        cells: [n, n, 1],
        size: [h; 3],
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    let mut inside = vec![[0.0f32; 8]; grid.cell_count()];
    points(&grid, [32, 32, 2], |at, [x, y, _], eighth, _| {
        if x * x + y * y >= 1.0 {
            inside[index(grid.cells, at)][eighth] += 1.0 / 256.0;
        }
    });
    for (node, fixed) in problem.fixed.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (i, j) = (node % (n + 1), node / (n + 1) % (n + 1));
        *fixed = [i == 0, j == 0, true];
    }
    for (i, u) in (0..n).flat_map(|i| gauss().map(|u| (i, u))) {
        let along = (i as f64 + u) * h;
        let ([xx, _, xy], [_, yy, yx]) = (kirsch(4.0, along), kirsch(along, 4.0));
        for (cell, axis, force) in [([n - 1, i, 0], 0, [xx, xy]), ([i, n - 1, 0], 1, [yx, yy])] {
            for (c, node) in corners(&grid, cell).into_iter().enumerate() {
                let weight = if c >> (1 - axis) & 1 == 1 { u } else { 1.0 - u };
                for (d, force) in force.into_iter().enumerate().filter(|_| c >> axis & 1 == 1) {
                    problem.load[3 * node + d] += h * h / 4.0 * weight * force;
                }
            }
        }
    }
    let mut job = Optimization::on_cut_grid(&grid, &inside, problem, SOLID, None).unwrap();
    let stress = solid(&mut job, 1, 4).unwrap().stress;
    let (mut error, mut largest) = (0.0, 0.0f64);
    for i in 0..=180 {
        let (y, x) = (f64::from(i) * std::f64::consts::PI / 360.0).sin_cos();
        let at = [x, y].map(|x| ((x / h) as usize).min(n - 1));
        let here: f64 = (0..4)
            .map(|c| {
                let place = [x / h - at[0] as f64, y / h - at[1] as f64];
                let weight = |d: usize| if c >> d & 1 == 1 { place[d] } else { 1.0 - place[d] };
                weight(0) * weight(1) * stress[index([n + 1; 3], [at[0] + (c & 1), at[1] + (c >> 1), 0])]
            })
            .sum();
        error += (here - von_mises(kirsch(x, y))).abs() / 181.0;
        largest = largest.max(here);
    }
    (error, largest)
}

#[test]
fn the_stress_at_a_hole_is_that_of_kirsch() {
    let exact = von_mises(kirsch(0.0, 1.0));
    let results = [16, 32, 64].map(plate);
    assert!(
        results[1].0 < 0.06 * exact && results[2].0 < 0.03 * exact,
        "{results:?}"
    );
    assert!((results[2].1 / exact - 1.0).abs() < 0.05, "{results:?}");
}

/// A bar of 4 × 1 × 1 that bends under a load with the largest stress 1 at its edges, and ν = 0. Returns the largest
/// error by that stress at the nodes between the ends: at an end the cells lie on one side only, and what linear cells
/// get wrong in bending does not cancel out.
fn bending(across: usize, length: f64, load: f64) -> f64 {
    let grid = Grid {
        cells: [4 * across, 2, across],
        size: [length / across as f64, length / 2.0, length / across as f64],
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    problem.material.poisson = 0.0;
    let nodes = grid.cells.map(|c| c + 1);
    for (node, fixed) in problem.fixed.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        // Free to bend across: only one row is held along y and z.
        let (i, j, k) = (node % nodes[0], node / nodes[0] % nodes[1], node / nodes[0] / nodes[1]);
        *fixed = [i == 0, i == 0 && j == 0, i == 0 && k == 0];
    }
    let height = |k: f64| 2.0 * k / across as f64 - 1.0;
    let area = grid.size[1] * grid.size[2] / 4.0;
    for cell in 0..2 * across {
        let at = [4 * across - 1, cell % 2, cell / 2];
        for (y, z) in gauss().into_iter().flat_map(|y| gauss().map(|z| (y, z))) {
            for (c, node) in corners(&grid, at).into_iter().enumerate().filter(|(c, _)| c & 1 == 1) {
                let weight = if c >> 1 & 1 == 1 { y } else { 1.0 - y } * if c >> 2 == 1 { z } else { 1.0 - z };
                problem.load[3 * node] += load * area * weight * height(at[2] as f64 + z);
            }
        }
    }
    let mut job = Optimization::on_grid(&grid, problem, SOLID, None).unwrap();
    let stress = solid(&mut job, 1, 4).unwrap().stress;
    let between = |(node, _): &(usize, &f64)| (1..4 * across).contains(&(node % nodes[0]));
    let errors = stress.iter().enumerate().filter(between).map(|(node, stress)| {
        let exact = height((node / nodes[0] / nodes[1]) as f64).abs();
        (stress / load - exact).abs()
    });
    errors.fold(0.0, f64::max)
}

#[test]
fn a_bent_bar_has_its_largest_stress_at_the_surface_in_every_unit() {
    let errors = [4, 8, 16].map(|across| bending(across, 1.0, 1.0));
    assert!(errors[1] < 0.02 && 1.9 * errors[2] < errors[1], "{errors:?}");
    for (length, load) in [(1e-3, 1.0), (1e3, 1.0), (1.0, 1e6)] {
        let error = bending(8, length, load);
        assert!((error - errors[1]).abs() < 1e-6, "{length} {load}: {error} {errors:?}");
    }
}

/// 24 × 12 × 6 with cells of 1 / `fine`; the load acts on a solid zone at its end.
#[derive(Clone, Copy)]
struct Beam {
    fine: usize,
    length: f64,
    young: f64,
    load: f64,
    penalty: f64,
    epsilon: f64,
}

const BEAM: Beam = Beam {
    fine: 1,
    length: 1.0,
    young: 210.0,
    load: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
};

impl Beam {
    fn grid(&self) -> Grid {
        Grid {
            cells: [24, 12, 6].map(|n| n * self.fine),
            size: [self.length / self.fine as f64; 3],
            origin: [-self.length, 0.0, 0.0],
        }
    }

    fn problem(&self) -> Problem {
        let at = |place: [f64; 3]| [place[0] - 1.0, place[1], place[2]].map(|x| x * self.length);
        let blocks = |min, max| {
            vec![Block {
                min: at(min),
                max: at(max),
            }]
        };
        let conditions = [
            Condition::Fixed {
                blocks: blocks([0.0; 3], [0.0, 12.0, 6.0]),
                components: [true; 3],
            },
            Condition::Load {
                blocks: blocks([24.0, 4.0, 0.0], [24.0, 8.0, 6.0]),
                traction: [0.0, -self.load, 0.0],
            },
            Condition::Zone {
                blocks: blocks([22.0, 4.0, 0.0], [24.0, 8.0, 6.0]),
                zone: Zone::Solid,
            },
        ];
        let material = Material {
            young: self.young,
            poisson: 0.3,
        };
        self.grid().problem(material, &conditions).unwrap()
    }

    fn parameters(&self) -> Parameters {
        Parameters {
            volume_fraction: 0.4,
            penalty: self.penalty,
            epsilon: self.epsilon,
            filter_radius: 1.3 * self.length,
            move_limit: 0.1,
            beta_interval: 15,
            max_iterations: 1000,
            ..SOLID
        }
    }

    fn on_grid(&self) -> Optimization {
        Optimization::on_grid(&self.grid(), self.problem(), self.parameters(), None).unwrap()
    }

    fn mesh(&self) -> Mesh {
        let grid = self.grid();
        let nodes = grid.cells.map(|c| c + 1);
        let point = |n: usize| {
            let at = [n % nodes[0], n / nodes[0] % nodes[1], n / nodes[0] / nodes[1]];
            std::array::from_fn(|d| grid.origin[d] + at[d] as f64 * grid.size[d])
        };
        let cell = |c: usize| {
            let [nx, ny, _] = grid.cells;
            let corners = corners(&grid, [c % nx, c / nx % ny, c / nx / ny]);
            [0, 1, 3, 2, 4, 5, 7, 6].map(|c| corners[c] as u32)
        };
        Mesh {
            points: (0..grid.node_count()).map(point).collect(),
            kinds: vec![CellKind::Hexahedron; grid.cell_count()],
            nodes: (0..grid.cell_count()).flat_map(cell).collect(),
        }
    }

    fn on_mesh(&self) -> Optimization {
        Optimization::on_mesh(&self.mesh(), self.problem(), self.parameters(), None).unwrap()
    }
}

fn largest(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0, |most, x| if x.abs() > most { x.abs() } else { most })
}

fn largest_in(job: &Optimization, solid: &Solid) -> f64 {
    let nodes = job.physical().iter().zip(solid.displacement.as_chunks::<3>().0);
    nodes
        .filter(|(rho, _)| **rho > 0.5)
        .fold(0.0, |most, (_, u)| largest(&[most, largest(u)]))
}

/// The surface of a design crosses its cells. The same shape cut out of the grid has the exact shares of all eighths.
#[test]
fn the_solid_part_is_that_cut_out_of_the_grid() {
    for (fine, steps) in [(1, 60), (1, 150), (2, 60)] {
        let beam = Beam { fine, ..BEAM };
        let (grid, mut job) = (beam.grid(), beam.on_grid());
        let found = solid(&mut job, steps, 4).unwrap();
        let mut inside = vec![[0.0f32; 8]; grid.cell_count()];
        points(&grid, [8; 3], |at, _, eighth, weights| {
            let nodes = corners(&grid, at).into_iter().zip(weights);
            if nodes.map(|(node, weight)| weight * job.physical()[node]).sum::<f64>() > 0.5 {
                inside[index(grid.cells, at)][eighth] += 1.0 / 64.0;
            }
        });
        let mut problem = beam.problem();
        problem.zones.fill(Zone::Free);
        let mut cut = Optimization::on_cut_grid(&grid, &inside, problem, SOLID, None).unwrap();
        let exact = solid(&mut cut, 1, 4).unwrap();
        let bent = largest_in(&job, &found) / largest_in(&job, &exact);
        // At the surface, away from the support and the load.
        let mut ratios = vec![];
        let nodes = grid.cells.map(|c| c + 1);
        for node in (0..grid.node_count()).filter(|n| (3 * fine..21 * fine).contains(&(n % nodes[0]))) {
            for other in [node + nodes[0], node + nodes[0] * nodes[1]] {
                let across = other < grid.node_count() && node / nodes[0] % nodes[1] < grid.cells[1];
                let rho = |n: usize| job.physical()[n];
                if across && (rho(node) > 0.5) != (rho(other) > 0.5) {
                    let t = (0.5 - rho(node)) / (rho(other) - rho(node));
                    let at = |stress: &[f64]| (1.0 - t) * stress[node] + t * stress[other];
                    ratios.push(at(&found.stress) / at(&exact.stress));
                }
            }
        }
        ratios.sort_by(f64::total_cmp);
        let middle = ratios[ratios.len() / 2];
        assert!(
            (bent - 1.0).abs() < 0.01 && (middle - 1.0).abs() < 0.01,
            "{fine} {steps}: {bent} {middle}"
        );
    }
}

#[test]
fn a_grid_and_the_same_cells_as_a_mesh_have_the_same_solid_part() {
    for penalty in [3.0, 2.5] {
        let beam = Beam { penalty, ..BEAM };
        let [grid, mesh] = [beam.on_grid(), beam.on_mesh()].map(|mut job| solid(&mut job, 25, 4).unwrap());
        for (a, b) in [(grid.stress, mesh.stress), (grid.displacement, mesh.displacement)] {
            let most = largest(&a);
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert!((a - b).abs() < 1e-4 * most, "{i}: {a} {b} {most}");
            }
        }
    }
}

#[test]
fn units_scale_the_solid_part() {
    let one = solid(&mut BEAM.on_grid(), 25, 4).unwrap();
    for (length, young, load) in [(1e-3, 1.0, 1.0), (1.0, 1e9, 1.0), (1.0, 1.0, 1e6)] {
        let beam = Beam {
            length,
            young: 210.0 * young,
            load,
            ..BEAM
        };
        for mut job in [beam.on_grid(), beam.on_mesh()] {
            let other = solid(&mut job, 25, 4).unwrap();
            let stress = largest(&other.stress) / largest(&one.stress) / load;
            let bent = largest(&other.displacement) / largest(&one.displacement) * young / load / length;
            assert!(
                (stress - 1.0).abs() < 1e-4 && (bent - 1.0).abs() < 1e-4,
                "{length} {young} {load}: {stress} {bent}"
            );
        }
    }
}

/// After a few iterations hardly anything but the solid zone is dense enough, and nothing links it to the support.
#[test]
fn a_part_in_pieces_does_not_carry_the_load() {
    assert!(solid(&mut BEAM.on_grid(), 2, 4).is_none());
    assert!(solid(&mut BEAM.on_mesh(), 2, 4).is_none());
}

/// Beside a gap below most of the load, all of it still reaches the part.
#[test]
fn a_gap_under_the_load_is_bridged() {
    let largest_with = |gap: Zone| {
        let (grid, mut problem) = (BEAM.grid(), BEAM.problem());
        for (y, z) in (4..8).flat_map(|y| (1..5).map(move |z| (y, z))) {
            for x in [22, 23] {
                problem.zones[index(grid.cells, [x, y, z])] = gap;
            }
        }
        let mut job = Optimization::on_grid(&grid, problem, BEAM.parameters(), None).unwrap();
        let solid = solid(&mut job, 60, 4).unwrap();
        largest_in(&job, &solid)
    };
    let (gap, full) = (largest_with(Zone::Void), largest_with(Zone::Solid));
    assert!((gap / full - 1.0).abs() < 0.1, "{gap} {full}");
}

#[test]
fn the_number_of_threads_does_not_matter() {
    for start in [Beam::on_grid, Beam::on_mesh] {
        let [one, four] = [1, 4].map(|threads| solid(&mut start(&BEAM), 25, threads).unwrap());
        assert!(one.stress == four.stress && one.displacement == four.displacement);
    }
}

/// A large ε helps the design, but not the solid part.
#[test]
fn the_void_of_the_design_does_not_carry_the_solid_part() {
    let soft = Beam { epsilon: 0.02, ..BEAM };
    for mut job in [soft.on_grid(), soft.on_mesh()] {
        assert!(solid(&mut job, 2, 4).is_none());
        assert!(solid(&mut job, 58, 4).is_some());
    }
}

/// On a run that starts at its limit, the solid part comes before the first iteration.
#[test]
fn a_run_can_begin_with_the_solid_part() {
    let mut job = BEAM.on_grid();
    iterate(&mut job, 60).unwrap();
    let go_on = |first: bool, as_mesh: bool| {
        let from = Some(job.state().clone());
        let mut parameters = BEAM.parameters();
        parameters.max_iterations = 60;
        let mut job = if as_mesh {
            Optimization::on_mesh(&BEAM.mesh(), BEAM.problem(), parameters, from).unwrap()
        } else {
            Optimization::on_grid(&BEAM.grid(), BEAM.problem(), parameters, from).unwrap()
        };
        let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        job.step(&cx).unwrap();
        if first {
            assert!(job.solid(&cx, 0.5, 0).unwrap().is_some());
        }
        job.set_max_iterations(1000);
        iterate(&mut job, 3).unwrap();
        job.state().clone()
    };
    for as_mesh in [false, true] {
        assert!(go_on(true, as_mesh) == go_on(false, as_mesh), "{as_mesh}");
    }
}

#[test]
fn a_run_goes_on_as_if_nothing_had_been_solved_in_between() {
    for start in [Beam::on_grid, Beam::on_mesh] {
        for penalty in [3.0, 2.5] {
            let beam = Beam { penalty, ..BEAM };
            let (mut whole, mut parts) = (start(&beam), start(&beam));
            iterate(&mut whole, 20).unwrap();
            for steps in [6, 0, 8] {
                // So early the part is in pieces: the solver may give up on it, which must leave no trace either.
                let solved = try_solid(&mut parts, steps, 4);
                assert!(matches!(solved, Ok(_) | Err(JobError::NotConverged { .. })));
            }
            iterate(&mut parts, 6).unwrap();
            assert!(parts.state() == whole.state() && parts.last() == whole.last());
        }
    }
}

/// What rounding leaves of a load beside its face does not fill the void with material.
#[test]
fn a_load_left_over_from_rounding_makes_nothing_solid() {
    let mut job = BEAM.on_grid();
    iterate(&mut job, 60).unwrap();
    let state = job.state().clone();
    let clean = solid(&mut job, 1, 4).unwrap().displacement;
    let mut problem = BEAM.problem();
    let largest = problem.load.iter().fold(0.0, |most: f64, f| most.max(f.abs()));
    for f in problem.load.iter_mut().filter(|f| **f == 0.0) {
        *f = 1e-15 * largest;
    }
    let mut parameters = BEAM.parameters();
    parameters.max_iterations = 61;
    let mut job = Optimization::on_grid(&BEAM.grid(), problem, parameters, Some(state)).unwrap();
    let rounded = solid(&mut job, 1, 4).unwrap().displacement;
    let most = clean.iter().fold(0.0, |most: f64, u| most.max(u.abs()));
    assert!(clean.iter().zip(&rounded).all(|(a, b)| (a - b).abs() < 1e-4 * most));
}
