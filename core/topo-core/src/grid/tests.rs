//! The operator, the solver and the filter against mechanics and calculus, on grids of every awkward shape.

mod sparse;

use super::*;
use crate::accelerator::{Answer, System};
use crate::gradients::TOLERANCE;
use crate::job::CancelWord;
use crate::pool::NativePool;
use crate::problem::Material;
use std::f64::consts::PI;

const YOUNG: f64 = 70.0;
const POISSON: f64 = 0.3;

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.5,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.0,
    move_limit: 0.02,
    beta_interval: 50,
    beta_max: 128.0,
    max_iterations: 10,
    tolerance: 1e-5,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

fn grid(cells: [usize; 3], size: [f64; 3]) -> Grid {
    Grid {
        cells,
        size,
        origin: [0.0; 3],
    }
}

fn shapes() -> [Grid; 6] {
    [
        grid([8, 12, 8], [0.5; 3]),
        grid([7, 13, 5], [0.5; 3]),
        grid([33, 17, 1], [0.5; 3]),
        grid([12, 9, 6], [0.2, 0.5, 0.9]),
        grid([3, 1, 2], [2.0, 1.0, 1.0]),
        grid([1; 3], [3.0, 2.0, 1.0]),
    ]
}

fn place(grid: &Grid, node: usize) -> [f64; 3] {
    let [nx, ny, _] = grid.cells.map(|c| c + 1);
    let at = [node % nx, node / nx % ny, node / nx / ny];
    std::array::from_fn(|d| at[d] as f64 * grid.size[d])
}

fn everywhere(grid: &Grid, f: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<f64> {
    (0..grid.node_count()).flat_map(|n| f(place(grid, n))).collect()
}

fn noise(count: usize, seed: usize) -> Vec<f64> {
    (0..count)
        .map(|i| ((i * 7919 + seed * 104_729) % 1009) as f64 / 1008.0)
        .collect()
}

fn cubes(grid: &Grid, fixed: Vec<bool>, change: impl FnOnce(&mut Parameters)) -> Cubes {
    let material = Material {
        young: YOUNG,
        poisson: POISSON,
    };
    let problem = Problem {
        fixed,
        ..Problem::new(material, grid.cell_count(), 0).unwrap()
    };
    let mut parameters = PARAMETERS;
    change(&mut parameters);
    Cubes::new(grid, None, None, &problem, &parameters, &[[None; 3]]).unwrap()
}

fn free(grid: &Grid) -> Cubes {
    cubes(grid, vec![false; 3 * grid.node_count()], |_| ())
}

fn clamped(grid: &Grid) -> Vec<bool> {
    everywhere(grid, |x| [if x[0] == 0.0 { 1.0 } else { 0.0 }; 3])
        .iter()
        .map(|f| *f == 1.0)
        .collect()
}

fn with_threads<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let pool = NativePool::new(threads).unwrap();
    let cancel = CancelWord::new();
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    a.iter().zip(b).fold(0.0, |most, (a, b)| most.max((a - b).abs()))
}

fn forces(on: &Cubes, cx: &Context<'_>, u: &[f64]) -> Vec<f64> {
    let (mut padded, mut f) = (field(0.0, on.layout.len).unwrap(), field(0.0, on.layout.len).unwrap());
    for (c, padded) in padded.iter_mut().enumerate() {
        on.layout.gather(cx.pool, 3, c, on.stiffness, u, padded);
    }
    on.elasticity.apply(cx.pool, &on.layout, &on.density, &padded, &mut f);
    let mut out = vec![0.0; u.len()];
    for (c, f) in f.iter().enumerate() {
        on.layout.scatter(cx.pool, 3, c, 1.0, f, &mut out, false);
    }
    out
}

#[test]
fn a_rigid_motion_needs_no_force() {
    for grid in shapes() {
        with_threads(2, |cx| {
            let mut on = free(&grid);
            on.set_density(cx, &noise(grid.node_count(), 1)).unwrap();
            let motion = everywhere(&grid, |[x, y, z]| {
                [1.0 - 0.3 * y + 0.2 * z, 2.0 + 0.3 * x - 0.5 * z, 0.5 * y - 0.2 * x]
            });
            let f = forces(&on, cx, &motion);
            assert!(f.iter().all(|f| f.abs() < 1e-11 * YOUNG), "{grid:?}");
        });
    }
}

/// Under a constant strain the solid box has no force inside, and stress times area on the surface.
#[test]
fn a_constant_strain_gives_the_stress_of_hookes_law() {
    let strain = [[1e-2, 3e-3, -2e-3], [3e-3, -4e-3, 5e-3], [-2e-3, 5e-3, 2e-2]];
    let (lambda, mu) = (
        YOUNG * POISSON / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON)),
        YOUNG / (2.0 * (1.0 + POISSON)),
    );
    let trace = strain[0][0] + strain[1][1] + strain[2][2];
    let stress = |a: usize, b: usize| 2.0 * mu * strain[a][b] + if a == b { lambda * trace } else { 0.0 };
    for grid in shapes() {
        with_threads(2, |cx| {
            let mut on = free(&grid);
            on.set_density(cx, &vec![1.0; grid.node_count()]).unwrap();
            let u = everywhere(&grid, |x| std::array::from_fn(|r| dot(&strain[r], &x)));
            let f = forces(&on, cx, &u);
            let length = [0, 1, 2].map(|d| grid.cells[d] as f64 * grid.size[d]);
            let volume: f64 = length.iter().product();
            for d in 0..3 {
                for c in 0..3 {
                    // What the sides next to this end add cancels out: opposite sides carry opposite forces.
                    let on_end: f64 = (0..grid.node_count())
                        .filter(|n| place(&grid, *n)[d] > length[d] - 0.5 * grid.size[d])
                        .map(|n| f[3 * n + c])
                        .sum();
                    let area = volume / length[d];
                    assert!(
                        (on_end - stress(d, c) * area).abs() < 1e-12 * YOUNG * area,
                        "{grid:?} {d} {c}"
                    );
                }
            }
            for n in 0..grid.node_count() {
                let x = place(&grid, n);
                if (0..3).all(|d| x[d] > 0.0 && x[d] < length[d] - 0.5 * grid.size[d]) {
                    assert!((0..3).all(|c| f[3 * n + c].abs() < 1e-12 * YOUNG), "{grid:?} {x:?}");
                }
            }
            let mut unused = vec![0.0; grid.node_count()];
            let energy = on.add_energy(cx, 0.0, &u, &u, &mut unused).unwrap();
            let exact: f64 = (0..9).map(|i| stress(i / 3, i % 3) * strain[i / 3][i % 3]).sum::<f64>() * volume;
            assert!((energy / exact - 1.0).abs() < 1e-12);
        });
    }
}

#[test]
fn the_operator_and_the_preconditioner_are_symmetric() {
    for grid in shapes() {
        with_threads(2, |cx| {
            let mut on = cubes(&grid, clamped(&grid), |_| ());
            on.set_density(cx, &noise(grid.node_count(), 1)).unwrap();
            on.update_grids(cx).unwrap();
            on.multigrid.step_once();
            let (a, b) = (noise(3 * grid.node_count(), 2), noise(3 * grid.node_count(), 3));
            let (ab, ba) = (dot(&a, &forces(&on, cx, &b)), dot(&b, &forces(&on, cx, &a)));
            assert!((ab / ba - 1.0).abs() < 1e-13, "{grid:?}");

            let single = |values: &[f64]| {
                let mut wide = field(0.0, on.layout.len).unwrap();
                for (c, wide) in wide.iter_mut().enumerate() {
                    on.layout.gather(cx.pool, 3, c, 1.0, values, wide);
                }
                on.held.clear(&mut wide);
                let mut to = field(0.0f32, on.layout.len).unwrap();
                convert(cx.pool, slices(&wide), slices_mut(&mut to), |x| x as f32);
                to
            };
            let (a, b) = (single(&a), single(&b));
            let mut times = |a: &Field<f32>, b: &Field<f32>| -> f64 {
                let x = on.multigrid.solve(cx.pool, &on.density32, a);
                x.iter()
                    .flatten()
                    .zip(b.iter().flatten())
                    .map(|(x, b)| f64::from(*x) * f64::from(*b))
                    .sum()
            };
            let (ab, ba, aa) = (times(&a, &b), times(&b, &a), times(&a, &a));
            assert!((ab - ba).abs() < 1e-5 * aa && aa > 0.0, "{grid:?}: {ab} {ba} {aa}");
        });
    }
}

/// Struts in void as at the end of an optimization, which the coarser cells are too stiff for.
#[test]
fn two_steps_on_the_coarser_grids_save_iterations_for_struts() {
    let grid = grid([48, 32, 32], [0.5; 3]);
    let is_solid = |x: [f64; 3]| x.iter().filter(|x| (2.0 * **x) as usize % 32 <= 8).count() >= 2;
    let density: Vec<f64> = (0..grid.node_count())
        .map(|n| f64::from(u8::from(is_solid(place(&grid, n)))))
        .collect();
    let load = everywhere(&grid, |x| {
        [0.0, 0.0, if x[0] == 24.0 && is_solid(x) { 1.0 } else { 0.0 }]
    });
    let solve = |threads: usize, once: bool| {
        with_threads(threads, |cx| {
            let mut on = cubes(&grid, clamped(&grid), |_| ());
            if once {
                on.multigrid.step_once();
            }
            on.set_density(cx, &density).unwrap();
            let mut u = vec![0.0; load.len()];
            (on.solve(cx, TOLERANCE, &load, &mut u).unwrap(), u)
        })
    };
    let (one, three, (many, _)) = (solve(1, false), solve(3, false), solve(3, true));
    assert!(one == three, "threads change the result");
    assert!(2 * one.0 < many, "{} {many}", one.0);
}

/// A bar under tension with free sides: u is linear, whatever the grid.
#[test]
fn a_bar_under_tension_stretches_as_in_the_book() {
    for grid in shapes() {
        let length = [0, 1, 2].map(|d| grid.cells[d] as f64 * grid.size[d]);
        let pull = 0.7;
        let exact = everywhere(&grid, |x| {
            [x[0], -POISSON * x[1], -POISSON * x[2]].map(|x| pull / YOUNG * x)
        });
        // Symmetry planes at x = 0, y = 0 and z = 0 hold it without stress.
        let fixed: Vec<bool> = everywhere(&grid, |x| x.map(|x| if x == 0.0 { 1.0 } else { 0.0 }))
            .iter()
            .map(|f| *f == 1.0)
            .collect();
        with_threads(3, |cx| {
            let mut on = cubes(&grid, fixed, |_| ());
            on.set_density(cx, &vec![1.0; grid.node_count()]).unwrap();
            let side = grid.size[1] * grid.size[2] / 4.0;
            let share = |x: f64, d: usize| {
                if x == 0.0 || x > length[d] - 0.5 * grid.size[d] {
                    1.0
                } else {
                    2.0
                }
            };
            let load = everywhere(&grid, |x| {
                let end = x[0] > length[0] - 0.5 * grid.size[0];
                [
                    if end {
                        pull * side * share(x[1], 1) * share(x[2], 2)
                    } else {
                        0.0
                    },
                    0.0,
                    0.0,
                ]
            });
            // Two load cases at once, the second one twice as large
            let both = [load.clone(), load.iter().map(|f| 2.0 * f).collect()].concat();
            let mut u = vec![0.0; both.len()];
            let iterations = on.solve(cx, TOLERANCE, &both, &mut u).unwrap();
            assert!(iterations <= 20, "{grid:?}: {iterations} iterations");
            let size = pull / YOUNG * length[0];
            let (one, two) = u.split_at(load.len());
            assert!(largest_difference(one, &exact) < 1e-7 * size, "{grid:?}");
            assert!(largest_difference(two, &exact.iter().map(|x| 2.0 * x).collect::<Vec<_>>()) < 2e-7 * size);
            // Solved already: the start vector is the solution.
            assert!(on.solve(cx, TOLERANCE, &both, &mut u).unwrap() <= 1);
        });
    }
}

#[test]
fn a_larger_tolerance_ends_earlier_and_close_to_the_solution() {
    let grid = grid([16, 8, 8], [0.25; 3]);
    let load = everywhere(&grid, |x| [0.0, 0.0, if x[0] == 4.0 { -1.0 } else { 0.0 }]);
    with_threads(4, |cx| {
        let mut on = cubes(&grid, clamped(&grid), |_| ());
        on.set_density(cx, &vec![1.0; grid.node_count()]).unwrap();
        let mut solve = |tolerance| {
            let mut u = vec![0.0; load.len()];
            (on.solve(cx, tolerance, &load, &mut u).unwrap(), u)
        };
        let ((many, exact), (few, close)) = (solve(TOLERANCE), solve(1e-4));
        assert!(few < many, "{few} {many}");
        let size = largest_difference(&exact, &vec![0.0; exact.len()]);
        let off = largest_difference(&close, &exact) / size;
        assert!(off > 1e-8 && off < 1e-3, "{off}");
    });
}

#[test]
fn what_moves_the_part_is_known_from_its_movement() {
    for (unit, grid) in [(1.0, 0), (1e3, 0), (1.0, 2), (1.0, 3)].map(|(unit, n)| (unit, shapes()[n])) {
        let size = grid.size.map(|h| h * unit);
        let grid = Grid { size, ..grid };
        let fixed = clamped(&grid);
        let springs: Vec<f64> = noise(fixed.len(), 2)
            .iter()
            .map(|x| (x - 0.8).max(0.0) * YOUNG * unit)
            .collect();
        let problem = Problem {
            fixed: fixed.clone(),
            springs,
            ..Problem::new(
                Material {
                    young: YOUNG,
                    poisson: POISSON,
                },
                grid.cell_count(),
                0,
            )
            .unwrap()
        };
        let mut on = Cubes::new(&grid, None, None, &problem, &PARAMETERS, &[[None; 3]]).unwrap();
        with_threads(4, |cx| {
            on.set_density(cx, &noise(grid.node_count(), 1)).unwrap();
            let load = noise(fixed.len(), 3);
            let [mut u, mut left, mut force] = [(); 3].map(|()| vec![0.0; load.len()]);
            on.solve_roughly(cx, 1.0, &load, &mut u, &mut left).unwrap();
            on.multiply(cx, &u, &mut force);
            for (i, force) in force.iter().enumerate() {
                let known = if fixed[i] { 0.0 } else { load[i] - left[i] };
                assert!((force - known).abs() < 1e-9, "{unit} {i} {force} {known}");
            }
        });
    }
}

/// As thin struts of a finished part gave: then the method smooths too much, and no longer comes closer.
#[test]
fn estimates_that_are_too_low_are_raised() {
    let grid = grid([16, 8, 8], [0.25; 3]);
    let load = everywhere(&grid, |x| [0.0, 0.0, if x[0] == 4.0 { -1.0 } else { 0.0 }]);
    with_threads(4, |cx| {
        let mut on = cubes(&grid, clamped(&grid), |_| ());
        on.set_density(cx, &vec![1.0; grid.node_count()]).unwrap();
        let (mut before, mut after) = (vec![0.0; load.len()], vec![0.0; load.len()]);
        let known = on.solve(cx, TOLERANCE, &load, &mut before).unwrap();
        on.multigrid.scale_estimates(0.3);
        let iterations = on.solve(cx, TOLERANCE, &load, &mut after).unwrap();
        assert!(iterations <= 3 * known, "{known} {iterations}");
        let size = largest_difference(&before, &vec![0.0; before.len()]);
        assert!(largest_difference(&before, &after) < 1e-6 * size);
    });
}

/// For a clamped bar of 2n × n × n cells under shear.
fn iterations(n: usize, density: impl Fn([f64; 3]) -> f64) -> usize {
    let grid = grid([2 * n, n, n], [1.0 / n as f64; 3]);
    with_threads(4, |cx| {
        let mut on = cubes(&grid, clamped(&grid), |_| ());
        let density: Vec<f64> = (0..grid.node_count()).map(|node| density(place(&grid, node))).collect();
        on.set_density(cx, &density).unwrap();
        let load = everywhere(&grid, |x| [0.0, 0.0, if x[0] > 1.99 { -1.0 } else { 0.0 }]);
        on.solve(cx, TOLERANCE, &load, &mut vec![0.0; load.len()]).unwrap()
    })
}

#[test]
fn the_solver_needs_no_more_iterations_on_a_finer_grid() {
    let [coarse, fine] = [8, 32].map(|n| iterations(n, |x| 0.6 + 0.3 * (4.0 * x[0]).sin() * (5.0 * x[1]).cos()));
    assert!(coarse <= 15 && fine <= coarse + 2, "{coarse} {fine}");
}

/// Bars in a void a million times softer, as at the end of an optimization. Here the iterations do grow with the grid;
/// the test keeps them from growing further.
#[test]
fn the_solver_copes_with_material_in_a_void() {
    let near = |x: f64| (x * 2.0).fract() < 0.3;
    let bars = |x: [f64; 3]| f64::from(near(x[1]) || (near(x[0]) && near(x[2])));
    let [coarse, fine] = [8, 24].map(|n| iterations(n, bars));
    assert!(coarse <= 18 && fine <= 70, "{coarse} {fine}");
}

/// Small solid bodies in a nearly empty part, as the rings of screws at the start of a run with little material.
#[test]
fn the_solver_copes_with_small_bodies_in_little_material() {
    let near = |x: f64| (x * 3.0).fract() < 0.25;
    let bodies = |x: [f64; 3]| if x.into_iter().all(near) { 1.0 } else { 0.02 };
    // 190 with two steps on the first two of the coarser levels only
    let fine = iterations(48, bodies);
    assert!(fine <= 120, "{fine}");
}

/// The displacement of the end and the iterations of a part of even density that is held at one end and bent at the other
fn bent(cells: [usize; 3], density: f64, tolerance: f64) -> Result<(f64, usize), JobError> {
    let grid = grid(cells, [1.0; 3]);
    let end = cells[0] as f64;
    let share = 1.0 / ((cells[1] + 1) * (cells[2] + 1)) as f64;
    let load = everywhere(&grid, |x| [0.0, 0.0, if x[0] == end { share } else { 0.0 }]);
    with_threads(4, |cx| {
        let mut on = cubes(&grid, clamped(&grid), |_| ());
        on.set_density(cx, &vec![density; grid.node_count()]).unwrap();
        let mut u = vec![0.0; load.len()];
        let iterations = on.solve(cx, tolerance, &load, &mut u)?;
        Ok((u[u.len() - 1], iterations))
    })
}

/// Where the matrices of the coarser grids lose what a slender part resists bending, the iterations grow a hundredfold, or
/// there is no end.
#[test]
fn the_solver_copes_with_slender_parts() {
    for (cells, most) in [([300, 4, 4], 10), ([1040, 4, 4], 20), ([200, 120, 1], 60)] {
        let (moved, iterations) = bent(cells, 1.0, TOLERANCE).unwrap();
        assert!(iterations <= most, "{cells:?}: {iterations}");
        if cells[1] == 4 {
            // Cells without bending of their own are 3 % too stiff, four across the thickness.
            let book = (cells[0] as f64).powi(3) / (3.0 * YOUNG * 4f64.powi(4) / 12.0);
            assert!((moved / book - 0.967).abs() < 2e-3, "{cells:?}: {}", moved / book);
        }
    }
}

/// A bar 2000 times as long as thick: double precision is not enough, and the residual does not show it.
#[test]
fn a_wrong_solution_is_refused() {
    // With the largest tolerance that a job may ask for, the work still agrees well enough.
    for cells in [[1040, 4, 4], [500, 200, 1]] {
        bent(cells, 0.5, 1e-5).unwrap();
    }
    let result = bent([4000, 8, 2], 0.5, TOLERANCE);
    assert!(matches!(result, Err(JobError::NotConverged { .. })), "{result:?}");
}

#[test]
fn the_graphics_card_takes_two_steps_on_two_levels_only() {
    let on = cubes(&grid([64; 3], [1.0; 3]), vec![false; 3 * 65 * 65 * 65], |_| ());
    let twice: Vec<bool> = on.multigrid.grids().iter().map(|grid| grid.twice).collect();
    assert_eq!(twice, [false, true, true, false, false]);
}

#[test]
fn a_load_on_a_fixed_place_does_nothing() {
    let grid = grid([6, 4, 4], [1.0; 3]);
    let fixed = clamped(&grid);
    let solve = |on_fixed: f64| {
        with_threads(1, |cx| {
            let mut on = cubes(&grid, fixed.clone(), |_| ());
            on.set_density(cx, &vec![1.0; grid.node_count()]).unwrap();
            let mut load = everywhere(&grid, |x| [0.0, if x[0] == 6.0 { 1.0 } else { 0.0 }, 0.0]);
            for (load, fixed) in load.iter_mut().zip(&fixed) {
                *load += if *fixed { on_fixed } else { 0.0 };
            }
            let mut u = vec![0.0; load.len()];
            on.solve(cx, TOLERANCE, &load, &mut u).unwrap();
            u
        })
    };
    assert_eq!(solve(1e3), solve(0.0));
}

#[test]
fn what_nothing_holds_is_reported() {
    let grid = grid([6, 4, 4], [1.0; 3]);
    with_threads(1, |cx| {
        // Held at one node only, the part can turn.
        let mut fixed = vec![false; 3 * grid.node_count()];
        fixed[..3].fill(true);
        let mut on = cubes(&grid, fixed, |_| ());
        on.set_density(cx, &vec![1.0; grid.node_count()]).unwrap();
        let load = everywhere(&grid, |x| [0.0, 0.0, if x[0] == 6.0 { 1.0 } else { 0.0 }]);
        let result = on.solve(cx, TOLERANCE, &load, &mut vec![0.0; load.len()]);
        assert!(matches!(result, Err(JobError::NotConverged { .. })), "{result:?}");
    });
}

#[test]
fn the_derivative_of_the_energy_is_its_slope() {
    for penalty in [3.0, 1.0, 2.5] {
        let grid = grid([5, 3, 2], [0.5, 1.0, 0.7]);
        with_threads(2, |cx| {
            let nodes = grid.node_count();
            let mut on = cubes(&grid, clamped(&grid), |p| p.penalty = penalty);
            let (u, v) = (noise(3 * nodes, 1), noise(3 * nodes, 2));
            let density: Vec<f64> = noise(nodes, 3).iter().map(|x| 0.2 + 0.6 * x).collect();
            let direction = noise(nodes, 4);
            on.set_density(cx, &density).unwrap();
            let mut derivative = vec![1.0; nodes];
            on.add_energy(cx, -2.0, &u, &v, &mut derivative).unwrap();
            let slope = dot(&derivative, &direction) - direction.iter().sum::<f64>();
            let mut energy = |step: f64| {
                let moved: Vec<f64> = density.iter().zip(&direction).map(|(x, d)| x + step * d).collect();
                on.set_density(cx, &moved).unwrap();
                on.add_energy(cx, 0.0, &u, &v, &mut vec![0.0; nodes]).unwrap()
            };
            let difference = -2.0 * (energy(1e-4) - energy(-1e-4)) / 2e-4;
            assert!(
                (slope / difference - 1.0).abs() < 1e-6,
                "{penalty}: {slope} {difference}"
            );
        });
    }
}

/// The fast way for the exponent 3 and the stored stiffness for all others are two programs for the same formula.
#[test]
fn both_ways_to_the_stiffness_agree() {
    let grid = grid([9, 4, 3], [1.0; 3]);
    with_threads(2, |cx| {
        let load = everywhere(&grid, |x| [0.0, if x[0] == 9.0 { 1.0 } else { 0.0 }, 0.0]);
        let solve = |penalty: f64| {
            let mut on = cubes(&grid, clamped(&grid), |p| p.penalty = penalty);
            on.set_density(cx, &noise(grid.node_count(), 5)).unwrap();
            let mut u = vec![0.0; load.len()];
            let iterations = on.solve(cx, TOLERANCE, &load, &mut u).unwrap();
            (dot(&u, &load), iterations)
        };
        let ((fast, a), (stored, b)) = (solve(3.0), solve(3.0f64.next_up()));
        assert!((fast / stored - 1.0).abs() < 1e-9 && a == b, "{fast} {stored} {a} {b}");
    });
}

#[test]
fn the_filter_keeps_constants_and_volume_and_is_symmetric() {
    for grid in shapes() {
        for radius in [0.1, 0.8, 5.0] {
            with_threads(2, |cx| {
                let mut on = cubes(&grid, vec![false; 3 * grid.node_count()], |p| p.filter_radius = radius);
                let (cells, nodes) = (grid.cell_count(), grid.node_count());
                let mut constant = vec![0.0; nodes];
                on.filter(cx, &vec![0.4; cells], &mut constant).unwrap();
                assert!(constant.iter().all(|x| (x - 0.4).abs() < 1e-8), "{grid:?} {radius}");

                let (a, b) = (noise(cells, 1), noise(nodes, 2));
                let (mut fa, mut between, mut fb) = (vec![0.0; nodes], vec![0.0; nodes], vec![0.0; cells]);
                on.filter(cx, &a, &mut fa).unwrap();
                on.filter_transposed(cx, &b, &mut between, &mut fb).unwrap();
                assert!((dot(&fa, &b) / dot(&a, &fb) - 1.0).abs() < 1e-8, "{grid:?} {radius}");
                let volume = dot(on.volume_shares(), &fa);
                let mean = a.iter().sum::<f64>() / cells as f64;
                assert!((volume - mean).abs() < 1e-8, "{grid:?} {radius}: {volume} {mean}");
            });
        }
    }
}

/// On a bar of length 1 the filter equation turns cos πx into cos πx / (1 + R²π²).
#[test]
fn the_filter_converges_to_the_exact_solution() {
    let radius = 0.3;
    let error = |n: usize| {
        let h = 1.0 / n as f64;
        let grid = grid([n, 2, 1], [h, 0.3, 0.2]);
        with_threads(2, |cx| {
            let mut on = cubes(&grid, vec![false; 3 * grid.node_count()], |p| p.filter_radius = radius);
            // The mean of each cell
            let primitive = |i: usize| (PI * i as f64 * h).sin() / PI;
            let cells: Vec<f64> = (0..2 * n)
                .map(|c| (primitive(c % n + 1) - primitive(c % n)) / h)
                .collect();
            let mut nodes = vec![0.0; grid.node_count()];
            on.filter(cx, &cells, &mut nodes).unwrap();
            let exact: Vec<f64> = (0..grid.node_count())
                .map(|n| (PI * place(&grid, n)[0]).cos() / (1.0 + radius * radius * PI * PI))
                .collect();
            largest_difference(&nodes, &exact)
        })
    };
    let (coarse, fine) = (error(16), error(32));
    assert!(fine < 1e-3 && (3.5..4.5).contains(&(coarse / fine)), "{coarse} {fine}");
}

#[test]
fn a_node_is_inside_when_all_its_cells_are() {
    let on = free(&grid([3, 2, 1], [1.0; 3]));
    // The cells with x < 2: of their nodes those at x = 2 also belong to others.
    let inside = on.nodes_inside(&|cell| cell % 3 < 2).unwrap();
    assert!(inside.iter().enumerate().all(|(n, inside)| *inside == (n % 4 < 2)));
}

/// A graphics card that fails at the `fails_at`-th question and answers nonsense before.
struct Broken {
    fails_at: usize,
    asked: usize,
}

impl Accelerator for Broken {
    fn set(&mut self, _system: &System<'_>) -> bool {
        true
    }

    fn solve(&mut self, r: &Field<f32>, x: &mut Field<f32>, _goal: f64, _reduction: f64) -> Option<Answer> {
        self.asked += 1;
        x.clone_from(r);
        let answer = Answer {
            length: 1.0 / self.asked as f64,
            iterations: 3,
        };
        (self.asked < self.fails_at).then_some(answer)
    }
}

#[test]
fn a_broken_graphics_card_does_not_change_the_solution() {
    let grid = grid([8, 12, 8], [0.5; 3]);
    let f = everywhere(&grid, |x| if x[0] == 4.0 { [0.0, 1.0, 0.0] } else { [0.0; 3] });
    let solve = |device: Option<Broken>| {
        with_threads(2, |cx| {
            let mut on = cubes(&grid, clamped(&grid), |_| ());
            if let Some(device) = device {
                on.accelerate(Box::new(device));
            }
            on.set_density(cx, &noise(grid.node_count(), 1)).unwrap();
            let mut u = vec![0.0; f.len()];
            on.solve(cx, TOLERANCE, &f, &mut u).unwrap();
            u
        })
    };
    let right = solve(None);
    let size = right.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
    for fails_at in [1, 2, 4, 100] {
        let u = solve(Some(Broken { fails_at, asked: 0 }));
        assert!(largest_difference(&u, &right) < 1e-7 * size, "{fails_at}");
    }
}

/// A cantilever in one layer of cells with a hole that cuts them, held at its nodes or over its end, on springs below.
struct Layered {
    grid: Grid,
    inside: Vec<[f32; 8]>,
    problem: Problem,
}

fn layered(unit: f64, flat: bool, over_faces: bool) -> Layered {
    let cells = [90, 70, 1];
    let grid = grid(cells, [0.5 * unit, 0.5 * unit, 0.7 * unit]);
    let material = Material {
        young: YOUNG,
        poisson: POISSON,
    };
    let mut problem = Problem::new(material, grid.cell_count(), grid.node_count()).unwrap();
    problem.springs = vec![0.0; 3 * grid.node_count()];
    for node in 0..grid.node_count() {
        let [x, y, z] = place(&grid, node).map(|x| x / unit);
        let node = 3 * node;
        problem.fixed[node + 2] = flat;
        if x == 0.0 && !over_faces {
            problem.fixed[node..node + 3].fill(true);
        }
        if x == 45.0 {
            problem.load[node] = 0.2;
            problem.load[node + 1] = -1.0;
            problem.load[node + 2] = if z == 0.0 { -0.1 } else { 0.1 };
        }
        if y == 0.0 {
            problem.springs[node + 1] = 0.01 * YOUNG * unit;
        }
    }
    let mut inside = vec![[1.0; 8]; grid.cell_count()];
    for (cell, shares) in inside.iter_mut().enumerate() {
        let [i, j, _] = crate::discretization::place(cells, cell);
        for (eighth, share) in shares.iter_mut().enumerate() {
            let x = 0.5 * i as f64 + 0.125 + 0.25 * (eighth & 1) as f64 - 20.0;
            let y = 0.5 * j as f64 + 0.125 + 0.25 * (eighth >> 1 & 1) as f64 - 15.0;
            *share = (4.0 * (x.hypot(y) - 6.0)).clamp(0.0, 1.0) as f32;
        }
        if i == 0 && over_faces {
            // Halfway into the cell
            let along = |a: usize, b: usize, d: usize| if a >> d & 1 == b >> d & 1 { 1.0 / 3.0 } else { 1.0 / 6.0 };
            let matrix = |(a, b)| 0.25 * 0.35 * unit * unit * along(a, b, 1) * along(a, b, 2);
            problem.face_springs.push(crate::problem::FaceSpring {
                cell,
                shape: crate::problem::PAIRS.map(matrix),
                stiffness: [f64::INFINITY, f64::INFINITY, 30.0 / unit],
            });
        }
    }
    Layered { grid, inside, problem }
}

impl Layered {
    fn cubes(&self, unit: f64, penalty: f64) -> Cubes {
        let parameters = Parameters {
            penalty,
            filter_radius: 1.3 * unit,
            ..PARAMETERS
        };
        Cubes::new(
            &self.grid,
            Some(&self.inside),
            None,
            &self.problem,
            &parameters,
            &[[None; 3]],
        )
        .unwrap()
    }

    /// Void in many places, and the same on both planes
    fn density(&self) -> Vec<f64> {
        let plane = self.grid.node_count() / 2;
        let all = noise(plane, 5).into_iter().map(|x| (2.0 * x - 0.8).clamp(0.0, 1.0));
        all.clone().chain(all).collect()
    }
}

#[test]
fn a_single_layer_is_solved_directly_and_as_exactly() {
    for (unit, flat, over_faces, penalty) in [
        (1.0, false, false, 3.0),
        (1.0, true, false, 2.5),
        (1.0, false, true, 3.0),
        (1e-3, true, true, 3.0),
    ] {
        let case = layered(unit, flat, over_faces);
        let solve = |threads: usize, directly: bool| {
            with_threads(threads, |cx| {
                let mut on = case.cubes(unit, penalty);
                on.sheet.take_if(|_| !directly);
                let mut solve = |density: &[f64]| {
                    on.set_density(cx, density).unwrap();
                    let mut u = vec![0.0; case.problem.load.len()];
                    let iterations = on.solve(cx, TOLERANCE, &case.problem.load, &mut u).unwrap();
                    assert!(on.on_grids != directly);
                    (iterations, u)
                };
                let density = case.density();
                let first = solve(&density);
                solve(&vec![1.0; density.len()]);
                let again = solve(&density);
                // The multigrid method goes on with its estimates of the eigenvalues, which shifts the iterations a little.
                assert!(if directly {
                    again == first
                } else {
                    again.0 <= first.0 + first.0 / 5
                });
                first
            })
        };
        let ((few, one), (_, three), (many, other)) = (solve(1, true), solve(3, true), solve(3, false));
        assert!(one == three, "threads change the result");
        assert!(few <= 5 && many > 8, "{few} {many}");
        let most = largest_difference(&one, &vec![0.0; one.len()]);
        let difference = largest_difference(&one, &other) / most;
        assert!(difference < 2e-7, "{unit} {flat} {over_faces}: {difference}");
    }
}

/// A load across the layer, a spring on one plane, a density or a cell that differ between the planes: one plane cannot
/// stand for both.
#[test]
fn a_layer_whose_planes_move_differently_is_solved_as_a_whole() {
    let spoilers: [fn(&mut Layered, &mut Vec<f64>); 4] = [
        |case, _| {
            let last = case.problem.load.len() - 1;
            case.problem.load[last] += 1e-3;
        },
        |case, _| case.problem.springs[3 * 40 + 1] *= 1.1,
        |_, density| density[70] += 1e-3,
        |case, _| case.inside[89][0] = 0.9,
    ];
    for (n, spoil) in spoilers.into_iter().enumerate() {
        let mut case = layered(1.0, false, false);
        let mut density = case.density();
        spoil(&mut case, &mut density);
        with_threads(3, |cx| {
            let solve = |directly: bool| {
                let mut on = case.cubes(1.0, 3.0);
                on.sheet.take_if(|_| !directly);
                on.set_density(cx, &density).unwrap();
                let mut u = vec![0.0; case.problem.load.len()];
                on.solve(cx, TOLERANCE, &case.problem.load, &mut u).unwrap();
                assert!(on.on_grids, "{n}");
                u
            };
            assert!(solve(true) == solve(false), "{n}");
        });
    }
}

#[test]
fn a_filter_of_a_single_layer_is_solved_directly_and_as_exactly() {
    let case = layered(1.0, false, false);
    with_threads(2, |cx| {
        let solve = |directly: bool| {
            let Cubes {
                mut filter,
                shares,
                layout,
                ..
            } = case.cubes(1.0, 3.0);
            // Also what differs between the planes, as derivatives do; 0 for nodes without a cell
            let of_part = shares.iter().zip(noise(shares.len(), 3));
            let node: Vec<f64> = of_part.map(|(share, x)| if *share > 0.0 { x } else { 0.0 }).collect();
            filter.forget_factors(!directly);
            layout.gather(cx.pool, 1, 0, 1.0, &node, filter.right_hand_side());
            let mut x = vec![0.0; layout.len];
            let iterations = filter.solve(cx, &mut x).unwrap();
            let mut cell = vec![0.0; case.grid.cell_count()];
            filter.spread(cx.pool, &x, &mut cell);
            (iterations, cell)
        };
        let ((few, direct), (many, other)) = (solve(true), solve(false));
        assert!(few <= 4 && many > few, "{few} {many}");
        let most = largest_difference(&other, &vec![0.0; other.len()]);
        assert!(largest_difference(&direct, &other) < 1e-7 * most);
    });
}
