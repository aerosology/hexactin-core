//! The operator, the solver and the filter against mechanics and calculus, on grids of every awkward shape.

use super::*;
use crate::accelerator::Answer;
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
    most_compliance: None,
    conservatism: None,
    bending_modes: false,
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
    Cubes::new(grid, None, &problem, &parameters, [false; 3]).unwrap()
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
            let iterations = on.solve(cx, &both, &mut u).unwrap();
            assert!(iterations <= 20, "{grid:?}: {iterations} iterations");
            let size = pull / YOUNG * length[0];
            let (one, two) = u.split_at(load.len());
            assert!(largest_difference(one, &exact) < 1e-7 * size, "{grid:?}");
            assert!(largest_difference(two, &exact.iter().map(|x| 2.0 * x).collect::<Vec<_>>()) < 2e-7 * size);
            // Solved already: the start vector is the solution.
            assert!(on.solve(cx, &both, &mut u).unwrap() <= 1);
        });
    }
}

/// For a clamped bar of 2n × n × n cells under shear.
fn iterations(n: usize, density: impl Fn([f64; 3]) -> f64) -> usize {
    let grid = grid([2 * n, n, n], [1.0 / n as f64; 3]);
    with_threads(4, |cx| {
        let mut on = cubes(&grid, clamped(&grid), |_| ());
        let density: Vec<f64> = (0..grid.node_count()).map(|node| density(place(&grid, node))).collect();
        on.set_density(cx, &density).unwrap();
        let load = everywhere(&grid, |x| [0.0, 0.0, if x[0] > 1.99 { -1.0 } else { 0.0 }]);
        on.solve(cx, &load, &mut vec![0.0; load.len()]).unwrap()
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
            on.solve(cx, &load, &mut u).unwrap();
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
        let result = on.solve(cx, &load, &mut vec![0.0; load.len()]);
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
            let iterations = on.solve(cx, &load, &mut u).unwrap();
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
            on.solve(cx, &f, &mut u).unwrap();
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
