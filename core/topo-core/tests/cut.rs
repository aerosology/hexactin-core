//! Parts cut out of a grid, and springs. The shares come from counting points inside a formula; rays through a real
//! surface are tested in `topo-geom`.

mod common;

use common::{MATERIAL, SOLID, corners, index, iterate, points, unloaded};
use topo_core::discretization::Grid;
use topo_core::opt::{Optimization, State};
use topo_core::problem::{Block, Condition, Material, Parameters, Problem, Zone};

/// A tube, 9 and 5 across, 30 long, held at y = 0, with a shear load of 0.1 per area at the
/// other end. `n` cells across, the part moved by `shift` cells. Returns iterations and compliance of the full part.
fn tube(n: usize, shift: [f64; 2]) -> (usize, f64) {
    let h = 10.0 / n as f64;
    let across = if shift == [0.0; 2] { n } else { n + 1 };
    let layer = Grid {
        cells: [across, 1, across],
        size: [h; 3],
        origin: [0.0; 3],
    };
    let grid = Grid {
        cells: [across, 3 * n, across],
        ..layer
    };
    let mut problem = unloaded(&grid);
    let mut inside = vec![[0.0f32; 8]; grid.cell_count()];
    // One layer of cells tells all; two points along y meet both halves of a cell.
    points(&layer, [32, 2, 32], |[i, _, k], [x, _, z], eighth, weights| {
        let r = (x - 5.0 - shift[0] * h).hypot(z - 5.0 - shift[1] * h);
        if !(2.5..=4.5).contains(&r) {
            return;
        }
        for j in 0..3 * n {
            inside[index(grid.cells, [i, j, k])][eighth] += 1.0 / 256.0;
        }
        let (first, last) = (corners(&grid, [i, 0, k]), corners(&grid, [i, 3 * n - 1, k]));
        for c in 0..8 {
            if c >> 1 & 1 == 0 {
                problem.fixed[3 * first[c]..][..3].fill(true);
            }
            problem.load[3 * last[c | 2] + 2] -= 0.1 * h * h / 2048.0 * weights[c];
        }
    });
    let mut job = Optimization::on_cut_grid(&grid, &inside, problem, SOLID, None).unwrap();
    let last = iterate(&mut job, 1).unwrap()[0];
    assert!((last.volume - 1.0).abs() < 1e-9, "{}", last.volume);
    (last.solver_iterations, last.compliance)
}

#[test]
fn the_tube_agrees_with_the_first_solver() {
    let compliance = tube(24, [0.0; 2]).1;
    assert!((compliance / 6.4689 - 1.0).abs() < 1e-3, "{compliance}");
}

/// Body-fitted meshes give 6.4769 and 6.4827.
#[test]
#[ignore = "takes a quarter of a minute"]
fn the_fine_tube_agrees_with_the_first_solver() {
    let compliance = tube(48, [0.0; 2]).1;
    assert!((compliance / 6.4821 - 1.0).abs() < 1e-3, "{compliance}");
}

#[test]
fn the_place_of_the_tube_in_the_grid_hardly_matters() {
    let results: Vec<_> = (0..10)
        .map(|s| tube(24, [f64::from(s) * 0.1, f64::from(s) * 0.37 % 1.0]))
        .collect();
    let iterations = || results.iter().map(|r| r.0);
    assert!(
        2 * iterations().max().unwrap() <= 3 * iterations().min().unwrap(),
        "{results:?}"
    );
    assert!(
        results.iter().all(|r| (r.1 / results[0].1 - 1.0).abs() < 2e-3),
        "{results:?}"
    );
}

/// A round bar oblique to all axes, held at one end and with a load on the volume at the other. `sliver` puts one more
/// cell with this share in one eighth beside every surface cell. Returns iterations and compliances.
fn oblique(shift: f64, sliver: Option<f32>, parameters: Parameters, steps: usize) -> Vec<(usize, f64)> {
    let h = 10.0 / 16.0;
    let grid = Grid {
        cells: [17; 3],
        size: [h; 3],
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    let mut inside = vec![[0.0f32; 8]; grid.cell_count()];
    let axis = [0.8, 0.48, 0.36];
    let center = [1.0, 0.7, 0.3].map(|s| 5.0 + s * shift * h);
    points(&grid, [8; 3], |at, x, eighth, weights| {
        let from: [f64; 3] = std::array::from_fn(|d| x[d] - center[d]);
        let along: f64 = (0..3).map(|d| from[d] * axis[d]).sum();
        let across = from.iter().map(|x| x * x).sum::<f64>() - along * along;
        if along.abs() > 4.2 || across > 1.3 * 1.3 {
            return;
        }
        inside[index(grid.cells, at)][eighth] += 1.0 / 64.0;
        for (node, weight) in corners(&grid, at).into_iter().zip(weights) {
            if along < -4.0 {
                problem.fixed[3 * node..][..3].fill(true);
            }
            if along > 4.0 {
                problem.load[3 * node + 2] -= weight;
            }
        }
    });
    if let Some(sliver) = sliver {
        let cells: Vec<_> = (0..grid.cell_count()).map(|c| [c % 17, c / 17 % 17, c / 289]).collect();
        let mut part = vec![false; grid.node_count()];
        for at in cells.iter().filter(|at| inside[index(grid.cells, **at)] != [0.0; 8]) {
            corners(&grid, *at).into_iter().for_each(|node| part[node] = true);
        }
        for at in cells {
            let shares = &mut inside[index(grid.cells, at)];
            if *shares == [0.0; 8]
                && let Some(corner) = corners(&grid, at).iter().position(|node| part[*node])
            {
                shares[corner] = sliver;
            }
        }
    }
    let total: f64 = problem.load.iter().sum();
    problem.load.iter_mut().for_each(|f| *f /= -total);
    let mut job = Optimization::on_cut_grid(&grid, &inside, problem, parameters, None).unwrap();
    let results = iterate(&mut job, steps).unwrap();
    results.iter().map(|i| (i.solver_iterations, i.compliance)).collect()
}

/// Cells of which only one eighth lies in the part, with loads on their outer nodes, and shares down to nothing.
#[test]
fn the_solver_copes_with_any_cut() {
    for shift in [0.0, 0.13, 0.26, 0.39, 0.52] {
        let plain = oblique(shift, None, SOLID, 1)[0];
        assert!(plain.0 <= 18, "{shift}: {plain:?}");
        // A radius of several cells brings the coarser grids of the filter into play.
        for (sliver, filter_radius) in [
            (1e-7, 0.6),
            (1e-20, 2.0),
            (f32::MIN_POSITIVE, 0.6),
            (f32::MIN_POSITIVE, 2.0),
        ] {
            let parameters = Parameters { filter_radius, ..SOLID };
            let cut = oblique(shift, Some(sliver), parameters, 1)[0];
            assert!(
                cut.0 <= 36 && (cut.1 / plain.1 - 1.0).abs() < 1e-5,
                "{shift} {sliver}: {cut:?} {plain:?}"
            );
        }
    }
}

#[test]
fn a_cut_part_can_be_optimized() {
    let parameters = Parameters {
        volume_fraction: 0.3,
        beta_interval: 50,
        ..SOLID
    };
    let results = oblique(0.13, Some(1e-7), parameters, 20);
    assert!(results.iter().all(|r| r.0 <= 45), "{results:?}");
    assert!(results[19].1 < 0.5 * results[0].1, "{results:?}");
}

/// A cantilever of 12 × 6 × 5 cells with zones, alone or `before` cells into a larger grid.
fn cantilever(before: [usize; 3], after: [usize; 3]) -> (Grid, Vec<[f32; 8]>, Problem) {
    let own = [12, 6, 5];
    let grid = Grid {
        cells: std::array::from_fn(|d| before[d] + own[d] + after[d]),
        size: [0.5, 0.4, 0.6],
        origin: [0.0; 3],
    };
    let block = |min: [f64; 3], max: [f64; 3]| {
        let place = |x: [f64; 3]| std::array::from_fn(|d| (before[d] as f64 + x[d]) * grid.size[d]);
        vec![Block {
            min: place(min),
            max: place(max),
        }]
    };
    let conditions = [
        Condition::Fixed {
            blocks: block([0.0; 3], [0.0, 6.0, 5.0]),
            components: [true; 3],
        },
        Condition::Zone {
            blocks: block([10.0, 0.0, 0.0], [12.0, 6.0, 5.0]),
            zone: Zone::Solid,
        },
        Condition::Zone {
            blocks: block([4.0, 2.0, 0.0], [6.0, 4.0, 5.0]),
            zone: Zone::Void,
        },
    ];
    let mut problem = grid.problem(MATERIAL, &conditions).unwrap();
    let mut inside = vec![[0.0; 8]; grid.cell_count()];
    for cell in 0..own.iter().product() {
        let at = [cell % 12, cell / 12 % 6, cell / 72];
        let at = std::array::from_fn(|d| before[d] + at[d]);
        inside[index(grid.cells, at)] = [1.0; 8];
        if at[0] + 1 == before[0] + 12 {
            for (c, node) in corners(&grid, at).into_iter().enumerate() {
                problem.load[3 * node + 1] -= if c & 1 == 1 { 0.01 } else { 0.0 };
            }
        }
    }
    (grid, inside, problem)
}

const HALF: Parameters = Parameters {
    volume_fraction: 0.5,
    ..SOLID
};

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    a.iter().zip(b).fold(0.0, |most, (a, b)| most.max((a - b).abs()))
}

#[test]
fn shares_of_one_equal_the_full_box() {
    let (grid, inside, problem) = cantilever([0; 3], [0; 3]);
    let mut full = Optimization::on_grid(&grid, problem.clone(), HALF, None).unwrap();
    let mut cut = Optimization::on_cut_grid(&grid, &inside, problem, HALF, None).unwrap();
    for (a, b) in iterate(&mut full, 20)
        .unwrap()
        .iter()
        .zip(iterate(&mut cut, 20).unwrap())
    {
        assert!((b.compliance / a.compliance - 1.0).abs() < 1e-10, "{a:?} {b:?}");
        assert!((b.volume - a.volume).abs() < 1e-10, "{a:?} {b:?}");
    }
    assert!(largest_difference(&full.state().design, &cut.state().design) < 1e-10);
}

#[test]
fn empty_cells_around_a_box_change_nothing() {
    let (grid, _, problem) = cantilever([0; 3], [0; 3]);
    let mut alone = Optimization::on_grid(&grid, problem, HALF, None).unwrap();
    let (large, inside, mut problem) = cantilever([3, 2, 5], [6, 1, 4]);
    // Nor does a zone out there.
    for (zone, _) in problem.zones.iter_mut().zip(&inside).filter(|(_, i)| **i == [0.0; 8]) {
        *zone = Zone::Solid;
    }
    let mut around = Optimization::on_cut_grid(&large, &inside, problem, HALF, None).unwrap();
    for (a, b) in iterate(&mut alone, 20)
        .unwrap()
        .iter()
        .zip(iterate(&mut around, 20).unwrap())
    {
        assert!((b.compliance / a.compliance - 1.0).abs() < 1e-6, "{a:?} {b:?}");
        assert!(
            (b.volume - a.volume).abs() < 1e-6 && (b.change - a.change).abs() < 1e-6,
            "{a:?} {b:?}"
        );
    }
    let in_part = |cell: usize| inside[cell] != [0.0; 8];
    let design = &around.state().design;
    let own: Vec<f64> = (0..design.len()).filter(|c| in_part(*c)).map(|c| design[c]).collect();
    assert!(largest_difference(&own, &alone.state().design) < 1e-6);

    // Beside the part there is nothing, not even a trace that the filter let through.
    assert!((0..design.len()).all(|c| in_part(c) || design[c] == 0.0));
    let mut part = vec![false; large.node_count()];
    for cell in (0..design.len()).filter(|c| in_part(*c)) {
        let [nx, ny, _] = large.cells;
        for node in corners(&large, [cell % nx, cell / nx % ny, cell / nx / ny]) {
            part[node] = true;
        }
    }
    let physical = around.physical();
    assert!((0..part.len()).all(|n| part[n] || physical[n] == 0.0));
    let own: Vec<f64> = (0..part.len()).filter(|n| part[*n]).map(|n| physical[n]).collect();
    assert!(largest_difference(&own, alone.physical()) < 1e-6);
}

/// A saved design may come from anywhere; beside the part it counts for nothing.
#[test]
fn a_saved_design_is_emptied_beside_the_part() {
    let (grid, inside, problem) = cantilever([1; 3], [1; 3]);
    let from = State {
        design: vec![0.5; grid.cell_count()],
        iterations: 3,
        beta: 2.0,
        contact: vec![],
        asymptotes: vec![],
        finished: vec![],
    };
    let job = Optimization::on_cut_grid(&grid, &inside, problem, HALF, Some(from)).unwrap();
    for (x, inside) in job.state().design.iter().zip(&inside) {
        assert_eq!(*x, if inside[0] > 0.0 { 0.5 } else { 0.0 });
    }
}

#[test]
fn what_does_not_fit_the_part_is_refused() {
    let (grid, inside, problem) = cantilever([1; 3], [1; 3]);
    let refusal = |inside: &[[f32; 8]], problem: &Problem, volume_fraction: f64| {
        let parameters = Parameters {
            volume_fraction,
            ..HALF
        };
        Optimization::on_cut_grid(&grid, inside, problem.clone(), parameters, None)
            .err()
            .map(|e| e.to_string())
    };
    assert_eq!(refusal(&inside, &problem, 0.5), None);
    assert!(refusal(&inside[1..], &problem, 0.5).unwrap().contains("do not fit"));
    for share in [-0.1, 1.1, f32::NAN] {
        let mut wrong = inside.clone();
        wrong[0][3] = share;
        assert!(refusal(&wrong, &problem, 0.5).unwrap().contains("between 0 and 1"));
    }

    // Node 0 is the corner of the grid, outside the part.
    let mut beside = problem.clone();
    beside.load[1] = 1.0;
    assert!(refusal(&inside, &beside, 0.5).unwrap().contains("beside the part"));
    let mut beside = problem.clone();
    beside.fixed.fill(false);
    beside.fixed[..3].fill(true);
    beside.springs = vec![0.0; beside.load.len()];
    beside.springs[..3].fill(1.0);
    assert!(refusal(&inside, &beside, 0.5).unwrap().contains("nothing holds"));

    // The solid zone is a sixth of the part, but only 60 of 14 · 8 · 7 cells of the grid.
    assert!(refusal(&inside, &problem, 0.16).unwrap().contains("16.67 %"));
    // With a quarter of its cells left it is 15 of 315 cells; zones beside the part do not count.
    let mut cut = inside.clone();
    let mut wide = problem.clone();
    for (cell, zone) in wide.zones.iter_mut().enumerate() {
        if inside[cell] == [0.0; 8] {
            *zone = Zone::Solid;
        } else if *zone == Zone::Solid {
            cut[cell] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        }
    }
    assert_eq!(refusal(&cut, &wide, 0.0477), None);
    assert!(refusal(&cut, &wide, 0.0476).unwrap().contains("4.76 %"));
}

/// A bar of 8 × 3 × 2 cells pulled at x = L, held only by springs at x = 0: C = F² (1 / k + L / (E A)) without lateral
/// contraction.
#[test]
fn a_bar_on_springs_moves_as_in_the_book() {
    let (young, force) = (70.0, 3.0);
    let own = [8, 3, 2];
    let size = [0.5, 0.4, 0.6];
    let (length, area) = (4.0, 1.2 * 1.2);
    for before in [[0; 3], [2, 1, 3]] {
        let grid = Grid {
            cells: std::array::from_fn(|d| own[d] + 2 * before[d]),
            size,
            origin: [0.0; 3],
        };
        let mut inside = vec![[0.0; 8]; grid.cell_count()];
        let mut problem = unloaded(&grid);
        problem.material = Material { young, poisson: 0.0 };
        let mut share = vec![0.0; grid.node_count()];
        for cell in 0..own.iter().product() {
            let at = [cell % 8, cell / 8 % 3, cell / 24];
            let nodes = corners(&grid, std::array::from_fn(|d| before[d] + at[d]));
            inside[index(grid.cells, std::array::from_fn(|d| before[d] + at[d]))] = [1.0; 8];
            for (c, node) in nodes.into_iter().enumerate() {
                if at[0] == 0 && c & 1 == 0 {
                    share[node] += 1.0 / 24.0;
                }
                if at[0] == 7 && c & 1 == 1 {
                    problem.load[3 * node] += force / 24.0;
                }
            }
        }
        for relative in [1e-4, 1e-2, 1.0, 1e2, 1e6] {
            let stiffness = relative * young * area / length;
            problem.springs = share.iter().flat_map(|s| [s * stiffness; 3]).collect();
            let start = if before == [0; 3] {
                Optimization::on_grid(&grid, problem.clone(), SOLID, None)
            } else {
                Optimization::on_cut_grid(&grid, &inside, problem.clone(), SOLID, None)
            };
            let last = iterate(&mut start.unwrap(), 1).unwrap()[0];
            let exact = force * force * (1.0 / stiffness + length / (young * area));
            assert!(
                (last.compliance / exact - 1.0).abs() < 1e-6,
                "{relative}: {last:?} {exact}"
            );
            assert!(last.solver_iterations <= 30, "{relative}: {last:?}");
        }
    }
}
