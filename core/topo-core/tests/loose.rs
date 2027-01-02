//! Bodies of the finished part that no load is at.

use topo_core::discretization::{CellKind, Grid, Mesh};
use topo_core::job::{CancelWord, Context, Job};
use topo_core::mesh::Folded;
use topo_core::opt::{Optimization, Solid, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Image, Loads, Turn};

const CELLS: [usize; 3] = [24, 16, 2];

/// Above the mean of a solid and a void cell
const LEVEL: f64 = 0.6;

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 1.0,
    penalty: 3.0,
    epsilon: 1e-6,
    // So small that the density of a node is the mean of the cells around it
    filter_radius: 1e-3,
    move_limit: 0.02,
    beta_interval: 5,
    beta_max: 1.0,
    max_iterations: 1,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

/// What of the plate is solid beside two beams along its long sides, which hold it at x = 0 and are pulled at the other end
#[derive(Clone, Copy, PartialEq)]
enum Between {
    Nothing,
    /// A bar that joins neither beam
    Bar,
    /// The same at a support
    HeldBar,
    /// The same with a tenth of the load at its end
    LoadedBar,
    /// The same at the output of a mechanism, on springs there
    OutputBar,
    /// The bar that joins neither, and everything weighs something along x
    WeighingBar,
    /// The same at a support
    HeldWeighingBar,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum On {
    Cubes,
    Mesh,
    /// A mesh that is computed only up to the middle of the bar
    HalfMesh,
}

fn grid(size: f64) -> Grid {
    Grid {
        cells: CELLS,
        size: [size; 3],
        origin: [0.0; 3],
    }
}

fn nodes() -> impl Iterator<Item = (usize, [usize; 3])> {
    let [nx, ny, nz] = CELLS.map(|n| n + 1);
    (0..nx * ny * nz).map(move |n| (n, [n % nx, n / nx % ny, n / nx / ny]))
}

fn problem(size: f64, between: Between) -> Problem {
    let grid = grid(size);
    let material = Material {
        young: 100.0,
        poisson: 0.25,
    };
    let mut problem = Problem::new(material, grid.cell_count(), grid.node_count()).unwrap();
    if between == Between::OutputBar {
        problem.output = vec![0.0; problem.load.len()];
        problem.springs = vec![0.0; problem.load.len()];
    }
    if matches!(between, Between::WeighingBar | Between::HeldWeighingBar) {
        problem.body_force = vec![[1e-3, 0.0, 0.0]];
    }
    let bar = match between {
        Between::Nothing => 0..0,
        Between::Bar | Between::WeighingBar => 4..20,
        Between::HeldBar | Between::HeldWeighingBar => 0..20,
        Between::LoadedBar | Between::OutputBar => 4..24,
    };
    for (cell, zone) in problem.zones.iter_mut().enumerate() {
        let (x, y) = (cell % CELLS[0], cell / CELLS[0] % CELLS[1]);
        let solid = !(2..14).contains(&y) || (7..9).contains(&y) && bar.contains(&x);
        *zone = if solid { Zone::Free } else { Zone::Void };
    }
    for (node, [x, y, _]) in nodes() {
        let force = match y {
            0..=2 | 14..=16 => size * size,
            7..=9 if between == Between::LoadedBar => 0.1 * size * size,
            _ => 0.0,
        };
        if x == CELLS[0] {
            problem.load[3 * node] = force;
            if between == Between::OutputBar && (7..=9).contains(&y) {
                problem.output[3 * node] = 1.0;
                problem.springs[3 * node] = size;
            }
        }
        // Where nothing is solid a support is none.
        if x == 0 {
            problem.fixed[3 * node..][..3].fill(true);
        }
    }
    problem
}

fn mesh(size: f64) -> Mesh {
    let count = CELLS.map(|n| n + 1);
    let mut mesh = Mesh {
        points: nodes().map(|(_, at)| at.map(|x| size * x as f64)).collect(),
        ..Mesh::default()
    };
    for cell in 0..CELLS.iter().product() {
        let [x, y, z] = [cell % CELLS[0], cell / CELLS[0] % CELLS[1], cell / CELLS[0] / CELLS[1]];
        mesh.kinds.push(CellKind::Hexahedron);
        for z in [z, z + 1] {
            let corners = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]];
            mesh.nodes
                .extend(corners.map(|[x, y]| (x + count[0] * (y + count[1] * z)) as u32));
        }
    }
    mesh
}

/// Density, displacement along x and stress at every node
fn finished(on: On, size: f64, between: Between) -> Option<[Vec<f64>; 3]> {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = &Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let (problem, mesh) = (problem(size, between), mesh(size));
    let parameters = Parameters {
        max_compliance: (between == Between::OutputBar).then_some(1e9),
        ..PARAMETERS
    };
    let along = |solid: &Solid| solid.displacement.iter().copied().step_by(3).collect::<Vec<f64>>();
    let once = |mut job: Optimization| {
        job.step(cx).unwrap();
        job.solid(cx, LEVEL, 0).unwrap()
    };
    let start = |folded: &Folded| Optimization::on_folded_mesh(&mesh, folded, problem.clone(), parameters, None);
    match on {
        On::Cubes => {
            let solid = once(Optimization::on_grid(&grid(size), problem.clone(), parameters, None).unwrap())?;
            Some([solid.density.clone(), along(&solid), solid.stress])
        }
        On::Mesh | On::HalfMesh => {
            let images = [Image {
                turn: Turn::mirror(1),
                loads: Some(Loads::Kept),
            }];
            let images = if on == On::Mesh { &[] } else { &images[..] };
            let folded = Folded::new(&mesh, images, cx).unwrap();
            assert_eq!(folded.copies(), images.len() + 1);
            let solid = once(start(&folded).unwrap())?;
            let whole = |values: &[f64]| folded.unfold(values.as_chunks::<1>().0, 0).unwrap().into_flattened();
            Some([whole(&solid.density), whole(&along(&solid)), whole(&solid.stress)])
        }
    }
}

fn in_bar(at: [usize; 3]) -> bool {
    at[1] == 8 && (5..20).contains(&at[0])
}

#[test]
fn a_bar_without_a_load_is_left_out_in_any_unit() {
    for on in [On::Cubes, On::Mesh, On::HalfMesh] {
        for (size, between) in [(1.0, Between::Bar), (1000.0, Between::Bar), (1.0, Between::HeldBar)] {
            let [alone, moved_alone, _] = finished(on, size, Between::Nothing).unwrap();
            let [density, moved, stress] = finished(on, size, between).unwrap();
            let solid = |density: Vec<f64>| density.iter().map(|rho| *rho > LEVEL).collect::<Vec<bool>>();
            let beams = solid(alone);
            assert!(solid(density) == beams, "{on:?}");
            let end = nodes().find(|(_, at)| *at == [CELLS[0], 0, 0]).unwrap().0;
            assert!(moved_alone[end] > 0.0 && stress[end] > 0.0);
            // The filter passes a little of the bar on to the density of the beams.
            for ((moved, alone), _) in moved.iter().zip(&moved_alone).zip(beams).filter(|(_, solid)| *solid) {
                assert!(
                    (moved - alone).abs() < 5e-3 * moved_alone[end],
                    "{on:?} {moved} {alone}"
                );
            }
            assert!(nodes().all(|(node, [_, y, _])| !(6..=10).contains(&y) || stress[node] == 0.0));
        }
    }
}

#[test]
fn what_a_mechanism_is_to_move_stays() {
    for on in [On::Cubes, On::Mesh, On::HalfMesh] {
        let [density, ..] = finished(on, 1.0, Between::OutputBar).unwrap();
        assert!(nodes().all(|(node, at)| !in_bar(at) || density[node] > 0.9), "{on:?}");
    }
}

/// What nothing holds would only fall.
#[test]
fn a_bar_that_weighs_something_stays_where_it_is_held() {
    for on in [On::Cubes, On::Mesh, On::HalfMesh] {
        for (between, stays) in [(Between::WeighingBar, false), (Between::HeldWeighingBar, true)] {
            let [density, ..] = finished(on, 1.0, between).unwrap();
            assert!(
                nodes().all(|(node, at)| !in_bar(at) || (density[node] > 0.9) == stays),
                "{on:?}"
            );
        }
    }
}

/// Neither while the bar is there, nor may it be left out and the load forgotten
#[test]
fn a_part_that_a_load_can_pull_a_bar_out_of_carries_nothing() {
    for on in [On::Cubes, On::Mesh, On::HalfMesh] {
        assert!(finished(on, 1.0, Between::LoadedBar).is_none(), "{on:?}");
    }
}

/// Where the density varies, a cell is partly solid although all its nodes are below the level.
#[test]
fn a_neck_with_no_node_above_the_level_still_carries() {
    let grid = Grid {
        cells: [4, 2, 16],
        size: [0.5; 3],
        origin: [0.0; 3],
    };
    let material = Material {
        young: 100.0,
        poisson: 0.25,
    };
    let mut problem = Problem::new(material, grid.cell_count(), grid.node_count()).unwrap();
    let layer = 5 * 3;
    (0..layer).for_each(|node| problem.load[3 * node + 2] = -0.1);
    let above = problem.fixed.len() - 3 * layer;
    problem.fixed[above..].fill(true);
    let neck = |cell: usize| (6..10).contains(&(cell / 8));
    let design = (0..grid.cell_count()).map(|cell| match cell % 4 {
        _ if !neck(cell) => 1.0,
        1 | 2 => 0.44,
        _ => 0.0,
    });
    let mut job = Optimization::on_grid(&grid, problem, PARAMETERS, None).unwrap();
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    job.evaluate(&cx, design.collect(), 1.0, Stress::Nothing).unwrap();
    let middle = 8 * layer..9 * layer;
    assert!(job.physical()[middle.clone()].iter().all(|rho| *rho < LEVEL));
    let solid = job.solid(&cx, LEVEL, 0).unwrap().unwrap();
    assert!(solid.stress[middle].iter().any(|stress| *stress > 0.0));
}
