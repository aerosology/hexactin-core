//! Springs over faces that cross the cells, and held faces, against exact solutions and against held nodes.

mod common;

use common::{MATERIAL, SOLID, corners, index, iterate, points, unloaded};
use std::collections::BTreeMap;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context};
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{FaceSpring, Material, Parameters, Problem};

/// ∫ over the pieces of a face, for each cell.
#[derive(Default)]
struct Pieces(BTreeMap<usize, [f64; 36]>);

impl Pieces {
    fn add(&mut self, cell: usize, area: f64, weights: [f64; 8]) {
        let shape = self.0.entry(cell).or_insert([0.0; 36]);
        let pairs = (0..8).flat_map(|i| (i..8).map(move |j| (i, j)));
        for (sum, (i, j)) in shape.iter_mut().zip(pairs) {
            *sum += area * weights[i] * weights[j];
        }
    }

    fn springs(&self, stiffness: [f64; 3]) -> Vec<FaceSpring> {
        let spring = |(&cell, &shape): (&usize, &[f64; 36])| FaceSpring { cell, shape, stiffness };
        self.0.iter().map(spring).collect()
    }
}

fn weights(u: [f64; 3]) -> [f64; 8] {
    std::array::from_fn(|c| {
        (0..3)
            .map(|d| if c >> d & 1 == 1 { u[d] } else { 1.0 - u[d] })
            .product()
    })
}

/// The share of each half of the cell `i` between `from` and `to`, in cells.
fn halves(i: usize, from: f64, to: f64) -> [f64; 2] {
    [0.0, 0.5].map(|half| {
        let low = i as f64 + half;
        2.0 * (to.min(low + 0.5) - from.max(low)).clamp(0.0, 0.5)
    })
}

/// A bar along x, `across` cells high and 2 deep, that begins `face` cells into the grid and ends on a cell border at 2
/// · `across` cells. Its first face is on springs with this stiffness per area; `pull` is the load per area at its end
/// by the height above its axis, 1 at the edge. `size` is that of a cell, and `density` that of the bar.
fn start(
    across: usize,
    size: [f64; 3],
    face: f64,
    springs: [f64; 3],
    pull: fn(f64) -> f64,
    density: f64,
) -> Optimization {
    let grid = Grid {
        cells: [2 * across, 2, across],
        size,
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    problem.material = BAR;
    let mut inside = vec![[0.0f32; 8]; grid.cell_count()];
    let mut pieces = Pieces::default();
    let gauss = [0.5 - 0.75f64.sqrt() / 3.0, 0.5 + 0.75f64.sqrt() / 3.0];
    for (cell, inside) in inside.iter_mut().enumerate() {
        let [nx, ny, _] = grid.cells;
        let at = [cell % nx, cell / nx % ny, cell / nx / ny];
        let shares = halves(at[0], face, nx as f64);
        *inside = std::array::from_fn(|q| shares[q & 1] as f32);
        for (y, z) in gauss.into_iter().flat_map(|y| gauss.map(|z| (y, z))) {
            let area = size[1] * size[2] / 4.0;
            if at[0] == 0 {
                pieces.add(cell, area, weights([face, y, z]));
            }
            if at[0] + 1 == nx {
                let height = (at[2] as f64 + z) * 2.0 / across as f64 - 1.0;
                for (node, weight) in corners(&grid, at).into_iter().zip(weights([1.0, y, z])) {
                    problem.load[3 * node] += area * weight * pull(height);
                }
            }
        }
    }
    problem.face_springs = pieces.springs(springs);
    let parameters = Parameters {
        volume_fraction: density,
        ..SOLID
    };
    Optimization::on_cut_grid(&grid, &inside, problem, parameters, None).unwrap()
}

fn bar(across: usize, size: [f64; 3], face: f64, springs: [f64; 3], pull: fn(f64) -> f64) -> (usize, f64) {
    let mut job = start(across, size, face, springs, pull, 1.0);
    let last = iterate(&mut job, 1).unwrap()[0];
    (last.solver_iterations, last.compliance)
}

const BAR: Material = Material {
    young: 70.0,
    poisson: 0.0,
};

/// How far a unit of stress moves the face: spring and layer in series. `edge` is the longest one of a cell.
fn give(stiffness: f64, edge: f64) -> f64 {
    1.0 / stiffness + edge / (10.0 * BAR.young)
}

/// All of the end moves alike, so the compliance is that displacement times the force.
#[test]
fn a_bar_on_a_springy_face_moves_as_in_the_book() {
    let faces = [0.0, 0.3, 0.5].map(|face| (face, [0.3; 3], 0.3));
    let long = [[0.3, 0.1, 0.2], [0.1, 0.3, 0.2], [0.1, 0.2, 0.3]].map(|size| (0.3, size, 0.3));
    for (face, size, edge) in faces.into_iter().chain(long) {
        for relative in [1e-3, 1.0, 1e3, f64::INFINITY] {
            let stiffness = relative * BAR.young / edge;
            let (iterations, compliance) = bar(4, size, face, [stiffness; 3], |_| 3.0);
            let (area, length) = (8.0 * size[1] * size[2], (8.0 - face) * size[0]);
            let exact = 9.0 * area * (give(stiffness, edge) + length / BAR.young);
            assert!(
                (compliance / exact - 1.0).abs() < 1e-6,
                "{face} {size:?} {relative}: {compliance} {exact}"
            );
            assert!(iterations <= 20, "{face} {size:?} {relative}: {iterations}");
        }
    }
}

#[test]
fn a_gray_bar_taken_as_solid_moves_as_in_the_book() {
    let mut job = start(4, [0.3; 3], 0.3, [BAR.young; 3], |_| 3.0, 0.6);
    iterate(&mut job, 1).unwrap();
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    let cx = Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    };
    let solid = job.solid(&cx, 0.5, 0).unwrap().unwrap();
    let exact = 3.0 * (give(BAR.young, 0.3) + 7.7 * 0.3 / BAR.young);
    let end = solid.displacement[3 * 8]; // the last node of the first row
    assert!((end / exact - 1.0).abs() < 1e-5, "{end} {exact}");
    assert!(job.solid(&cx, 0.7, 0).unwrap().is_none());
}

/// On springs that are soft across the axis alone, the load across it moves the block as a whole.
#[test]
fn every_direction_has_its_own_stiffness() {
    let (load, area, soft) = (9.0 * 4.0 * 8.0 * 0.01, 2.25, 1e-4 * MATERIAL.young);
    let compliance = |stiffness| block(|p| p.face_springs.iter_mut().for_each(|s| s.stiffness = stiffness)).unwrap();
    let across = compliance([f64::INFINITY, soft, f64::INFINITY]);
    let exact = load * load / (soft * area);
    assert!((across / exact - 1.0).abs() < 0.01, "{across} {exact}");
    assert!(compliance([f64::INFINITY, f64::INFINITY, soft]) < 0.1 * across);
}

/// With ν = 0 the stress stays linear over the height, and the springs turn like the end of a beam:
/// C = M² (1 / k + L / E) / I, where the largest stress is 1.
#[test]
fn a_bar_on_a_springy_face_bends_as_in_the_book() {
    for face in [0.0, 0.3, 0.5] {
        for stiffness in [BAR.young, f64::INFINITY] {
            let errors = [4, 8, 16, 32].map(|across| {
                let edge = 1.2 / across as f64;
                let (_, compliance) = bar(across, [edge; 3], face, [stiffness; 3], |height| height);
                let length = 2.4 - face * edge;
                // The square of the stress over the end: a third of its area
                let exact = 1.2 * 2.0 * edge / 3.0 * (give(stiffness, edge) + length / BAR.young);
                (compliance / exact - 1.0).abs()
            });
            println!("face at {face}, stiffness {stiffness}: {errors:?}");
            assert!(errors[1] < 0.02, "{face} {stiffness}: {errors:?}");
            assert!(
                errors.windows(2).all(|e| 3.0 * e[1] < e[0]),
                "{face} {stiffness}: {errors:?}"
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Support {
    /// The nodes of the cells at the end, which has to lie on a cell border.
    Nodes,
    /// Springs over the face, with a stiffness in E / h.
    Face(f64),
}

/// The tube of `cut.rs`, 9 and 5 across and 30 long, `n` cells for a width of 10. Its held face lies `face` cells into
/// the grid; the load at the other end is integrated over that face.
fn tube(n: usize, shift: [f64; 2], face: f64, support: Support, parameters: Parameters) -> Optimization {
    let h = 10.0 / n as f64;
    let layer = Grid {
        cells: [n + 1, 1, n + 1],
        size: [h; 3],
        origin: [0.0; 3],
    };
    let grid = Grid {
        cells: [n + 1, 3 * n + 1, n + 1],
        ..layer
    };
    let mut problem = unloaded(&grid);
    let mut inside = vec![[0.0f32; 8]; grid.cell_count()];
    let mut pieces = Pieces::default();
    let area = h * h / 256.0;
    let end = 3.0 * n as f64 + face;
    points(&layer, [16, 1, 16], |[i, _, k], [x, _, z], eighth, _| {
        let r = (x - 5.0 - shift[0] * h).hypot(z - 5.0 - shift[1] * h);
        if !(2.5..=4.5).contains(&r) {
            return;
        }
        let at = |y: f64| weights([x / h - i as f64, y, z / h - k as f64]);
        for j in 0..=3 * n {
            for (half, share) in halves(j, face, end).into_iter().enumerate() {
                // `points` puts its one layer into the lower half.
                inside[index(grid.cells, [i, j, k])][eighth & 5 | half << 1] += (share / 64.0) as f32;
            }
        }
        pieces.add(index(grid.cells, [i, 0, k]), area, at(face));
        let last = if face > 0.0 { 3 * n } else { 3 * n - 1 };
        for (node, weight) in corners(&grid, [i, last, k]).into_iter().zip(at(end - last as f64)) {
            problem.load[3 * node + 2] -= 0.1 * area * weight;
        }
        if matches!(support, Support::Nodes) {
            let nodes = corners(&grid, [i, 0, k]);
            for node in (0..8).filter(|c| c >> 1 & 1 == 0).map(|c| nodes[c]) {
                problem.fixed[3 * node..][..3].fill(true);
            }
        }
    });
    if let Support::Face(relative) = support {
        problem.face_springs = pieces.springs([relative * MATERIAL.young / h; 3]);
    }
    Optimization::on_cut_grid(&grid, &inside, problem, parameters, None).unwrap()
}

const HELD: Support = Support::Face(f64::INFINITY);
/// Where the held face lies in its cell.
const FACES: [f64; 4] = [0.0, 0.02, 0.5, 0.98];

fn solid_tubes(n: usize, face: f64, support: Support, shifts: &[u32]) -> (usize, Vec<f64>) {
    let runs: Vec<_> = shifts
        .iter()
        .map(|s| {
            let shift = [f64::from(*s) * 0.1, f64::from(*s) * 0.37 % 1.0];
            iterate(&mut tube(n, shift, face, support, SOLID), 1).unwrap()[0]
        })
        .collect();
    let most = runs.iter().map(|r| r.solver_iterations).max().unwrap();
    (most, runs.iter().map(|r| r.compliance).collect())
}

/// A body-fitted mesh gives 6.48775. With held nodes the place of the face would change the compliance by several percent.
#[test]
fn the_place_of_a_held_face_in_its_cell_hardly_matters() {
    for face in FACES {
        let (iterations, compliance) = solid_tubes(16, face, HELD, &[0, 6]);
        println!("{face}: {iterations} iterations, {compliance:?}");
        assert!(iterations <= 20, "{face}: {iterations}");
        assert!(
            compliance.iter().all(|c| (c / 6.48775 - 1.0).abs() < 0.01),
            "{face}: {compliance:?}"
        );
    }
}

#[test]
#[ignore = "takes a minute"]
fn a_solid_tube_needs_few_iterations_anywhere_in_the_grid() {
    let shifts: Vec<u32> = (0..10).collect();
    for n in [16, 24, 32] {
        let nodes = solid_tubes(n, 0.0, Support::Nodes, &shifts).0;
        let faces = FACES.map(|face| solid_tubes(n, face, HELD, &shifts).0);
        println!("{n} cells: {nodes} with held nodes, {faces:?} with a held face");
        assert!(nodes <= 16, "{n}: {nodes}");
        assert!(faces.iter().all(|i| *i <= 20), "{n}: {faces:?}");
    }
}

/// The most iterations of an optimization in which the material beside the held face disappears.
fn optimized(volume_fraction: f64, face: f64, support: Support, steps: usize) -> usize {
    let parameters = Parameters {
        volume_fraction,
        max_iterations: steps,
        beta_interval: 50,
        ..SOLID
    };
    let runs = iterate(&mut tube(16, [0.6, 0.22], face, support, parameters), steps).unwrap();
    runs.iter().map(|r| r.solver_iterations).max().unwrap()
}

/// Springs that do not follow the density fail here.
#[test]
fn a_held_face_beside_void_does_not_stop_the_solver() {
    let nodes = optimized(0.3, 0.0, Support::Nodes, 30);
    let face = optimized(0.3, 0.5, HELD, 30);
    println!("{nodes} iterations with held nodes, {face} with a held face");
    assert!(10 * face <= 13 * nodes, "{nodes} {face}");
}

#[test]
#[ignore = "takes a few minutes"]
fn an_optimized_tube_needs_few_iterations_on_any_support() {
    for volume_fraction in [0.3, 0.5] {
        let nodes = optimized(volume_fraction, 0.0, Support::Nodes, 60);
        println!("{volume_fraction}: {nodes} iterations with held nodes");
        for relative in [f64::INFINITY, 0.01, 1.0, 100.0] {
            let faces = FACES.map(|face| optimized(volume_fraction, face, Support::Face(relative), 60));
            println!("  springs of {relative} E/h: {faces:?}");
            assert!(
                faces.iter().all(|i| 10 * i <= 13 * nodes),
                "{relative}: {faces:?} {nodes}"
            );
        }
    }
}

/// A block of 4 × 3 × 3 cells beside empty ones, held at x = 0, with this list of springs instead of one for each cell.
fn block(change: impl FnOnce(&mut Problem)) -> Result<f64, String> {
    let grid = Grid {
        cells: [5, 3, 3],
        size: [0.5; 3],
        origin: [0.0; 3],
    };
    let mut problem = unloaded(&grid);
    let mut inside = vec![[1.0f32; 8]; grid.cell_count()];
    let mut pieces = Pieces::default();
    points(&grid, [1, 2, 2], |at, _, _, all| {
        let cell = index(grid.cells, at);
        if at[0] == 4 {
            inside[cell] = [0.0; 8];
        }
        if at[0] == 0 {
            pieces.add(cell, 0.25 / 4.0, all);
        }
        if at[0] == 3 {
            corners(&grid, at)
                .into_iter()
                .for_each(|node| problem.load[3 * node + 1] += 0.01);
        }
    });
    problem.face_springs = pieces.springs([40.0, 30.0, 20.0]);
    change(&mut problem);
    let mut job = Optimization::on_cut_grid(&grid, &inside, problem, SOLID, None).map_err(|e| e.to_string())?;
    Ok(iterate(&mut job, 1).map_err(|e| e.to_string())?[0].compliance)
}

/// Without a layer in series two springs would simply add up; each has its own, so soft ones are compared.
#[test]
fn springs_on_one_cell_add_up_in_any_order() {
    let soft = |factor: f64| move |s: &mut FaceSpring| s.stiffness = s.stiffness.map(|k| factor * 1e-6 * k);
    let one = block(|p| p.face_springs.iter_mut().for_each(soft(3.0))).unwrap();
    let split = |reverse: bool| {
        block(|p| {
            let mut second = p.face_springs.clone();
            p.face_springs.iter_mut().for_each(soft(1.0));
            second.iter_mut().for_each(soft(2.0));
            p.face_springs.extend(second);
            if reverse {
                p.face_springs.reverse();
            }
        })
        .unwrap()
    };
    for two in [split(false), split(true)] {
        assert!((two / one - 1.0).abs() < 1e-6, "{two} {one}");
    }
}

/// Two like springs give half of what one does, layer included, also where they are stiff.
#[test]
fn every_spring_has_its_own_layer() {
    let twice = block(|p| p.face_springs.extend(p.face_springs.clone())).unwrap();
    // Twice the area is the same as two springs.
    let area = block(|p| {
        p.face_springs
            .iter_mut()
            .for_each(|s| s.shape = s.shape.map(|a| 2.0 * a))
    })
    .unwrap();
    assert!((twice / area - 1.0).abs() < 1e-7, "{twice} {area}");
}

#[test]
fn a_spring_beside_the_part_holds_nothing() {
    let alone = block(|_| ()).unwrap();
    let beside = |p: &mut Problem| {
        for spring in &mut p.face_springs {
            spring.cell += 4;
        }
    };
    let both = block(|p| {
        let own = p.face_springs.clone();
        beside(p);
        p.face_springs.extend(own);
    });
    assert_eq!(both, Ok(alone));
    assert!(block(beside).unwrap_err().contains("nothing holds"));
}

/// Fixed nodes and springs may meet in one cell: the rows and columns of the fixed ones are left out on every grid.
#[test]
fn springs_beside_fixed_nodes_leave_them_fixed() {
    let hold = |p: &mut Problem| {
        for node in (0..p.fixed.len() / 3).filter(|n| n % 6 == 0) {
            p.fixed[3 * node..][..3].fill(true);
        }
    };
    let springs = block(|p| {
        hold(p);
        p.face_springs.iter_mut().for_each(|s| s.stiffness = [f64::INFINITY; 3]);
    });
    let without = block(|p| {
        hold(p);
        p.face_springs.clear();
    });
    // The springs also act on the free nodes at x = 0.5, so they can only make it stiffer.
    let (springs, without) = (springs.unwrap(), without.unwrap());
    assert!(springs < without && springs > 0.5 * without, "{springs} {without}");
}
