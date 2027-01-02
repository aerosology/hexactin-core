//! A grid that stores only the blocks with cells of the part, against the same one that stores the whole box.

use super::*;
use crate::accelerator::Weights;
use crate::problem::FaceSpring;
use std::sync::{Arc, Mutex};

/// Two thin bars that cross a wide box, one of them along x, with a gap in the row of blocks between them. Held on springs
/// over faces at one end, with a mirror plane.
fn bars(cells: [usize; 3]) -> (Grid, Vec<[f32; 8]>, Problem) {
    let grid = grid(cells, [0.5; 3]);
    let material = Material {
        young: YOUNG,
        poisson: POISSON,
    };
    let inside = (0..grid.cell_count()).map(|cell| {
        let [i, j, k] = crate::discretization::place(cells, cell);
        let along = j / 3 == 1 && k / 3 == 1;
        let across = i / 3 == 11 && k / 3 == 1;
        let apart = i / 4 == 1 && j / 2 == 3 && k < 8;
        match (along || across || apart, (i + j) % 5) {
            (false, _) => [0.0; 8],
            (true, 0) => [1.0, 1.0, 0.5, 1.0, 1.0, 0.25, 1.0, 1.0],
            _ => [1.0; 8],
        }
    });
    let inside: Vec<_> = inside.collect();
    let springs = (0..grid.cell_count()).filter(|cell| cell % cells[0] == 0 && inside[*cell] != [0.0; 8]);
    let mut entries = [0.0; 36];
    let n: [f64; 8] = std::array::from_fn(|c| if c & 1 == 0 { 0.25 } else { 0.0 });
    let pairs = (0..8).flat_map(|a| (a..8).map(move |b| (a, b)));
    pairs
        .zip(&mut entries)
        .for_each(|((a, b), to)| *to = 0.25 * n[a] * n[b]);
    let face_springs = springs.map(|cell| FaceSpring {
        cell,
        shape: entries,
        stiffness: [f64::INFINITY, 40.0, 90.0],
    });
    let problem = Problem {
        fixed: (0..3 * grid.node_count())
            .map(|i| i % 3 == 1 && i / 3 % (cells[0] + 1) == 0)
            .collect(),
        face_springs: face_springs.collect(),
        ..Problem::new(material, grid.cell_count(), 0).unwrap()
    };
    (grid, inside, problem)
}

fn both(cells: [usize; 3], penalty: f64) -> (Grid, [Cubes; 2]) {
    let both = on_both_layouts(bars(cells), penalty);
    let [whole, sparse] = &both.1;
    assert!(3 * sparse.layout.len < whole.layout.len && !sparse.layout.is_full());
    both
}

/// With a slot of one block of cells, so that each of its nodes lies at another block as well.
fn slotted_plate() -> (Grid, Vec<[f32; 8]>, Problem) {
    let cells = [24, 12, 6];
    let (grid, _, problem) = bars(cells);
    let inside = (0..grid.cell_count()).map(|cell| {
        let [i, j, _] = crate::discretization::place(cells, cell);
        if i / 8 == 1 && (3..9).contains(&j) {
            [0.0; 8]
        } else {
            [1.0 - 0.01 * (cell % 7) as f32; 8]
        }
    });
    let inside = inside.collect();
    (grid, inside, problem)
}

fn on_both_layouts((grid, inside, problem): (Grid, Vec<[f32; 8]>, Problem), penalty: f64) -> (Grid, [Cubes; 2]) {
    let parameters = Parameters { penalty, ..PARAMETERS };
    let mirrored = [[None, Some(Loads::Kept), None]];
    let sparse = Cubes::new(&grid, Some(&inside), None, &problem, &parameters, &mirrored).unwrap();
    let whole = Layout::new(grid.cells).unwrap();
    let whole = Cubes::on_layout(whole, &grid, Some(&inside), None, &problem, &parameters, &mirrored).unwrap();
    (grid, [whole, sparse])
}

const BOXES: [[usize; 3]; 3] = [[61, 30, 13], [64, 13, 41], [35, 21, 6]];

#[test]
fn what_is_left_out_does_not_change_a_result() {
    for cells in BOXES {
        for penalty in [3.0, 2.5] {
            let (grid, both) = both(cells, penalty);
            let all = both.map(|mut on| {
                with_threads(3, |cx| {
                    let count = grid.node_count();
                    let cell: Vec<f64> = noise(grid.cell_count(), 2);
                    let mut density = vec![0.0; count];
                    on.filter(cx, &cell, &mut density).unwrap();
                    on.set_density(cx, &density).unwrap();
                    let force = |n: usize, x: f64| if on.shares[n] > 0.0 { x } else { 0.0 };
                    let load: Vec<f64> = noise(3 * count, 5)
                        .iter()
                        .enumerate()
                        .map(|(i, x)| force(i / 3, *x))
                        .collect();
                    let mut u = vec![0.0; load.len()];
                    let steps = on.solve(cx, 1e-11, &load, &mut u).unwrap();
                    let mut derivative = vec![1.0; count];
                    let energy = on.add_energy(cx, 1.0, &u, &u, &mut derivative).unwrap();
                    let slope: Vec<f64> = derivative.iter().zip(&on.shares).map(|(d, s)| d * s).collect();
                    let (mut between, mut back) = (vec![0.0; count], vec![0.0; cell.len()]);
                    on.filter_transposed(cx, &slope, &mut between, &mut back).unwrap();
                    let mut stress = vec![0.0; count];
                    on.von_mises(cx, &u, &mut stress).unwrap();
                    let weights = vec![1.0; cell.len()];
                    let (mut by_u, mut by_density) = (vec![0.0; u.len()], vec![0.0; count]);
                    let mean = on
                        .stress_mean(cx, &weights, &u, &mut by_u, &mut by_density)
                        .unwrap()
                        .unwrap();
                    let volumes = on.node_volumes().unwrap();
                    let solid = on.solid_node_volumes(&density, 0.4).unwrap();
                    let numbers = vec![energy, mean.largest, mean.mean];
                    let fields = [
                        density, u, derivative, back, stress, by_u, by_density, volumes, solid, numbers,
                    ];
                    (steps, fields)
                })
            });
            let [(steps, whole), (fewer, sparse)] = all;
            assert!(steps.abs_diff(fewer) <= 1, "{cells:?}: {steps} {fewer}");
            for (n, (a, b)) in whole.iter().zip(&sparse).enumerate() {
                let most = a.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
                assert!(
                    most > 0.0 && largest_difference(a, b) < 1e-7 * most,
                    "{cells:?} {penalty} {n}"
                );
            }
        }
    }
}

type Seen = Vec<Vec<f32>>;

/// Writes down what it is given.
struct Listening(Arc<Mutex<Seen>>);

impl Accelerator for Listening {
    fn set(&mut self, system: &System<'_>) -> bool {
        let weights = match system.weights {
            Weights::None => &[][..],
            Weights::Shares(weights) | Weights::Stiffness(weights) => weights,
        };
        let mut seen = self.0.lock().unwrap();
        let fixed = system.fixed.iter().map(|bits| *bits as f32).collect();
        seen.extend([
            system.density.to_vec(),
            weights.to_vec(),
            fixed,
            system.springs.to_vec(),
        ]);
        for grid in &system.grids {
            let shape = [grid.cells[0], grid.cells[1], grid.cells[2], grid.row, grid.len];
            seen.push(shape.map(|n| n as f32).to_vec());
            seen.push(grid.matrix.to_vec());
        }
        true
    }

    fn solve(&mut self, r: &Field<f32>, x: &mut Field<f32>, _goal: f64, _reduction: f64) -> Option<Answer> {
        self.0.lock().unwrap().extend(r.iter().cloned());
        x.iter_mut()
            .zip(r)
            .for_each(|(x, r)| x.iter_mut().zip(r).for_each(|(x, r)| *x = 2.0 * r));
        None
    }
}

#[test]
fn a_graphics_card_sees_the_whole_box() {
    let slotted = || on_both_layouts(slotted_plate(), 3.0);
    let [_, plate] = slotted().1;
    assert!(!plate.layout.is_full() && plate.layout.len == Layout::new(plate.layout.cells).unwrap().len);
    for (grid, both) in [both(BOXES[0], 3.0), both(BOXES[0], 2.5), slotted()] {
        let seen = both.map(|mut on| {
            let seen = Arc::new(Mutex::new(vec![]));
            on.accelerate(Box::new(Listening(seen.clone())));
            with_threads(2, |cx| {
                let density: Vec<f64> = noise(grid.node_count(), 4);
                let of_part = density.iter().zip(&on.shares);
                let density: Vec<f64> = of_part.map(|(x, share)| if *share > 0.0 { *x } else { 0.0 }).collect();
                let load: Vec<f64> = density.iter().flat_map(|x| [*x, 0.0, 1.0 - x]).collect();
                on.set_density(cx, &density).unwrap();
                on.solve(cx, TOLERANCE, &load, &mut vec![0.0; load.len()]).unwrap();
            });
            let seen = seen.lock().unwrap();
            seen.clone()
        });
        let [whole, sparse] = seen;
        assert_eq!(whole.len(), sparse.len());
        for (n, (a, b)) in whole.iter().zip(&sparse).enumerate() {
            let most = a.iter().fold(0.0, |most: f32, x| most.max(x.abs()));
            assert_eq!(a.len(), b.len(), "{n}");
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-6 * most), "{n}");
        }
    }
}
