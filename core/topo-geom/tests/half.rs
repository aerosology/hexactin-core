//! Halves of a finished part, each placed for itself: together they move as the whole does, under any forces.

mod support;

use support::*;
use topo_core::discretization::{Grid, Volumes, number, place};
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters};
use topo_core::symmetry::Loads::{self, Kept, Reversed};
use topo_core::symmetry::Turn;
use topo_geom::place::{FaceCondition, Per, plan};
use topo_geom::run::{PartInGrid, Run, Stage, Start};

const WHOLE: [Option<Loads>; 3] = [None; 3];
const LEVEL: f64 = 0.5;

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A beam of 12 × 4 × 6 units held at one end and pushed at the other, on cubes with this share of a unit
struct Beam {
    unit: f64,
    cell: f64,
    force: [f64; 3],
    more: Vec<FaceCondition>,
    chosen: Vec<Turn>,
    /// Of the grid, along y
    shift: f64,
}

impl Beam {
    fn new(unit: f64, cell: f64) -> Self {
        Self {
            unit,
            cell,
            force: [0.0, 0.0, -100.0],
            more: vec![],
            chosen: vec![],
            shift: 0.0,
        }
    }

    fn start(&self, half: [Option<Loads>; 3]) -> Result<(Grid, Box<Run>), JobError> {
        let size = [12.0, 4.0, 6.0].map(|x| x * self.unit);
        let surface = open("", &text(&cuboid([0.0; 3], size, 2))).unwrap().surface;
        let end = |at: f64| where_all(&surface, |p| (p[0] - at).abs() < 1e-6 * self.unit);
        let mut conditions = vec![
            FaceCondition::Fixed {
                triangles: end(0.0),
                components: [true; 3],
            },
            FaceCondition::Force {
                triangles: end(size[0]),
                force: self.force,
                per: Per::Total,
                aim: None,
            },
        ];
        conditions.extend(self.more.iter().cloned());
        with(2, |cx| {
            let mut grid = plan(&surface, self.cell * self.unit, &[], false, cx)?.grid;
            grid.origin[1] += self.shift;
            let part = PartInGrid {
                surface,
                volume: None,
                grid,
                material: Material {
                    young: 1000.0 / self.unit.powi(2),
                    poisson: 0.3,
                },
                conditions,
                together: vec![],
                weights: vec![],
                worst: false,
                swinging: None,
                chosen: self.chosen.clone(),
                mirror_each: false,
                half,
            };
            let parameters = Parameters {
                volume_fraction: 1.0,
                penalty: 3.0,
                epsilon: 1e-6,
                filter_radius: 1.5 * self.cell * self.unit,
                move_limit: 1.0,
                beta_interval: 1,
                beta_max: 1.0,
                max_iterations: 1,
                tolerance: 1.0,
                max_compliance: None,
                max_displacement: None,
                max_stress: None,
                least_frequency: None,
                conservatism: None,
                bending_modes: false,
                solver_tolerance: None,
            };
            let start = Start {
                parameters,
                from: None,
                keeps_best: false,
                kept: None,
                coarse: None,
                for_evaluation: false,
            };
            let mut stage = Stage::Part(part, start);
            loop {
                stage = match stage.next(cx)? {
                    Stage::Running(run) => return Ok((grid, run)),
                    next => next,
                };
            }
        })
    }

    fn refusal(&self, half: [Option<Loads>; 3]) -> String {
        self.start(half).err().unwrap().to_string()
    }
}

/// The values of the nodes in the half, or quarter, with the smaller coordinates
fn lower<T: Copy>(grid: &Grid, half: [Option<Loads>; 3], all: &[T]) -> (Grid, Vec<T>) {
    let mut own = *grid;
    (0..3).filter(|d| half[*d].is_some()).for_each(|d| own.cells[d] /= 2);
    let [count, whole] = [own.cells, grid.cells].map(|cells| cells.map(|c| c + 1));
    let values = (0..own.node_count()).map(|node| all[number(whole, place(count, node))]);
    (own, values.collect())
}

fn place_part(job: &mut Optimization, density: Vec<f64>) -> Volumes {
    with(4, |cx| job.place_density(cx, density, LEVEL)).unwrap()
}

/// Forces on the solid nodes without any symmetry, those of `half` alone, and a node on a plane with its share
fn share_of(grid: &Grid, half: [Option<Loads>; 3], force: &[[f64; 3]]) -> Vec<f64> {
    let count = grid.cells.map(|c| c + 1);
    let mut all = force.to_vec();
    for d in 0..3 {
        let Some(like) = half[d] else { continue };
        let before = all.clone();
        for (node, f) in all.iter_mut().enumerate() {
            let mut at = place(count, node);
            let share = if 2 * at[d] == grid.cells[d] { 0.25 } else { 0.5 };
            at[d] = grid.cells[d] - at[d];
            let image = like.of(Turn::mirror(d).vector(before[number(count, at)]));
            *f = std::array::from_fn(|c| share * (before[node][c] + image[c]));
        }
    }
    lower(grid, half, &all).1.into_flattened()
}

/// The farthest that the sum of the halves is from the whole, relative to the largest displacement, which comes first
fn compare(unit: f64, cell: f64, halves: &[[Option<Loads>; 3]]) -> (f64, f64) {
    let beam = Beam::new(unit, cell);
    let (grid, mut run) = beam.start(WHOLE).unwrap();
    let count = grid.cells.map(|c| c + 1);
    let middle = |node: usize| {
        let at = place(count, node);
        [0, 1, 2].map(|d| at[d] as f64 / grid.cells[d] as f64 - 0.5)
    };
    // A bar with a hollow along it, the same on both sides of both planes
    let density: Vec<f64> = (0..grid.node_count())
        .map(middle)
        .map(|[_, y, z]| (3.0 * (y * y + z * z).sqrt()).min(1.0))
        .collect();
    let volumes = place_part(run.job_mut(), density.clone());
    let force: Vec<[f64; 3]> = (0..grid.node_count())
        .map(|node| {
            let [x, y, z] = middle(node);
            let by = volumes.of_nodes[node] / unit.powi(3);
            [0.3 + x * y - z, 1.0 + z + y * y, -0.7 + 2.0 * y + x * z].map(|f| by * f)
        })
        .collect();
    let moved = |run: &mut Run, force: &[f64], threads| {
        with(threads, |cx| run.job_mut().displace(cx, 0, force, false))
            .unwrap()
            .unwrap()
    };
    let whole = moved(&mut run, force.as_flattened(), 4);
    let (_, whole) = lower(&grid, halves[0], whole.as_chunks::<3>().0);

    let mut sum = vec![0.0; 3 * whole.len()];
    for half in halves {
        let (_, mut run) = beam.start(*half).unwrap();
        let (own, density) = lower(&grid, *half, &density);
        let found = place_part(run.job_mut(), density);
        assert_eq!(found.in_cells.len(), own.cell_count());
        let copies = (grid.cell_count() / own.cell_count()) as f64;
        let all = |v: &Volumes| v.of_nodes.iter().sum::<f64>();
        assert!((copies * all(&found) / all(&volumes) - 1.0).abs() < 1e-9);
        // Its own share of the load, however that is across the plane
        let load: f64 = run.job().load(0).unwrap().unwrap().iter().sum();
        assert!((load * copies / -100.0 - 1.0).abs() < 1e-9);

        let force = share_of(&grid, *half, &force);
        let u = moved(&mut run, &force, 4);
        assert_eq!(u, moved(&mut run, &force, 1));
        sum.iter_mut().zip(u).for_each(|(sum, u)| *sum += u);
    }
    let most = |values: &mut dyn Iterator<Item = f64>| values.fold(0.0, |most: f64, x| most.max(x.abs()));
    let largest = most(&mut whole.iter().flatten().copied());
    let farthest = most(&mut whole.iter().flatten().zip(&sum).map(|(a, b)| a - b));
    (largest, farthest / largest)
}

#[test]
fn halves_and_quarters_move_together_as_the_whole_does() {
    let across_y = [Kept, Reversed].map(|y| [None, Some(y), None]);
    // Across z the load of the beam itself is reversed.
    let across_z = [Kept, Reversed].map(|z| [None, None, Some(z)]);
    let quarters =
        [(Kept, Kept), (Kept, Reversed), (Reversed, Kept), (Reversed, Reversed)].map(|(y, z)| [None, Some(y), Some(z)]);
    for halves in [&across_y[..], &across_z, &quarters] {
        for cell in [1.0, 0.5] {
            let (_, off) = compare(1.0, cell, halves);
            assert!(off < 1e-6, "{halves:?} {cell}: {off}");
        }
    }
    let [(one, _), (small, off)] = [1.0, 1e-3].map(|unit| compare(unit, 1.0, &across_y));
    assert!(off < 1e-6 && (small / one / 1e-3 - 1.0).abs() < 1e-6, "{small} {one}");
}

#[test]
fn a_half_needs_loads_and_supports_on_both_sides() {
    let half = [None, Some(Reversed), None];
    let beam = || Beam::new(1.0, 1.0);
    assert!(beam().start(half).is_ok());
    let aslant = Beam {
        force: [0.0, 1.0, -1.0],
        ..beam()
    };
    assert!(aslant.refusal(half).contains("not the same on both sides"));
    assert!(
        beam()
            .refusal([Some(Kept), None, None])
            .contains("not the same on both sides")
    );
    // Three cells across
    let uneven = Beam {
        cell: 4.0 / 3.0,
        ..beam()
    };
    assert!(uneven.refusal(half).contains("even number of cells"));
    let chosen = Beam {
        chosen: vec![Turn::mirror(1)],
        ..beam()
    };
    assert!(chosen.refusal(half).contains("with a symmetry"));
    let beside = Beam { shift: 0.4, ..beam() };
    assert!(beside.refusal(half).contains("middle of the grid"));
}

/// The end of the beam hangs on nothing, although it lies on the plane. The rest is loaded on its top.
#[test]
fn the_plane_supports_nothing() {
    let surface = open("", &text(&cuboid([0.0; 3], [12.0, 4.0, 6.0], 2))).unwrap().surface;
    let on_top = FaceCondition::Force {
        triangles: where_all(&surface, |p| (p[2] - 6.0).abs() < 1e-6),
        force: [0.0, 0.0, -100.0],
        per: Per::Total,
        aim: None,
    };
    let volume = |half, more: &[FaceCondition]| {
        let beam = Beam {
            more: more.to_vec(),
            ..Beam::new(1.0, 1.0)
        };
        let (grid, mut run) = beam.start(half).unwrap();
        let count = grid.cells.map(|c| c + 1);
        let density = (0..grid.node_count()).map(|node| f64::from(!(5..=7).contains(&place(count, node)[0])));
        let density: Vec<f64> = density.collect();
        let density = lower(&grid, half, &density).1;
        let placed = with(2, |cx| run.job_mut().place_density(cx, density, LEVEL));
        placed.map(|found| found.of_nodes.iter().sum::<f64>())
    };
    let whole = volume(WHOLE, std::slice::from_ref(&on_top)).unwrap();
    for like in [Kept, Reversed] {
        let half = [None, Some(like), None];
        let found = volume(half, std::slice::from_ref(&on_top)).unwrap();
        assert!((2.0 * found / whole - 1.0).abs() < 1e-9, "{like:?}: {found} of {whole}");
        assert!(volume(half, &[]).unwrap_err().to_string().contains("does not join"));
    }
}
