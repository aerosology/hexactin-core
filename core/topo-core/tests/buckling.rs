//! Buckling, against struts whose load is known: after Euler, with the shear after Engesser
//! (S. P. Timoshenko, J. M. Gere, "Theory of Elastic Stability", 2nd ed., 1961, sections 2.1 and 2.17).

mod common;

use common::{SOLID, unloaded};
use topo_core::discretization::{Grid, place};
use topo_core::finished::buckling::{Buckled, Buckling};
use topo_core::job::{CancelWord, Context};
use topo_core::opt::Optimization;
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Problem};
use topo_core::symmetry::{Symmetry, Turn};

const LENGTH: f64 = 100.0;
const YOUNG: f64 = 210_000.0;
const FORCE: f64 = 1000.0;

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// In mm and N, 100 mm long, held at one end and pushed at the other
#[derive(Clone, Copy)]
struct Strut {
    section: [f64; 2],
    cell: f64,
    poisson: f64,
    /// In mm
    unit: f64,
    force: f64,
    /// Whether only the quarter of it is computed
    quarter: bool,
    threads: usize,
}

const SQUARE: Strut = Strut {
    section: [10.0, 10.0],
    cell: 2.5,
    poisson: 0.3,
    unit: 1.0,
    force: -FORCE,
    quarter: false,
    threads: 4,
};

impl Strut {
    fn grid(&self) -> Grid {
        let [width, height] = self.section;
        Grid {
            cells: [LENGTH, width, height].map(|x| (x / self.cell).round() as usize),
            size: [self.cell / self.unit; 3],
            origin: [0.0; 3],
        }
    }

    fn material(&self) -> Material {
        Material {
            young: YOUNG * self.unit * self.unit,
            poisson: self.poisson,
        }
    }

    fn problem(&self) -> Problem {
        let grid = self.grid();
        let count = grid.cells.map(|c| c + 1);
        let mut problem = Problem {
            material: self.material(),
            ..unloaded(&grid)
        };
        let faces = (grid.cells[1] * grid.cells[2]) as f64;
        for node in 0..grid.node_count() {
            let at = place(count, node);
            if at[0] == 0 {
                problem.fixed[3 * node..][..3].fill(true);
            }
            if at[0] + 1 == count[0] {
                let share = [1, 2].map(|d| if at[d] % (count[d] - 1) == 0 { 0.5 } else { 1.0 });
                problem.load[3 * node] = self.force * share[0] * share[1] / faces;
            }
        }
        problem
    }

    fn search(&self, cx: &Context<'_>, wanted: usize) -> Buckling {
        let grid = self.grid();
        let parameters = Parameters {
            filter_radius: 1.5 * grid.size[0],
            ..SOLID
        };
        let turns = if self.quarter {
            vec![Turn::mirror(1), Turn::mirror(2)]
        } else {
            vec![]
        };
        let symmetry = Symmetry::new(&turns, [false, self.quarter, self.quarter]).with_all_kinds();
        let full = vec![[1.0; 8]; grid.cell_count()];
        let job =
            Optimization::on_symmetric_grid(&grid, Some(full), self.problem(), &symmetry, parameters, None).unwrap();
        let share = Grid {
            cells: symmetry.computed(grid.cells),
            ..grid
        };
        let density = vec![1.0; share.node_count()];
        Buckling::new(cx, job, (share, self.material()), (density, 0.5), wanted).unwrap()
    }

    fn buckled(&self, wanted: usize) -> Vec<Buckled> {
        with(self.threads, |cx| {
            let mut search = self.search(cx, wanted);
            loop {
                if let Some(found) = search.step(cx).unwrap() {
                    return found;
                }
            }
        })
    }
}

/// For the bending across `height`. `times`: 1/4 with a free end, 9/4 for the second buckling of it
fn known([width, height]: [f64; 2], times: f64, poisson: f64) -> f64 {
    let euler = times * std::f64::consts::PI.powi(2) * YOUNG * width * height.powi(3) / 12.0 / LENGTH.powi(2);
    euler / (1.0 + euler / (YOUNG / 2.0 / (1.0 + poisson) * width * height * 5.0 / 6.0)) / FORCE
}

#[track_caller]
fn close(a: f64, b: f64, by: f64) {
    assert!((a / b - 1.0).abs() < by, "{a} {b}");
}

#[test]
fn a_strut_buckles_at_the_load_of_euler_even_a_single_layer_of_cells() {
    for cell in [10.0, 5.0, 2.5, 1.25] {
        let found = Strut { cell, ..SQUARE }.buckled(3);
        assert_eq!(found.len(), 3);
        // Both ways alike
        close(found[0].factor, known([10.0; 2], 0.25, 0.3), 0.015);
        close(found[1].factor, known([10.0; 2], 0.25, 0.3), 0.015);
        close(
            found[2].factor,
            known([10.0; 2], 2.25, 0.3),
            if cell == 10.0 { 0.05 } else { 0.02 },
        );
        assert!(found[0].thickness.is_none(), "it ends on the borders of cells");
    }
}

#[test]
fn a_quarter_buckles_as_the_whole_does_with_any_number_of_threads_and_in_every_unit() {
    let whole = SQUARE.buckled(3);
    let quarter = Strut {
        quarter: true,
        ..SQUARE
    };
    let found = quarter.buckled(3);
    for (one, other) in whole.iter().zip(&found) {
        close(one.factor, other.factor, 1e-4);
    }
    let alone = Strut { threads: 1, ..quarter }.buckled(3);
    let in_cm = Strut { unit: 10.0, ..quarter }.buckled(3);
    for ((one, other), in_cm) in found.iter().zip(&alone).zip(&in_cm) {
        assert_eq!(
            (one.factor.to_bits(), &one.shape, &one.strain),
            (other.factor.to_bits(), &other.shape, &other.strain)
        );
        close(one.factor, in_cm.factor, 1e-5);
    }
}

#[test]
fn nothing_buckles_that_is_pulled() {
    assert!(Strut { force: FORCE, ..SQUARE }.buckled(3).is_empty());
}
