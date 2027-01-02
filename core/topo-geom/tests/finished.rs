//! Finished parts, which no size of cells is known for and which have edges as sharp as they were drawn.

mod support;

use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::NativePool;
use topo_core::problem::Material;
use topo_geom::Surface;
use topo_geom::place::{FaceCondition, Per};
use topo_geom::recalculate::{Recalculated, Recalculation, first_size, near_sharp};

type Vec3 = [f64; 3];

fn with_context<T>(use_it: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    use_it(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn surface(triangles: &[Triangle]) -> Surface {
    open("", &text(triangles)).unwrap().surface
}

/// 12 x 4 x 6 without its upper half beyond the middle: one inner edge along y at x = 6, z = 3. Each side has n x n squares.
fn step(unit: f64, n: usize) -> Surface {
    let outline = [
        [0., 0.],
        [6., 0.],
        [12., 0.],
        [12., 3.],
        [6., 3.],
        [6., 6.],
        [0., 6.],
        [0., 3.],
    ];
    let mut all: Vec<Triangle> = vec![];
    for (i, [x, z]) in outline.into_iter().enumerate() {
        let [u, w] = outline[(i + 1) % 8];
        all.extend(turned(&patch(n, n, |s, t| {
            [x + s * (u - x), 4.0 * t, z + s * (w - z)].map(|x| x * unit)
        })));
    }
    for (y, out) in [(0.0, false), (4.0, true)] {
        for [x, z] in [[0.0, 0.0], [6.0, 0.0], [0.0, 3.0]] {
            let sides = patch(n, n, |s, t| [x + 6.0 * s, y, z + 3.0 * t].map(|x| x * unit));
            all.extend(if out { turned(&sides) } else { sides });
        }
    }
    surface(&all)
}

fn sharp(part: &Surface, places: &[Vec3], reach: f64) -> Vec<bool> {
    with_context(|cx| near_sharp(part, places, reach, cx).unwrap())
}

#[test]
fn only_places_at_an_inner_edge_are_near_a_sharp_one() {
    for (unit, n) in [(1.0, 1), (1e-3, 1), (12_345.67, 1), (1.0, 5)] {
        let places = [
            [6.0, 2.0, 3.0],
            [6.9, 0.0, 3.0],
            [6.0, 4.0, 3.9],
            [7.1, 2.0, 3.0],
            [12.0, 2.0, 3.0],
            [6.0, 2.0, 6.0],
            [0.0, 0.0, 0.0],
        ];
        let found = sharp(&step(unit, n), &places.map(|p| p.map(|x| x * unit)), unit);
        assert_eq!(found, [true, true, true, false, false, false, false], "{unit} {n}");
    }
}

#[test]
fn neither_the_wall_nor_the_rim_of_a_hole_is_a_sharp_inner_edge() {
    let part = surface(&tile(10.0, 4.0, 6.0));
    assert!(sharp(&part, &part.points, 1.0).iter().all(|near| !near));
}

#[test]
fn the_first_size_follows_the_part_and_not_its_triangles() {
    let size = first_size(&step(1.0, 1)).unwrap();
    close(first_size(&step(1.0, 7)).unwrap(), size, 1e-6);
    close(first_size(&step(1e-3, 1)).unwrap(), 1e-3 * size, 1e-5);
    // About half the thickness of a sheet
    close(
        first_size(&surface(&cuboid([0.0; 3], [1000.0, 1000.0, 1.0], 1))).unwrap(),
        0.55,
        0.01,
    );
}

fn calculate(
    part: &Surface,
    conditions: Vec<FaceCondition>,
    size: f64,
    finished: bool,
) -> Result<Recalculated, JobError> {
    let steel = Material {
        young: 210_000.0,
        poisson: 0.3,
    };
    let grid = Grid {
        cells: [1; 3],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    with_context(|cx| {
        let job = Recalculation::new(part.clone(), part, steel, conditions, size, grid, cx)?;
        let mut job = if finished { job.finished() } else { job };
        let mut before = 0.0;
        while job.step(cx)? == Status::Running {
            assert!(job.fraction() >= before && job.fraction() < 1.0);
            before = job.fraction();
        }
        Ok(job.take().unwrap())
    })
}

/// Held at x = 0 and pulled at the other end
fn pulled(part: &Surface, long: f64) -> Vec<FaceCondition> {
    let end = |at: f64| where_all(part, |p| (p[0] - at).abs() < 1e-6 * long);
    vec![
        FaceCondition::Fixed {
            triangles: end(0.0),
            components: [true; 3],
        },
        FaceCondition::Force {
            triangles: end(long),
            force: [100.0, 0.0, 0.0],
            per: Per::Total,
            aim: None,
        },
    ]
}

#[test]
fn a_finished_part_is_tried_with_smaller_cells_for_longer() {
    let part = surface(&cuboid([0.0; 3], [10.0; 3], 2));
    let conditions = pulled(&part, 10.0);
    // The ninth size is still larger than the part.
    assert!(calculate(&part, conditions.clone(), 20.0, false).is_err());
    assert!(calculate(&part, conditions, 20.0, true).unwrap().values.size < 10.0);
}

#[test]
fn the_size_found_gives_the_stress_at_a_hole() {
    // Howland 1930: 2.43 times the mean stress beside a hole as wide as a quarter of the strip.
    let part = surface(&finer_tile(10.0, 2.5, 2.0, 96));
    let made = calculate(&part, pulled(&part, 20.0), first_size(&part).unwrap(), true).unwrap();
    assert!(made.larger.is_some());
    let at_hole = |p: &Vec3| (p[0] - 10.0).hypot(p[1] - 10.0) < 2.6;
    let beside = made.surface.points.iter().zip(&made.stress).filter(|(p, _)| at_hole(p));
    let highest = beside.map(|(_, s)| *s).fold(0.0, f64::max);
    close(highest, 2.43 * 100.0 / (15.0 * 2.0), 0.06);
}
