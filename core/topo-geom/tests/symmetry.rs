//! Which symmetries parts and their loads have, and what is computed by half against the whole.

mod support;

use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::opt::{Iteration, Optimization};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Block, Condition, Material, Parameters, Problem, Zone};
use topo_core::symmetry::{Loads, Symmetry, Turn};
use topo_geom::Surface;
use topo_geom::place::Allowed::{self, ByAll, ByPart, No, Reversing};
use topo_geom::place::{
    FaceCondition, Per, Spot, half_alone, place, plan, symmetries, symmetries_of_box, symmetry, symmetry_of_box, turns,
};
use topo_geom::run::Stage;

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn found(surface: &Surface, conditions: &[FaceCondition]) -> [Allowed; 12] {
    with(|cx| symmetries(surface, conditions, &[], cx)).unwrap()
}

fn plate() -> (Surface, Vec<FaceCondition>) {
    let mut all = [tile(10.0, 5.0, 6.0), tile(30.0, 5.0, 6.0)].concat();
    all.retain(|t| t.iter().any(|p| p[0] != 20.0));
    let surface = open("", &text(&all)).unwrap().surface;
    let hole = |middle: f64| {
        where_all(&surface, |[x, y, _]| {
            ((x - middle).powi(2) + (y - 10.0).powi(2)).sqrt() < 5.01
        })
    };
    let conditions = vec![
        FaceCondition::Fixed {
            triangles: hole(10.0),
            components: [true; 3],
        },
        FaceCondition::Force {
            triangles: hole(30.0),
            force: [1000.0, 0.0, 0.0],
            per: Per::Total,
            aim: None,
        },
    ];
    (surface, conditions)
}

fn moved(surface: &Surface, by: impl Fn([f64; 3]) -> [f64; 3]) -> Surface {
    Surface {
        points: surface.points.iter().map(|p| by(*p)).collect(),
        triangles: surface.triangles.clone(),
    }
}

const NONE: [Allowed; 12] = [No; 12];

/// The first three are the mirrorings along the axes.
fn mirrors(x: Allowed, y: Allowed, z: Allowed) -> [Allowed; 12] {
    let mut all = NONE;
    all[..3].copy_from_slice(&[x, y, z]);
    all
}

#[test]
fn a_part_is_compared_with_its_image_and_then_its_loads() {
    let (surface, conditions) = plate();
    assert_eq!(found(&surface, &[]), mirrors(ByAll, ByAll, ByAll));
    // Held at one end and pulled at the other, whatever the unit and the place
    for scale in [1e-3, 1.0, 1e3] {
        let there = moved(&surface, |p| p.map(|x| scale * (x + 7.0)));
        assert_eq!(found(&there, &conditions), mirrors(ByPart, ByAll, ByAll));
    }
    let with_force = |force| {
        let mut conditions = conditions.clone();
        if let FaceCondition::Force { force: f, .. } = &mut conditions[1] {
            *f = force;
        }
        found(&surface, &conditions)
    };
    assert_eq!(with_force([1.0, 0.5, 0.0]), mirrors(ByPart, ByPart, ByAll));
    // The sum of forces along the axes, each of which falls onto itself or is reversed
    let mut uncertain = conditions.clone();
    if let FaceCondition::Force { aim, .. } = &mut uncertain[1] {
        *aim = Some(Aim::Any);
    }
    assert_eq!(found(&surface, &uncertain), mirrors(ByPart, ByAll, ByAll));
    if let FaceCondition::Force { force, .. } = &mut uncertain[1] {
        *force = [0.0, 0.0, 1.0];
    }
    assert_eq!(found(&surface, &uncertain), mirrors(ByPart, ByAll, Reversing));
    // Along the normal of a plane, its image is reversed.
    assert_eq!(with_force([0.0, 0.0, 1.0]), mirrors(ByPart, ByAll, Reversing));
    assert_eq!(with_force([0.0, 1.0, 0.5]), mirrors(ByPart, ByPart, ByPart));

    // A hole a little off on one side
    let off = moved(&surface, |[x, y, z]| [x + 0.002 * x * (40.0 - x), y, z]);
    assert_eq!(found(&off, &[]), mirrors(No, ByAll, ByAll));
    // A small hole on one side, in a sheet that is thinner than what counts as the same place
    let sheet = [cuboid([0.0; 3], [20.0, 20.0, 0.1], 2), tile(30.0, 0.5, 0.1)].concat();
    let sheet = open("", &text(&sheet)).unwrap().surface;
    assert_eq!(found(&sheet, &[]), mirrors(No, ByAll, ByAll));
    // A small hole on one side, with very many sides
    let fine = [cuboid([0.0; 3], [20.0, 20.0, 6.0], 2), finer_tile(30.0, 0.5, 6.0, 720)].concat();
    let fine = open("", &text(&fine)).unwrap().surface;
    assert_eq!(found(&fine, &[]), mirrors(No, ByAll, ByAll));
}

#[test]
fn two_forces_can_be_the_images_of_each_other() {
    // Longer along z, so that no axis can take the place of that one
    let part = open("", &text(&cuboid([0.0; 3], [4.0, 4.0, 6.0], 2))).unwrap().surface;
    let side = |d: usize, at: f64| where_all(&part, |p| p[d] == at);
    let pull = |d: usize, at: f64, force| FaceCondition::Force {
        triangles: side(d, at),
        force,
        per: Per::Area,
        aim: None,
    };
    let base = FaceCondition::Fixed {
        triangles: side(2, 0.0),
        components: [true; 3],
    };
    let shared = |conditions: Vec<FaceCondition>| {
        let all = found(&part, &[vec![base.clone()], conditions].concat());
        assert!(!all.contains(&No) || all[5..11].contains(&No));
        [0, 1, 3, 4, 11].map(|n| matches!(all[n], ByAll | Reversing)) // x, y, both diagonals between them, turned about z
    };
    let (out, back) = (pull(0, 4.0, [1.0, 0.0, 0.0]), pull(0, 0.0, [-1.0, 0.0, 0.0]));
    assert_eq!(
        shared(vec![out.clone(), back.clone()]),
        [true, true, false, false, false]
    );
    assert_eq!(shared(vec![out.clone()]), [false, true, false, false, false]);
    // The same force twice on one side, once on the other
    assert_eq!(
        shared(vec![out.clone(), out.clone(), back.clone()]),
        [false, true, false, false, false]
    );
    let all_four = vec![out, back, pull(1, 4.0, [0.0, 1.0, 0.0]), pull(1, 0.0, [0.0, -1.0, 0.0])];
    assert_eq!(shared(all_four), [true; 5]);
    // Two of uncertain direction do not turn together, and across a diagonal one along x becomes one along y.
    let uncertain = |d: usize, at: f64, force| {
        let mut pull = pull(d, at, force);
        if let FaceCondition::Force { aim, .. } = &mut pull {
            *aim = Some(Aim::Any);
        }
        pull
    };
    let apart = vec![uncertain(0, 4.0, [1.0, 0.0, 0.0]), uncertain(0, 0.0, [-1.0, 0.0, 0.0])];
    assert_eq!(shared(apart), [false, true, false, false, false]);
    let above = vec![uncertain(2, 6.0, [0.0, 0.0, 1.0])];
    assert_eq!(shared(above), [true, true, false, false, false]);
    // Four forces that twist the part: every mirror reverses them, a quarter turn does not change them.
    let twist = vec![
        pull(0, 4.0, [0.0, 1.0, 0.0]),
        pull(1, 4.0, [-1.0, 0.0, 0.0]),
        pull(0, 0.0, [0.0, -1.0, 0.0]),
        pull(1, 0.0, [1.0, 0.0, 0.0]),
    ];
    assert_eq!(shared(twist.clone()), [true; 5]);
    // One mirror reverses the first two and keeps the others.
    let mixed = [
        &twist[..],
        &[pull(0, 4.0, [1.0, 0.0, 0.0]), pull(0, 0.0, [-1.0, 0.0, 0.0])],
    ]
    .concat();
    assert_eq!(shared(mixed), [false; 5]);
    let corner = vec![pull(0, 4.0, [1.0, 0.0, 0.0]), pull(1, 4.0, [0.0, 1.0, 0.0])];
    assert_eq!(shared(corner), [false, false, true, false, false]);
}

#[test]
fn springs_bolts_and_zones_are_compared_as_well() {
    let (surface, conditions) = plate();
    let FaceCondition::Fixed { triangles, .. } = conditions[0].clone() else {
        panic!("no support")
    };
    let bolt = |ends, head| FaceCondition::Bolt {
        triangles: triangles.clone(),
        head,
        ends,
    };
    assert_eq!(
        found(&surface, &[bolt([true, true], None)]),
        mirrors(ByPart, ByAll, ByAll)
    );
    assert_eq!(
        found(&surface, &[bolt([true, false], None)]),
        mirrors(ByPart, ByAll, ByPart)
    );
    let both = [bolt([true, false], Some(9.0)), bolt([false, true], Some(9.0))];
    assert_eq!(found(&surface, &both), mirrors(ByPart, ByAll, ByAll));
    let other = [bolt([true, false], Some(9.0)), bolt([false, true], Some(9.1))];
    assert_eq!(found(&surface, &other), mirrors(ByPart, ByAll, ByPart));
    let spring = FaceCondition::Spring {
        triangles: triangles.clone(),
        stiffness: [1.0, 2.0, 3.0],
        per: Per::Total,
    };
    assert_eq!(found(&surface, &[spring]), mirrors(ByPart, ByAll, ByAll));
    let output = |direction| FaceCondition::Output {
        triangles: triangles.clone(),
        direction,
    };
    let along = |direction| found(&surface, &[output(direction)]);
    assert_eq!(along([1.0, 0.0, 0.0]), mirrors(ByPart, ByAll, ByAll));
    assert_eq!(along([0.0, 1.0, 0.0]), mirrors(ByPart, Reversing, ByAll));
    // A reversed force would lift the part off a bolt.
    let force = FaceCondition::Force {
        triangles: triangles.clone(),
        force: [0.0, 1.0, 0.0],
        per: Per::Total,
        aim: None,
    };
    assert_eq!(
        found(&surface, std::slice::from_ref(&force)),
        mirrors(ByPart, Reversing, ByAll)
    );
    assert_eq!(
        found(&surface, &[force, bolt([true, true], None)]),
        mirrors(ByPart, ByPart, ByAll)
    );
    // The solver mirrors a zone.
    let zone = FaceCondition::Zone {
        triangles,
        depth: 1.0,
        straight: false,
        zone: Zone::Solid,
    };
    assert_eq!(found(&surface, &[zone]), mirrors(ByAll, ByAll, ByAll));
}

#[test]
fn the_grid_falls_onto_itself() {
    let part = open("", &text(&cuboid([0.0; 3], [4.0, 4.0, 6.0], 1))).unwrap().surface;
    let cells = |chosen: &[Turn]| with(|cx| plan(&part, 0.85, chosen, false, cx)).unwrap().grid;
    assert_eq!(cells(&[]).cells, [5, 5, 8]);
    let halved = cells(&[Turn::mirror(0)]);
    assert_eq!(halved.cells, [6, 5, 8]);
    assert!((halved.origin[0] + 3.0 * 0.85 - 2.0).abs() < 1e-12);
    let all = [Turn::mirror(1), Turn::diagonal([0, 1], false)];
    assert_eq!(cells(&all).cells, [6, 6, 8]);
}

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 3.0,
    move_limit: 0.05,
    beta_interval: 6,
    beta_max: 8.0,
    max_iterations: 12,
    tolerance: 1e-5,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};
const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

/// Each iteration on a grid for the `chosen` turns, of which only `computed` are used.
fn run(
    surface: &Surface,
    conditions: &[FaceCondition],
    cell: f64,
    chosen: &[Turn],
    computed: Option<&[Turn]>,
) -> Vec<Iteration> {
    with(|cx| {
        let grid = plan(surface, cell, chosen, false, cx)?.grid;
        let placed = place(surface, &grid, STEEL, conditions, None, cx)?;
        let of = match computed {
            Some(turns) => symmetry(surface, conditions, &[], turns, false, cx)?,
            None => Symmetry::new(&[], [false; 3]),
        };
        let (inside, problem) = (Some(placed.inside), placed.problem);
        let mut job = Optimization::on_symmetric_grid(&grid, inside, problem, &of, PARAMETERS, None)?;
        let mut rows = vec![];
        loop {
            let status = job.step(cx)?;
            rows.extend(job.last());
            if status == Status::Done {
                return Ok::<_, JobError>(rows);
            }
        }
    })
    .unwrap()
}

/// All diagonals of the triangles lean the same way, so on both sides of the plane they divide the wall of the hole differently.
#[test]
fn a_bolt_holds_the_same_however_the_wall_is_divided() {
    let (surface, conditions) = plate();
    let FaceCondition::Fixed { triangles, .. } = conditions[0].clone() else {
        panic!("no support")
    };
    let bolt = FaceCondition::Bolt {
        triangles,
        head: None,
        ends: [true, true],
    };
    let (grid, problem) = with(|cx| {
        let grid = plan(&surface, 1.0, &[Turn::mirror(1)], false, cx)?.grid;
        Ok::<_, JobError>((grid, place(&surface, &grid, STEEL, &[bolt], None, cx)?.problem))
    })
    .unwrap();
    let (rows, layer) = (grid.cells[1], grid.cells[0] * grid.cells[1]);
    assert!(!problem.face_springs.is_empty());
    for spring in &problem.face_springs {
        let row = spring.cell % layer / grid.cells[0];
        let across = spring.cell + (rows - 1 - row) * grid.cells[0] - row * grid.cells[0];
        let image = problem.face_springs.iter().find(|s| s.cell == across).unwrap().matrix();
        for (i, own) in spring.matrix().iter().enumerate() {
            for (j, own) in own.iter().enumerate() {
                let there = image[i ^ 2][j ^ 2];
                assert!((own - there).abs() < 1e-12, "{own} {there}");
            }
        }
    }
}

/// The triangles of the plate are not mirrored, so both halves differ a little.
#[test]
fn a_quarter_of_a_part_agrees_with_the_whole() {
    let (surface, conditions) = plate();
    let chosen = [Turn::mirror(1), Turn::mirror(2)];
    let whole = run(&surface, &conditions, 1.0, &chosen, None);
    let quarter = run(&surface, &conditions, 1.0, &chosen, Some(&chosen));
    for (a, b) in quarter.iter().zip(&whole) {
        close(a.compliance, b.compliance, 1e-5);
        close(a.volume, b.volume, 1e-5);
    }
}

#[test]
fn only_what_the_loads_share_is_halved_and_what_the_part_lacks_is_refused() {
    let (surface, conditions) = plate();
    let of = |chosen: &[Turn]| with(|cx| symmetry(&surface, &conditions, &[], chosen, false, cx));
    let [x, y, z] = [0, 1, 2].map(Turn::mirror);
    assert_eq!(of(&[x, y, z]).unwrap(), Symmetry::new(&[x, y, z], [false, true, true]));
    let refused = of(&[turns()[3]]).unwrap_err().to_string();
    assert!(refused.contains("does not have the symmetry"), "{refused}");
}

#[test]
fn a_half_for_itself_is_not_one_of_a_bolt() {
    let (surface, mut conditions) = plate();
    let half = |conditions: &[FaceCondition]| {
        let kept = [None, Some(Loads::Kept), None];
        with(|cx| half_alone(&surface, conditions, &[], kept, cx))
    };
    assert!(half(&conditions).unwrap().is_share_alone());
    let FaceCondition::Fixed { triangles, .. } = conditions[0].clone() else {
        panic!("the plate is held in a hole")
    };
    conditions[0] = FaceCondition::Bolt {
        triangles,
        head: None,
        ends: [true; 2],
    };
    assert_eq!(found(&surface, &conditions)[1], ByAll);
    assert!(half(&conditions).unwrap_err().to_string().contains("bolt"));
    // Over a share of its depth
    let bolt = Box::new(conditions[0].clone());
    conditions[0] = FaceCondition::Within {
        spot: Spot::Stretch {
            from: [0.0, 0.0, -100.0],
            to: [0.0, 0.0, 100.0],
        },
        condition: bolt,
    };
    assert!(half(&conditions).unwrap_err().to_string().contains("bolt"));
}

/// The bracket is the same on both sides of y = 25; so are its holes.
#[test]
fn the_parts_of_the_fixtures_have_the_symmetry_they_show() {
    let of = |path: &str| {
        let all = found(&open(path, &fixture(path)).unwrap().surface, &[]);
        (0..12).filter(|n| all[*n] == ByAll).collect::<Vec<_>>()
    };
    assert_eq!(of("geometry/bracket.stl"), [1]);
    // Along y: all three planes, both diagonals between z and x, and turned about y
    assert_eq!(of("geometry/tube.stl"), [0, 1, 2, 7, 8, 10]);
    // A third hole lies beside the middle.
    assert_eq!(of("geometry/plate_with_holes.stl"), [2]);
}

/// `n` times as many cells along each edge of the same box, with lengths in a unit `unit` times as small.
fn cantilever(n: usize, unit: f64, traction: [f64; 3], more: &[Condition]) -> (Grid, Problem) {
    let grid = Grid {
        cells: [8 * n, 4 * n, 4 * n],
        size: [unit / n as f64; 3],
        origin: [-3.0 * unit, 0.0, unit],
    };
    let block = |min: [f64; 3], max: [f64; 3]| {
        let at = |p: [f64; 3]| std::array::from_fn(|d| grid.origin[d] + unit * p[d]);
        vec![Block {
            min: at(min),
            max: at(max),
        }]
    };
    let mut conditions = vec![
        Condition::Fixed {
            blocks: block([0.0; 3], [0.0, 4.0, 4.0]),
            components: [true; 3],
        },
        Condition::Load {
            blocks: block([8.0, 1.0, 0.0], [8.0, 3.0, 4.0]),
            traction,
        },
    ];
    conditions.extend_from_slice(more);
    let material = Material {
        young: 100.0,
        poisson: 0.3,
    };
    let problem = grid.problem(material, &conditions).unwrap();
    (grid, problem)
}

#[test]
fn a_box_is_compared_with_its_image_and_then_its_loads() {
    let found = |n, unit, traction| {
        let (grid, problem) = cantilever(n, unit, traction, &[]);
        symmetries_of_box(&grid, &problem)
    };
    let mut down = mirrors(ByPart, ByAll, Reversing);
    // The ends are square, but the load is not as wide as high.
    (down[5], down[6], down[9]) = (ByPart, ByPart, ByPart);
    for (n, unit) in [(1, 1.0), (3, 1.0), (1, 1e-3), (2, 1000.0)] {
        assert_eq!(found(n, unit, [0.0, 0.0, -0.7]), down, "{n} {unit}");
    }
    let mut along = down;
    along[2] = ByAll;
    assert_eq!(found(2, 1.0, [0.7, 0.0, 0.0]), along);
    let mut slanting = down;
    (slanting[1], slanting[2]) = (ByPart, ByPart);
    assert_eq!(found(2, 1.0, [0.0, 0.1, -0.7]), slanting);
}

#[test]
fn a_support_a_spring_or_an_output_on_one_side_breaks_the_symmetry_of_a_box() {
    let side = vec![Block {
        min: [1.0, 0.0, 1.0],
        max: [5.0, 0.0, 5.0],
    }];
    let spoilers = [
        Condition::Fixed {
            blocks: side.clone(),
            components: [false, false, true],
        },
        Condition::Spring {
            blocks: side.clone(),
            stiffness: [0.0, 0.0, 1.0],
        },
        Condition::Output {
            blocks: side,
            direction: [0.0, 0.0, 1.0],
        },
    ];
    for spoiler in spoilers {
        let (grid, problem) = cantilever(1, 1.0, [0.0, 0.0, -1.0], &[spoiler]);
        assert_eq!(symmetries_of_box(&grid, &problem)[1], ByPart);
    }
}

#[test]
fn a_box_is_halved_only_between_cells_and_where_its_loads_allow() {
    let (mut grid, mut problem) = cantilever(1, 1.0, [0.0, 0.0, -1.0], &[]);
    let computed = |turn| symmetry_of_box(&grid, &problem, &[turn]).unwrap().computed(grid.cells);
    assert_eq!(computed(Turn::mirror(1)), [8, 2, 4]);
    assert_eq!(computed(Turn::mirror(2)), [8, 4, 2]);
    assert_eq!(computed(Turn::mirror(0)), [8, 4, 4]);
    assert!(symmetry_of_box(&grid, &problem, &[Turn::quarter(2)]).is_err());
    grid.cells[1] = 3;
    problem = grid.problem(problem.material, &[]).unwrap();
    assert_eq!(symmetries_of_box(&grid, &problem)[1], No);
    assert!(symmetry_of_box(&grid, &problem, &[Turn::mirror(1)]).is_err());
}

#[test]
fn half_and_quarter_of_a_box_agree_with_the_whole() {
    let parameters = Parameters {
        volume_fraction: 0.6,
        ..PARAMETERS
    };
    let (grid, problem) = cantilever(3, 1.0, [0.0, 0.0, -1.0], &[]);
    let run = |chosen: &[Turn]| {
        with(|cx| {
            let mut stage = Stage::of_box(&grid, problem.clone(), chosen, parameters, None).unwrap();
            let Stage::Running(run) = &mut stage else {
                panic!("a box needs no steps before its first iteration")
            };
            while run.step(cx).unwrap() == Status::Running {}
            let mut shown = vec![0.0; run.nodes()];
            let physical = run.job().physical().as_chunks::<1>().0;
            run.read(physical, 0, shown.as_chunks_mut::<1>().0).unwrap();
            let solid = run.job_mut().solid(cx, 0.3, 0).unwrap().unwrap();
            let mut moved = vec![0.0; 3 * run.nodes()];
            run.read(solid.displacement.as_chunks::<3>().0, 0, moved.as_chunks_mut::<3>().0)
                .unwrap();
            (
                run.job().last().unwrap().compliance,
                shown,
                run.job().state().design.len(),
                moved,
            )
        })
    };
    let whole = run(&[]);
    assert_eq!((whole.1.len(), whole.2), (grid.node_count(), grid.cell_count()));
    let most = whole.3.iter().fold(0.0, |most: f32, u| most.max(u.abs()));
    // The load is the same on both sides of the first and reversed across the second.
    let (y, z) = (Turn::mirror(1), Turn::mirror(2));
    for (chosen, share) in [(&[y][..], 2), (&[z], 2), (&[y, z], 4)] {
        let half = run(chosen);
        assert_eq!((half.1.len(), half.2), (grid.node_count(), grid.cell_count() / share));
        assert!((half.0 / whole.0 - 1.0).abs() < 1e-6);
        assert!(half.1.iter().zip(&whole.1).all(|(a, b)| (a - b).abs() < 1e-4));
        assert!(half.3.iter().zip(&whole.3).all(|(a, b)| (a - b).abs() < 1e-4 * most));
    }
}
