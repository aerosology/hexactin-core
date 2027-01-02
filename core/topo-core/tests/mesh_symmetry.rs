//! What is computed on a share of a free mesh agrees with the whole.

use std::f64::consts::PI;
use topo_core::discretization::{CellKind, Mesh};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::mesh::{Folded, Match, turns_of};
use topo_core::opt::{Optimization, Stress};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Contact, FaceSpring, Material, PAIRS, Parameters, Problem, Turning, Zone};
use topo_core::symmetry::{Image, Loads, Turn};

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 0.8,
    move_limit: 0.05,
    beta_interval: 5,
    beta_max: 8.0,
    max_iterations: 14,
    tolerance: 1e-9,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

/// Around a ring, from its inner to its outer side, and along its axis.
const CELLS: [usize; 3] = [16, 3, 4];

/// Cells lie on both sides of the planes x, y, z = 0 and x = ±y, and of the middle.
fn ring(size: f64) -> Mesh {
    let [around, out, up] = CELLS;
    let number = |i: usize, j: usize, k: usize| (i % around + around * (j + (out + 1) * k)) as u32;
    let mut mesh = Mesh::default();
    for n in 0..around * (out + 1) * (up + 1) {
        let [angle, j, k] = [n % around, n / around % (out + 1), n / around / (out + 1)];
        let (s, c) = (2.0 * PI * angle as f64 / around as f64).sin_cos();
        let r = 2.0 + 0.7 * j as f64;
        mesh.points
            .push([r * c, r * s, 0.8 * k as f64 - 1.6].map(|x| size * (x + 7.0)));
    }
    for n in 0..around * out * up {
        let [i, j, k] = [n % around, n / around % out, n / around / out];
        mesh.kinds.push(CellKind::Hexahedron);
        for k in [k, k + 1] {
            mesh.nodes.extend([
                number(i, j, k),
                number(i, j + 1, k),
                number(i + 1, j + 1, k),
                number(i + 1, j, k),
            ]);
        }
    }
    mesh
}

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// The force on each node of the outer side, as a function of its place seen from the middle.
fn problem(mesh: &Mesh, size: f64, force: impl Fn([f64; 3]) -> [f64; 3]) -> Problem {
    let material = Material {
        young: 100.0,
        poisson: 0.3,
    };
    let mut problem = Problem::new(material, mesh.kinds.len(), mesh.points.len()).unwrap();
    for (node, p) in mesh.points.iter().enumerate() {
        let p = p.map(|x| x / size - 7.0);
        if p[0].hypot(p[1]) > 4.0 {
            problem.load[3 * node..][..3].copy_from_slice(&force(p));
        } else if p[0].hypot(p[1]) < 2.1 && p[2].abs() > 1.5 {
            problem.fixed[3 * node..][..3].fill(true);
        }
    }
    problem
}

/// After each iteration, then the physical densities, displacement and stress on the whole mesh.
struct Outcome {
    rows: Vec<[f64; 4]>,
    fields: [Vec<f64>; 3],
}

fn run(mesh: &Mesh, problem: &Problem, parameters: Parameters, chosen: &[Image], threads: usize) -> Outcome {
    with(threads, |cx| {
        let folded = Folded::new(mesh, chosen, cx).unwrap();
        let mut job = Optimization::on_folded_mesh(mesh, &folded, problem.clone(), parameters, None).unwrap();
        let mut rows = vec![];
        while job.step(cx).unwrap() == Status::Running {
            rows.extend(
                job.last()
                    .map(|i| [i.compliance, i.volume, i.change, i.output.unwrap_or(1.0)]),
            );
        }
        let solid = job.solid(cx, 0.5, 0).unwrap().unwrap();
        rows.push([solid.output.unwrap_or(1.0); 4]);
        let one = |values: &[f64]| folded.unfold(values.as_chunks::<1>().0, 0).unwrap().into_flattened();
        Outcome {
            rows,
            fields: [
                one(job.physical()),
                folded
                    .unfold(solid.displacement.as_chunks::<3>().0, 0)
                    .unwrap()
                    .into_flattened(),
                one(&solid.stress),
            ],
        }
    })
}

fn compare(mesh: &Mesh, problem: &Problem, parameters: Parameters, chosen: &[Image], share: usize) {
    let whole = run(mesh, problem, parameters, &[], 3);
    let part = run(mesh, problem, parameters, chosen, 1);
    let folded = with(1, |cx| Folded::new(mesh, chosen, cx)).unwrap();
    assert_eq!(
        (folded.copies(), folded.mesh.kinds.len() * share),
        (share, mesh.kinds.len())
    );
    let threads = run(mesh, problem, parameters, chosen, 3);
    assert!(part.rows == threads.rows && part.fields == threads.fields);
    assert!(part.rows.len() > 5 && part.rows.len() == whole.rows.len());
    for (part, whole) in part.rows.iter().zip(&whole.rows) {
        assert!((part[0] / whole[0] - 1.0).abs() < 1e-6, "{part:?} {whole:?}");
        assert!((part[3] / whole[3] - 1.0).abs() < 1e-5, "{part:?} {whole:?}");
        assert!(
            (part[1] - whole[1]).abs() < 1e-6 && (part[2] - whole[2]).abs() < 1e-5,
            "{part:?} {whole:?}"
        );
    }
    let names = ["density", "displacement", "stress"];
    for (name, (part, whole)) in names.iter().zip(part.fields.iter().zip(&whole.fields)) {
        let largest = whole.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let off = part.iter().zip(whole).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        assert!(off < 1e-5 * largest, "{name}: {}", off / largest);
    }
}

fn image(turn: Turn, loads: Loads) -> Image {
    Image {
        turn,
        loads: Some(loads),
    }
}

fn diagonal() -> Turn {
    Turn::diagonal([0, 1], false)
}

/// Pulled outwards on two sides and pushed inwards on the two between them: a mirroring along x or y keeps that, one
/// across a diagonal reverses it.
fn oval([x, y, _]: [f64; 3]) -> [f64; 3] {
    let by = (x * x - y * y) / 50.0;
    [by * x, by * y, 0.0]
}

fn twist([x, y, _]: [f64; 3]) -> [f64; 3] {
    [-0.1 * y, 0.1 * x, 0.0]
}

#[test]
fn a_share_with_loads_that_are_kept_or_reversed_agrees_with_the_whole() {
    use Loads::{Kept, Reversed};
    let [x, y, z] = [0, 1, 2].map(Turn::mirror);
    let bent = Parameters {
        bending_modes: true,
        solver_tolerance: None,
        ..PARAMETERS
    };
    let mesh = ring(1.0);
    let ovals = problem(&mesh, 1.0, oval);
    compare(&mesh, &ovals, PARAMETERS, &[image(x, Kept)], 2);
    // The planes of this share meet at 45°.
    let all = [image(x, Kept), image(diagonal(), Reversed), image(z, Kept)];
    compare(&mesh, &ovals, bent, &all, 16);
    let twisted = problem(&mesh, 1.0, twist);
    compare(&mesh, &twisted, PARAMETERS, &[image(diagonal(), Reversed)], 2);
    let all = [x, y, z].map(|turn| image(turn, if turn == z { Kept } else { Reversed }));
    compare(&mesh, &twisted, bent, &all, 8);
}

/// Three loads on a wedge of 45° whose planes do something else to each
#[test]
fn a_share_agrees_with_the_whole_where_each_load_has_mirrorings_of_its_own() {
    use Loads::{Kept, Reversed};
    let mesh = ring(1.0);
    let outwards = |[x, y, _]: [f64; 3]| [0.1 * x, 0.1 * y, 0.0];
    let mut all = problem(&mesh, 1.0, oval);
    for force in [&twist as &dyn Fn([f64; 3]) -> [f64; 3], &outwards] {
        all.load.extend(problem(&mesh, 1.0, force).load);
    }
    let of = |along_x, across| {
        let z = image(Turn::mirror(2), Kept);
        vec![image(Turn::mirror(0), along_x), image(diagonal(), across), z]
    };
    let images = [of(Kept, Reversed), of(Reversed, Reversed), of(Kept, Kept)];
    let found = |images: &[Vec<Image>]| {
        with(3, |cx| {
            let folded = Folded::by_load(&mesh, images, cx).unwrap();
            let mut job = Optimization::on_folded_mesh(&mesh, &folded, all.clone(), PARAMETERS, None).unwrap();
            let design = vec![0.7; job.zones().len()];
            let compliances = job.evaluate(cx, design, 2.0, Stress::Nothing).unwrap().compliances;
            let fields: Vec<_> = (0..3)
                .map(|load| {
                    let solid = job.solid(cx, 0.5, load).unwrap().unwrap();
                    let moved = folded.unfold(solid.displacement.as_chunks::<3>().0, load).unwrap();
                    (compliances[load].0, moved.into_flattened())
                })
                .collect();
            (folded.copies(), fields)
        })
    };
    let ((one, whole), (copies, share)) = (found(&[vec![]]), found(&images));
    assert_eq!((one, copies), (1, 16));
    for ((c, u), (whole_c, whole_u)) in share.iter().zip(&whole) {
        assert!((c / whole_c - 1.0).abs() < 1e-6, "{c} {whole_c}");
        let largest = whole_u.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let off = u.iter().zip(whole_u).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        assert!(off < 1e-5 * largest, "{}", off / largest);
    }
}

#[test]
fn a_share_with_weight_agrees_with_the_whole() {
    let mesh = ring(1.0);
    let mut ovals = problem(&mesh, 1.0, oval);
    ovals.body_force = vec![[0.0, 0.03, -0.05]];
    compare(&mesh, &ovals, PARAMETERS, &[image(Turn::mirror(0), Loads::Kept)], 2);
    let mut twisted = problem(&mesh, 1.0, twist);
    twisted.body_force = vec![[0.04, -0.04, 0.0]];
    compare(&mesh, &twisted, PARAMETERS, &[image(diagonal(), Loads::Reversed)], 2);
}

/// Each force as if it acted along an axis is kept or reversed for itself, beside fixed forces and a weight.
#[test]
fn a_share_with_uncertain_directions_agrees_with_the_whole() {
    let [x, z] = [0, 2].map(Turn::mirror);
    for size in [1.0, 1e-3] {
        let mesh = ring(size);
        // On the outer side, where the inner one is held above and below
        let mut pulled = problem(&mesh, size, |_| [0.0, 0.01, 0.0]);
        let spread = |from: f64| -> Vec<f64> {
            let pulls = problem(&mesh, size, |[_, y, _]| [if y > from { 0.02 } else { 0.0 }, 0.0, 0.0]).load;
            pulls.as_chunks::<3>().0.iter().map(|f| f[0]).collect()
        };
        let turning = |from, force, aim| Turning {
            spread: spread(from),
            force,
            aim,
        };
        pulled.turning = vec![
            turning(3.0, [0.0, 2.0, 0.0], Aim::Any),
            turning(-9.0, [0.0, -1.0, 0.0], Aim::Around { normal: 0, angle: 40.0 }),
        ];
        let parameters = Parameters {
            conservatism: Some(0.7),
            filter_radius: PARAMETERS.filter_radius * size,
            ..PARAMETERS
        };
        let kept = [image(x, Loads::Kept), image(z, Loads::Kept)];
        compare(&mesh, &pulled, parameters, &kept[..1], 2);
        compare(&mesh, &pulled, parameters, &kept, 4);
        pulled.body_force = vec![[0.0, 0.03 / size.powi(3), 0.0]];
        compare(&mesh, &pulled, parameters, &kept, 4);

        pulled.body_force = vec![];
        pulled.load.fill(0.0);
        for turning in &mut pulled.turning {
            turning.force = [0.0, 0.0, 2.0];
        }
        compare(&mesh, &pulled, parameters, &[kept[0], image(z, Loads::Reversed)], 4);
    }
}

#[test]
fn a_plane_between_two_axes_takes_no_share_with_uncertain_directions() {
    let mesh = ring(1.0);
    let mut turning = problem(&mesh, 1.0, |_| [0.0; 3]);
    turning.turning = vec![Turning {
        spread: vec![1.0; mesh.points.len()],
        force: [0.0, 0.0, 1.0],
        aim: Aim::Any,
    }];
    for (held, node) in turning
        .fixed
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&mut turning.turning[0].spread)
    {
        *node = if held[0] { 0.0 } else { *node };
    }
    let parameters = Parameters {
        conservatism: Some(1.0),
        ..PARAMETERS
    };
    let start = |loads| {
        let chosen = Image {
            turn: diagonal(),
            loads,
        };
        let folded = with(1, |cx| Folded::new(&mesh, &[chosen], cx)).unwrap();
        Optimization::on_folded_mesh(&mesh, &folded, turning.clone(), parameters, None).err()
    };
    let refused = start(Some(Loads::Kept)).unwrap().to_string();
    assert!(refused.contains("normal to an axis"), "{refused}");
    assert_eq!(start(None), None);
}

/// Springs at nodes and over faces, contacts and zones, also with small units.
#[test]
fn springs_contacts_and_zones_are_shared_as_well() {
    let chosen = [Turn::mirror(1), Turn::mirror(2), diagonal()].map(|turn| image(turn, Loads::Kept));
    for size in [1.0, 1e-3] {
        let mesh = ring(size);
        let mut problem = problem(&mesh, size, |[x, y, _]| [-0.1 * x, -0.1 * y, 0.0]);
        problem.springs = vec![0.0; problem.load.len()];
        for (node, p) in mesh.points.iter().enumerate() {
            if (p[2] / size - 7.0).abs() < 0.1 {
                problem.springs[3 * node..][..3].copy_from_slice(&[0.5 * size, 0.5 * size, 2.0 * size]);
            }
        }
        let [around, out, up] = CELLS;
        for cell in 0..mesh.kinds.len() {
            let [i, j, k] = [cell % around, cell / around % out, cell / around / out];
            if k == 0 || k == up - 1 {
                // The corners on the lower or upper side
                let on = |c: usize| (c > 3) == (k > 0);
                let area = 0.4 * size * size;
                let spring = |stiffness: f64| FaceSpring {
                    cell,
                    shape: PAIRS.map(|(a, b)| if on(a) && on(b) { area / 16.0 } else { 0.0 }),
                    stiffness: [0.0, 0.0, stiffness / size],
                };
                if j == 1 {
                    problem.face_springs.push(spring(5.0));
                } else if j == 0 {
                    problem.contacts.push(Contact {
                        spring: spring(40.0),
                        push: [0.0, 0.0, if k == 0 { -1.0 } else { 1.0 }],
                    });
                }
            }
            if j == 2 && [0, 3, 4, 7, 8, 11, 12, 15].contains(&i) {
                problem.zones[cell] = Zone::Solid;
            }
        }
        let parameters = Parameters {
            filter_radius: 0.8 * size,
            ..PARAMETERS
        };
        compare(&mesh, &problem, parameters, &chosen, 16);
    }
}

#[test]
fn a_zone_counts_for_all_its_images() {
    let mesh = ring(1.0);
    let chosen = [
        image(Turn::mirror(0), Loads::Reversed),
        image(Turn::mirror(1), Loads::Reversed),
    ];
    let with_zones = |cells: &[usize]| {
        let mut problem = problem(&mesh, 1.0, twist);
        cells.iter().for_each(|cell| problem.zones[*cell] = Zone::Solid);
        run(&mesh, &problem, PARAMETERS, &chosen, 2)
    };
    let all = with_zones(&[33, 38, 41, 46]);
    assert!(all.fields == with_zones(&[33]).fields && all.fields == with_zones(&[46]).fields);
    assert!(all.fields != with_zones(&[]).fields);
}

/// Held along x, the image across x = y is held along y, and a node on that plane along both.
#[test]
fn a_held_node_counts_for_all_its_images() {
    let mesh = ring(1.0);
    let chosen = [image(diagonal(), Loads::Kept), image(Turn::mirror(2), Loads::Kept)];
    let folded = with(1, |cx| Folded::new(&mesh, &chosen, cx)).unwrap();
    // At the lower end by the angle, and those at the upper end
    let top = CELLS[0] * (CELLS[1] + 1) * CELLS[2];
    let held = |all: &[(usize, usize)]| {
        let mut fixed = vec![false; 3 * mesh.points.len()];
        all.iter().for_each(|(node, c)| fixed[3 * node + c] = true);
        fixed
    };
    let joined = |node: usize| {
        let mut fixed = held(&[(node, 0)]);
        folded.join_fixed(&mut fixed).unwrap();
        fixed
    };
    let beside = held(&[(1, 0), (3, 1), (top + 1, 0), (top + 3, 1)]);
    assert!(joined(1) == beside && joined(top + 1) == beside);
    let on_plane = held(&[(2, 0), (2, 1), (top + 2, 0), (top + 2, 1)]);
    assert!(joined(2) == on_plane && joined(top + 2) == on_plane);
}

/// With its movement and the limit of the whole.
#[test]
fn a_share_of_a_mechanism_agrees_with_the_whole() {
    let mesh = ring(1.0);
    let mut problem = problem(&mesh, 1.0, oval);
    problem.output = vec![0.0; problem.load.len()];
    for (node, p) in mesh.points.iter().enumerate() {
        let [x, y, z] = p.map(|x| x - 7.0);
        if x.hypot(y) > 4.0 && z.abs() < 0.1 {
            problem.output[3 * node..][..3].copy_from_slice(&[-0.1 * x, 0.1 * y, 0.0]);
        }
    }
    let parameters = Parameters {
        max_compliance: Some(3.0),
        ..PARAMETERS
    };
    let chosen = [image(Turn::mirror(0), Loads::Kept), image(diagonal(), Loads::Reversed)];
    compare(&mesh, &problem, parameters, &chosen, 8);
}

#[test]
fn what_takes_no_share_makes_the_design_symmetric() {
    let mesh = ring(1.0);
    let problem = problem(
        &mesh,
        1.0,
        |[x, y, z]| if x > 3.0 { [0.0, 0.1 + 0.02 * y, z] } else { [0.0; 3] },
    );
    let turn = |turn| Image { turn, loads: None };
    with(2, |cx| {
        for chosen in [
            vec![turn(Turn::quarter(2))],
            vec![turn(Turn::quarter(2)), image(Turn::mirror(2), Loads::Kept)],
        ] {
            let folded = Folded::new(&mesh, &chosen, cx).unwrap();
            assert_eq!(folded.copies(), chosen.len());
            let mut job = Optimization::on_folded_mesh(&mesh, &folded, problem.clone(), PARAMETERS, None).unwrap();
            while job.step(cx).unwrap() == Status::Running {}
            let design = &job.state().design;
            let (around, layer) = (CELLS[0], CELLS[0] * CELLS[1]);
            for (cell, x) in design.iter().enumerate() {
                let turned = cell / around * around + (cell + around / 4) % around;
                assert_eq!(*x, design[turned]);
            }
            assert_eq!(design.len(), mesh.kinds.len() / chosen.len());
            assert!((0..layer).any(|c| (design[c] - design[c + layer]).abs() > 1e-3));
        }
    });
}

#[test]
fn a_mesh_that_is_not_mirrored_or_has_cells_on_the_plane_is_refused() {
    with(1, |cx| {
        let mirrors = [
            Turn::mirror(0),
            Turn::mirror(2),
            diagonal(),
            Turn::quarter(2),
            Turn::quarter(0),
        ];
        let mut mesh = ring(1e-3);
        let turns = |mesh: &Mesh| turns_of(mesh, &mirrors, cx).unwrap();
        let all = [Match::Divided, Match::Divided, Match::Divided, Match::Whole, Match::No];
        assert_eq!(turns(&mesh), all);
        // Digits that a text file cuts off
        for p in &mut mesh.points {
            *p = p.map(|x| (x * 1e8).round() / 1e8);
        }
        assert_eq!(turns(&mesh), all);

        // Turned by half a cell the planes go through the middle of cells.
        let (s, c) = (PI / CELLS[0] as f64).sin_cos();
        let mut turned = mesh.clone();
        for p in &mut turned.points {
            let [x, y] = [p[0] - 7e-3, p[1] - 7e-3];
            (p[0], p[1]) = (c * x - s * y + 7e-3, s * x + c * y + 7e-3);
        }
        assert_eq!(
            turns(&turned),
            [Match::Whole, Match::Divided, Match::Whole, Match::Whole, Match::No]
        );

        // One point moved, and one cell that is missing
        let mut moved = mesh.clone();
        moved.points[3][0] += 1e-4;
        assert_eq!(turns(&moved), [Match::No; 5]);
        let mut open = mesh.clone();
        open.kinds.pop();
        open.nodes.truncate(open.nodes.len() - 8);
        assert_eq!(turns(&open), [Match::No; 5]);
        let refused = Folded::new(&open, &[image(Turn::mirror(0), Loads::Kept)], cx);
        assert!(matches!(refused.err(), Some(JobError::BadInput(_))));
    });
}
