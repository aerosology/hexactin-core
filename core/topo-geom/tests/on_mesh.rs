//! A part on its own mesh: conditions against exact sums, solid parts against formulas and references, and the density
//! read off on a grid.

mod support;

use serde_json::Value;
use support::*;
use topo_core::discretization::{CellKind, Grid};
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::mesh::Folded;
use topo_core::opt::{Optimization, State};
use topo_core::pool::NativePool;
use topo_core::problem::{Aim, Material, Parameters, Problem, Zone};
use topo_core::symmetry::Turn;
use topo_geom::place::{
    Body, FaceCondition, Per, Sampling, images, mesh_size, place_on_mesh, sampling_grid, sampling_layer,
};
use topo_geom::{Part, Surface, Volume};

const STEEL: Material = Material {
    young: 210_000.0,
    poisson: 0.3,
};

const PARAMETERS: Parameters = Parameters {
    volume_fraction: 0.4,
    penalty: 3.0,
    epsilon: 1e-6,
    filter_radius: 1.0,
    move_limit: 0.05,
    beta_interval: 10,
    beta_max: 128.0,
    max_iterations: 30,
    tolerance: 1e-5,
    max_compliance: None,
    max_displacement: None,
    max_stress: None,
    least_frequency: None,
    conservatism: None,
    bending_modes: false,
    solver_tolerance: None,
};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn placed(part: &Part, conditions: &[FaceCondition]) -> Problem {
    try_placed(part, conditions).unwrap()
}

fn try_placed(part: &Part, conditions: &[FaceCondition]) -> Result<Problem, JobError> {
    with(|cx| {
        place_on_mesh(&part.surface, volume(part), STEEL, conditions, None, false, cx).map(|(problem, _)| problem)
    })
}

fn volume(part: &Part) -> &Volume {
    part.volume.as_ref().unwrap()
}

fn fixed(triangles: Vec<u32>) -> FaceCondition {
    FaceCondition::Fixed {
        triangles,
        components: [true; 3],
    }
}

fn force(triangles: Vec<u32>, force: [f64; 3], per: Per) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per,
        aim: None,
    }
}

/// A box of 8 × 4 × 4 whose sides stay flat, but whose nodes do not lie in rows.
fn uneven(cut: Cut) -> Part {
    let wave = |x: f64, by: f64| x * (1.0 - x) * by;
    let file = bricks([6, 4, 4], cut, false, |[x, y, z]| {
        [
            8.0 * (x + wave(x, 0.5 * (y - 0.3 * z))),
            4.0 * (y + wave(y, 0.6 * (z - x))),
            4.0 * (z + wave(z, 0.4 * (x + y - 1.0))),
        ]
    });
    open("a.vtk", &file).unwrap()
}

/// The same bent, so that its sides are warped.
fn bent(cut: Cut) -> Part {
    let file = bricks([6, 4, 4], cut, false, |[x, y, z]| {
        let angle = x + 0.4 * z * y;
        [
            (6.0 + 4.0 * z) * angle.sin(),
            4.0 * y + 0.5 * x * z,
            (6.0 + 4.0 * z) * angle.cos(),
        ]
    });
    open("a.vtk", &file).unwrap()
}

fn sum(values: &[f64]) -> [f64; 3] {
    let all = values.as_chunks::<3>().0.iter();
    all.fold([0.0; 3], |s, v| [0, 1, 2].map(|d| s[d] + v[d]))
}

fn moments(surface: &Surface, triangles: &[u32]) -> (f64, [f64; 3]) {
    let mut all = (0.0, [0.0; 3]);
    for t in triangles {
        let [a, b, c] = surface.triangles[*t as usize].map(|p| surface.points[p as usize]);
        let (u, v) = ([0, 1, 2].map(|d| b[d] - a[d]), [0, 1, 2].map(|d| c[d] - a[d]));
        let n = [0, 1, 2].map(|d| u[(d + 1) % 3] * v[(d + 2) % 3] - u[(d + 2) % 3] * v[(d + 1) % 3]);
        let area = 0.5 * n.iter().map(|x| x * x).sum::<f64>().sqrt();
        all.0 += area;
        (0..3).for_each(|d| all.1[d] += area * (a[d] + b[d] + c[d]) / 3.0);
    }
    all
}

#[test]
fn force_moment_and_stiffness_are_exact() {
    for cut in CUTS {
        let part = uneven(cut);
        let (surface, points) = (&part.surface, &volume(&part).mesh.points);
        let held = where_all(surface, |p| p[0] < 1e-9);
        let end = where_all(surface, |p| p[0] > 8.0 - 1e-9);
        let (area, center) = moments(surface, &end);
        close(area, 16.0, 1e-12);
        let f = [3.0, -5.0, 7.0];
        for (per, total) in [(Per::Total, 1.0), (Per::Area, 16.0)] {
            let output = FaceCondition::Output {
                triangles: end.clone(),
                direction: f,
            };
            let mut turning = force(end.clone(), f, per);
            if let FaceCondition::Force { aim, .. } = &mut turning {
                *aim = Some(Aim::Any);
            }
            let problem = placed(
                &part,
                &[fixed(held.clone()), force(end.clone(), f, per), output, turning],
            );
            assert_eq!((problem.turning[0].force, problem.turning[0].aim), (f, Aim::Any));
            for (spread, load) in problem.turning[0].spread.iter().zip(problem.load.as_chunks::<3>().0) {
                (0..3).for_each(|c| assert!((spread * f[c] - load[c]).abs() < 1e-13));
            }
            if per == Per::Total {
                assert!(problem.output == problem.load);
            }
            let found = sum(&problem.load);
            (0..3).for_each(|d| close(found[d], f[d] * total, 1e-12));
            // Σ x × f against ∫ x dA × f
            for d in 0..3 {
                let (a, b) = ((d + 1) % 3, (d + 2) % 3);
                let loads = problem.load.as_chunks::<3>().0;
                let found: f64 = points.iter().zip(loads).map(|(x, f)| x[a] * f[b] - x[b] * f[a]).sum();
                let exact = (center[a] * f[b] - center[b] * f[a]) * total / 16.0;
                assert!(
                    (found - exact).abs() < 1e-11 * 8.0 * 16.0 * 7.0,
                    "{cut:?}: {found} {exact}"
                );
            }
            assert!(problem.springs.is_empty() && problem.face_springs.is_empty());

            let spring = FaceCondition::Spring {
                triangles: end.clone(),
                stiffness: [2.0, 0.0, 9.0],
                per,
            };
            let problem = placed(&part, &[spring.clone(), spring]);
            let found = sum(&problem.springs);
            assert_eq!(found[1], 0.0);
            close(found[0], 4.0 * total, 1e-12);
            close(found[2], 18.0 * total, 1e-12);
            let beside = points.iter().zip(problem.springs.as_chunks::<3>().0);
            beside
                .filter(|(x, _)| x[0] < 8.0 - 1e-9)
                .for_each(|(_, k)| assert_eq!(*k, [0.0; 3]));
        }
        let problem = placed(&part, &[fixed(held)]);
        for (x, held) in points.iter().zip(problem.fixed.as_chunks::<3>().0) {
            assert_eq!(*held, [x[0] < 1e-9; 3]);
        }
    }
}

/// On warped sides the area is that of the bilinear side, not that of its two triangles, and a total is still exact.
#[test]
fn a_total_is_exact_on_warped_sides_too() {
    for cut in CUTS {
        let part = bent(cut);
        let all: Vec<u32> = (0..part.surface.triangles.len() as u32).collect();
        let half: Vec<u32> = all.iter().copied().filter(|t| t % 3 == 0).collect();
        for faces in [all.clone(), half] {
            let problem = placed(
                &part,
                &[fixed(all.clone()), force(faces.clone(), [1.0, 2.0, 3.0], Per::Total)],
            );
            let found = sum(&problem.load);
            (0..3).for_each(|d| close(found[d], [1.0, 2.0, 3.0][d], 1e-12));
        }
        let problem = placed(
            &part,
            &[fixed(all.clone()), force(all.clone(), [1.0, 0.0, 0.0], Per::Area)],
        );
        close(sum(&problem.load)[0], moments(&part.surface, &all).0, 0.02);
    }
}

fn cells(volume: &Volume) -> Vec<(Vec<u32>, [f64; 3])> {
    let mut rest = &volume.mesh.nodes[..];
    let mut next = |kind: &CellKind| {
        let (own, after) = rest.split_at(kind.nodes());
        rest = after;
        let points = own.iter().map(|n| volume.mesh.points[*n as usize]);
        let center = points.fold([0.0; 3], |s, p| [0, 1, 2].map(|d| s[d] + p[d] / own.len() as f64));
        (own.to_vec(), center)
    };
    volume.mesh.kinds.iter().map(&mut next).collect()
}

#[test]
fn a_zone_has_the_cells_at_its_faces_and_reaches_as_deep_as_it_says() {
    for cut in CUTS {
        let file = bricks([6, 4, 4], cut, false, |[x, y, z]| [6.0 * x, 4.0 * y, 4.0 * z]);
        let part = open("a.vtk", &file).unwrap();
        let end = where_all(&part.surface, |p| p[0] > 6.0 - 1e-9);
        let zone = |depth: f64, zone: Zone| FaceCondition::Zone {
            triangles: end.clone(),
            depth,
            straight: false,
            zone,
        };
        for depth in [1e-6, 0.5, 1.5, 2.2, 100.0] {
            let problem = placed(&part, &[zone(depth, Zone::Solid)]);
            for ((nodes, center), found) in cells(volume(&part)).iter().zip(&problem.zones) {
                let touches = nodes.iter().any(|n| volume(&part).mesh.points[*n as usize][0] == 6.0);
                let expected = touches || 6.0 - center[0] <= depth * (1.0 + 1e-9);
                assert_eq!(*found == Zone::Solid, expected, "{cut:?} {depth} {center:?}");
            }
        }
        // The last one counts.
        let problem = placed(&part, &[zone(3.0, Zone::Solid), zone(1e-6, Zone::Void)]);
        for zone in [Zone::Solid, Zone::Void, Zone::Free] {
            assert!(problem.zones.contains(&zone));
        }
    }
}

/// Zones are joined over the images: the void one at this end empties the other end too.
#[test]
fn no_force_acts_where_the_image_of_a_zone_is_void() {
    let file = bricks([6, 4, 4], Cut::Hexahedra, false, |[x, y, z]| {
        [6.0 * x, 4.0 * y, 4.0 * z]
    });
    let part = open("a.vtk", &file).unwrap();
    let [low, top] = [0.0, 4.0].map(|z| where_all(&part.surface, |p| (p[2] - z).abs() < 1e-6));
    let zone = FaceCondition::ZoneIn {
        body: Body::Box {
            min: [0.0; 3],
            max: [2.0, 9.0, 9.0],
        },
        zone: Zone::Void,
    };
    let all = [fixed(low), force(top, [0.0, 0.0, 5.0], Per::Total), zone];
    let load = with(|cx| {
        let own = volume(&part);
        let images = images(&part.surface, &all, &[], &[Turn::mirror(0)], false, cx)?;
        let folded = Folded::by_load(&own.mesh, &images, cx)?;
        place_on_mesh(&part.surface, own, STEEL, &all, Some(&folded), false, cx)
    })
    .unwrap()
    .0
    .load;
    close(load.iter().sum(), 5.0, 1e-9);
    for (n, place) in volume(&part).mesh.points.iter().enumerate() {
        assert!(load[3 * n + 2] == 0.0 || (1.99..4.01).contains(&place[0]), "{place:?}");
    }
}

#[test]
fn a_zone_in_a_body_takes_the_force_off_its_cells() {
    for (cut, length) in CUTS.into_iter().flat_map(|cut| [1.0, 1e-3].map(|length| (cut, length))) {
        let file = bricks([6, 4, 4], cut, false, |[x, y, z]| {
            [6.0 * x, 4.0 * y, 4.0 * z].map(|x| x * length)
        });
        let part = open("a.vtk", &file).unwrap();
        let [low, top] = [0.0, 4.0].map(|z| where_all(&part.surface, |p| (p[2] / length - z).abs() < 1e-6));
        let zone = FaceCondition::ZoneIn {
            body: Body::Box {
                min: [0.0; 3],
                max: [3.0, 9.0, 9.0].map(|x| x * length),
            },
            zone: Zone::Void,
        };
        let on_top = |per| {
            [
                fixed(low.clone()),
                force(top.clone(), [0.0, 0.0, 5.0], per),
                zone.clone(),
            ]
        };
        let problem = placed(&part, &on_top(Per::Total));
        for ((_, center), found) in cells(volume(&part)).iter().zip(&problem.zones) {
            assert_eq!(
                *found == Zone::Void,
                center[0] <= 3.0 * length * (1.0 + 1e-9),
                "{cut:?} {center:?}"
            );
        }
        close(problem.load.iter().sum(), 5.0, 1e-9);
        for (n, place) in volume(&part).mesh.points.iter().enumerate() {
            assert!(
                problem.load[3 * n + 2] == 0.0 || place[0] > 2.99 * length,
                "{cut:?} {place:?}"
            );
        }
        close(
            placed(&part, &on_top(Per::Area)).load.iter().sum(),
            5.0 * 12.0 * length * length,
            1e-6,
        );
    }
}

#[test]
fn units_scale_only_what_has_a_unit() {
    let conditions = |part: &Part, length: f64| {
        let end = where_all(&part.surface, |p| p[0] > 8.0 * length * (1.0 - 1e-9));
        [
            fixed(where_all(&part.surface, |p| p[0] < 1e-9 * length)),
            force(end.clone(), [0.0, 0.0, 5.0 / (length * length)], Per::Area),
            force(end.clone(), [1.0, 2.0, 0.0], Per::Total),
            FaceCondition::Spring {
                triangles: end.clone(),
                stiffness: [3.0 / length.powi(3); 3],
                per: Per::Area,
            },
            FaceCondition::Zone {
                triangles: end,
                depth: 2.0 * length,
                straight: false,
                zone: Zone::Solid,
            },
        ]
    };
    let part = uneven(Cut::Mixed);
    let one = placed(&part, &conditions(&part, 1.0));
    let grid = sampling_grid(&part.surface, volume(&part)).unwrap();
    for length in [1e-3, 1e3] {
        let file = bricks([6, 4, 4], Cut::Mixed, false, |[x, y, z]| {
            let wave = |x: f64, by: f64| x * (1.0 - x) * by;
            [
                8.0 * length * (x + wave(x, 0.5 * (y - 0.3 * z))),
                4.0 * length * (y + wave(y, 0.6 * (z - x))),
                4.0 * length * (z + wave(z, 0.4 * (x + y - 1.0))),
            ]
        });
        let part = open("a.vtk", &file).unwrap();
        let other = placed(&part, &conditions(&part, length));
        assert_eq!((&other.fixed, &other.zones), (&one.fixed, &one.zones));
        for (a, b) in other.load.iter().zip(&one.load) {
            assert!((a - b).abs() < 1e-11);
        }
        for (a, b) in other.springs.iter().zip(&one.springs) {
            assert!((a * length - b).abs() < 1e-11);
        }
        let own = sampling_grid(&part.surface, volume(&part)).unwrap();
        assert_eq!(own.cells, grid.cells);
        close(own.size[0], grid.size[0] * length, 1e-9);
    }
}

#[track_caller]
fn refused<T>(result: Result<T, JobError>) -> String {
    match result {
        Err(JobError::BadInput(what)) => what,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("should be refused"),
    }
}

/// The cells of a VTK file of hexahedra that `keep` wants, by their numbers.
fn only(file: Vec<u8>, keep: impl Fn(usize) -> bool) -> Part {
    let text = String::from_utf8(file).unwrap();
    let (points, rest) = text.split_once("CELLS ").unwrap();
    let count: usize = rest.split(' ').next().unwrap().parse().unwrap();
    let cells = rest.lines().skip(1).take(count).enumerate();
    let kept: Vec<&str> = cells.filter(|(c, _)| keep(*c)).map(|(_, line)| line).collect();
    let n = kept.len();
    let types = "12\n".repeat(n);
    let file = format!(
        "{points}CELLS {n} {}\n{}\nCELL_TYPES {n}\n{types}",
        9 * n,
        kept.join("\n")
    );
    open("a.vtk", file.as_bytes()).unwrap()
}

fn two_boxes() -> Part {
    let file = bricks([5, 2, 2], Cut::Hexahedra, false, |[x, y, z]| {
        [5.0 * x, 2.0 * y, 2.0 * z]
    });
    // The third of the five bricks along x goes away.
    only(file, |c| c % 5 != 2)
}

#[test]
fn a_force_needs_a_body_that_is_held() {
    let part = two_boxes();
    assert_eq!(part.report.bodies, 2);
    let at = |x: f64| where_all(&part.surface, |p| p[0] == x);
    let pull = |x: f64| force(at(x), [1.0, 0.0, 0.0], Per::Total);
    assert!(try_placed(&part, &[fixed(at(0.0)), pull(2.0)]).is_ok());
    let message = refused(try_placed(&part, &[fixed(at(0.0)), pull(2.0), pull(5.0)]));
    assert!(
        message.starts_with("condition 3 (force) acts on a body that nothing holds in the x direction"),
        "{message}"
    );
    let output = FaceCondition::Output {
        triangles: at(5.0),
        direction: [0.0, 1.0, 0.0],
    };
    let message = refused(try_placed(&part, &[fixed(at(0.0)), pull(2.0), output]));
    assert!(message.starts_with("condition 3 (output) acts on a body"), "{message}");
    // Springs hold as well, but only along their directions.
    let spring = |stiffness| FaceCondition::Spring {
        triangles: at(3.0),
        stiffness,
        per: Per::Total,
    };
    assert!(try_placed(&part, &[fixed(at(0.0)), pull(5.0), spring([1.0; 3])]).is_ok());
    let message = refused(try_placed(&part, &[fixed(at(0.0)), pull(5.0), spring([1.0, 0.0, 1.0])]));
    assert!(message.contains("in the y direction"), "{message}");
}

/// The grid refuses only forces on a loose body; one without a force must not disturb the others either.
#[test]
fn a_loose_body_without_a_force_does_not_matter() {
    let part = two_boxes();
    let at = |x: f64| where_all(&part.surface, |p| p[0] == x);
    let problem = placed(&part, &[fixed(at(0.0)), force(at(2.0), [0.0, 0.0, 1.0], Per::Total)]);
    let last = optimized(&part, problem, PARAMETERS);
    assert!(last.0.last().unwrap().compliance.is_finite());
}

#[test]
fn what_does_not_fit_together_is_refused() {
    let part = uneven(Cut::Mixed);
    let all = [fixed(vec![0])];
    let refusal = |change: fn(&mut Volume, &mut Surface)| {
        let (mut own, mut surface) = (volume(&part).clone(), part.surface.clone());
        change(&mut own, &mut surface);
        with(|cx| place_on_mesh(&surface, &own, STEEL, &all, None, false, cx).map(|(problem, _)| problem))
            .err()
            .map(|e| e.to_string())
    };
    let belongs = Some("the surface does not belong to the mesh".to_string());
    assert_eq!(refusal(|_, _| ()), None);
    assert_eq!(refusal(|v, _| v.node_of_point.truncate(3)), belongs);
    assert_eq!(refusal(|v, _| v.node_of_point[0] = 1_000_000), belongs);
    assert_eq!(refusal(|v, _| v.cell_of_triangle.truncate(3)), belongs);
    assert_eq!(refusal(|v, _| v.cell_of_triangle[0] = 1_000_000), belongs);
    assert_eq!(refusal(|v, _| v.cell_of_triangle.reverse()), belongs);
    assert_eq!(refusal(|_, s| s.triangles[5][1] = 1_000_000), belongs);
    assert!(
        refusal(|v, _| v.mesh.nodes[0] = 1_000_000)
            .unwrap()
            .contains("a cell has the node")
    );
    assert!(refused(try_placed(&part, &[fixed(vec![])])).contains("condition 1 (support) has no faces"));
}

fn optimized(part: &Part, problem: Problem, parameters: Parameters) -> (Optimization, Grid, Vec<f32>) {
    let grid = sampling_grid(&part.surface, volume(part)).unwrap();
    with(|cx| {
        let mut run = Optimization::on_mesh(&volume(part).mesh, problem, parameters, None).unwrap();
        while run.step(cx).unwrap() == Status::Running {}
        let density = read(part, &grid, run.physical());
        (run, grid, density)
    })
}

fn read(part: &Part, grid: &Grid, density: &[f64]) -> Vec<f32> {
    let sampling = with(|cx| Sampling::new(&part.surface, volume(part).clone(), grid, cx)).unwrap();
    assert_eq!(sampling.len(), grid.node_count());
    let mut found = vec![f32::NAN; sampling.len()];
    sampling.read(density.as_chunks::<1>().0, found.as_chunks_mut::<1>().0);
    found
}

fn nodes_of(grid: &Grid) -> impl Iterator<Item = ([usize; 3], [f64; 3])> {
    let count = grid.cells.map(|c| c + 1);
    let (origin, size) = (grid.origin, grid.size);
    (0..grid.node_count()).map(move |n| {
        let i = [n % count[0], n / count[0] % count[1], n / count[0] / count[1]];
        (i, [0, 1, 2].map(|d| origin[d] + i[d] as f64 * size[d]))
    })
}

/// The compliance of the solid part.
fn solid(part: &Part, material: Material, conditions: &[FaceCondition]) -> f64 {
    let problem = Problem {
        material,
        ..placed(part, conditions)
    };
    let state = State {
        design: vec![1.0; volume(part).mesh.kinds.len()],
        iterations: 0,
        beta: 1.0,
        contact: vec![],
        asymptotes: vec![],
        finished: vec![],
    };
    let parameters = Parameters {
        volume_fraction: 1.0,
        max_iterations: 1,
        ..PARAMETERS
    };
    with(|cx| {
        let mut run = Optimization::on_mesh(&volume(part).mesh, problem, parameters, Some(state)).unwrap();
        run.step(cx).unwrap();
        run.last().unwrap().compliance
    })
}

/// How far a part from [`bricks`] is from its reference (fixtures/README.md, "Solid parts"), in percent; below 0 it is
/// too stiff.
fn error(name: &str, part: &Part, held: Vec<u32>, loaded: Vec<u32>) -> f64 {
    let file: Value = serde_json::from_slice(&fixture(&format!("reference/{name}.json"))).unwrap();
    let number = |v: &Value| v.as_f64().unwrap();
    let load = file["conditions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["type"] == "force")
        .unwrap();
    let per = if load["per"] == "area" { Per::Area } else { Per::Total };
    let conditions = [
        fixed(held),
        force(loaded, [0, 1, 2].map(|d| number(&load["force"][d])), per),
    ];
    let material = Material {
        young: number(&file["material"]["young"]),
        poisson: number(&file["material"]["poisson"]),
    };
    100.0 * (solid(part, material, &conditions) / number(&file["compliance"]) - 1.0)
}

fn tube(cut: Cut, n: usize) -> f64 {
    let file = bricks([12 * n, 2 * n, 12 * n], cut, true, |[u, r, y]| {
        let (r, angle) = (2.5 + 2.0 * r, 2.0 * std::f64::consts::PI * u);
        [5.0 + r * angle.sin(), 30.0 * y, 5.0 + r * angle.cos()]
    });
    let part = open("a.vtk", &file).unwrap();
    let at = |y: f64| where_all(&part.surface, |p| (p[1] - y).abs() < 1e-9);
    error("solid_tube", &part, at(0.0), at(30.0))
}

fn round_cantilever(cut: Cut, n: usize) -> f64 {
    let file = bricks([16 * n, 4 * n, 4 * n], cut, false, |[x, y, z]| {
        let angle = std::f64::consts::PI * (z - 0.5);
        [x * (40.0 + 6.0 * angle.cos()), 10.0 * y, 6.0 + 6.0 * angle.sin()]
    });
    let part = open("a.vtk", &file).unwrap();
    let round = |[x, _, z]: [f64; 3]| x > 40.0 - 1e-9 && ((x - 40.0).powi(2) + (z - 6.0).powi(2) - 36.0).abs() < 1e-6;
    let (held, loaded) = (
        where_all(&part.surface, |p| p[0] < 1e-9),
        where_all(&part.surface, round),
    );
    error("solid_round_cantilever", &part, held, loaded)
}

/// Linear cells are too stiff, by an error that falls with the square of their size: the limit is the reference.
#[test]
fn solid_parts_run_to_the_references_as_the_mesh_gets_finer() {
    for (name, of) in [
        ("tube", tube as fn(Cut, usize) -> f64),
        ("cantilever", round_cantilever),
    ] {
        for cut in CUTS {
            let errors = [1, 2, 3].map(|n| of(cut, n));
            let limit = errors[2] + (errors[2] - errors[1]) * 4.0 / 5.0;
            println!("{name} {cut:?}: {errors:.3?} %, to {limit:.3} %");
            assert!(errors[0] < 2.0 * errors[1] && errors[1] < 1.8 * errors[2] && errors[2] < 0.0);
            assert!(limit.abs() < 0.3 * errors[2].abs());
        }
    }
}

/// A linear density comes out exactly in the part, and just outside of it as on the surface nearby.
#[test]
fn a_linear_density_is_read_off_exactly() {
    // How far a place is in the box of `uneven`, or in that of `bent` before it was bent: positive inside.
    let in_box = |p: [f64; 3], size: [f64; 3]| (0..3).fold(f64::MAX, |m, d| m.min(p[d]).min(size[d] - p[d]));
    let in_bent = |[x, y, z]: [f64; 3]| {
        let up = ((x * x + z * z).sqrt() - 6.0) / 4.0;
        let angle = x.atan2(z);
        let across = (y - 0.5 * up * angle) / (4.0 - 0.2 * up * up);
        in_box([angle - 0.4 * up * across, across, up], [1.0; 3])
    };
    for (cut, warped) in CUTS.iter().flat_map(|cut| [(*cut, false), (*cut, true)]) {
        let part = if warped { bent(cut) } else { uneven(cut) };
        let linear = |[x, y, z]: [f64; 3]| 0.3 + 0.02 * x - 0.03 * y + 0.01 * z;
        let density: Vec<f64> = volume(&part).mesh.points.iter().map(|p| linear(*p)).collect();
        let grid = sampling_grid(&part.surface, volume(&part)).unwrap();
        let found = read(&part, &grid, &density);
        let (mut inside, mut empty) = (0, 0);
        for ((_, p), found) in nodes_of(&grid).zip(&found) {
            let depth = if warped {
                in_bent(p) - 0.02
            } else {
                in_box(p, [8.0, 4.0, 4.0])
            };
            let away = (f64::from(*found) - linear(p)).abs();
            if depth > 0.0 {
                assert!(away < 1e-6, "{cut:?}: {away} at {p:?}");
                inside += 1;
            } else if *found == 0.0 {
                empty += 1;
            } else {
                assert!(away < 0.04 * 3f64.sqrt() * grid.size[0], "{cut:?}: {away} at {p:?}");
            }
        }
        assert!(inside > 500, "{inside}");
        // The box fills its grid, so every node is in it or beside it; the bent one leaves corners.
        assert_eq!(empty > 0, warped, "{cut:?}: {empty}");
    }
}

/// What the grid shows of a result against the density of the mesh itself, read off three times as finely.
#[test]
fn the_grid_shows_the_same_material() {
    for cut in CUTS {
        let part = uneven(cut);
        let conditions = [
            fixed(where_all(&part.surface, |p| p[0] < 1e-9)),
            force(
                where_all(&part.surface, |p| p[0] > 8.0 - 1e-9),
                [0.0, 0.0, -1.0],
                Per::Total,
            ),
        ];
        let (run, grid, coarse) = optimized(&part, placed(&part, &conditions), PARAMETERS);
        assert!(run.last().unwrap().beta >= 8.0);
        let finer = Grid {
            cells: grid.cells.map(|c| 3 * c),
            size: grid.size.map(|h| h / 3.0),
            origin: grid.origin,
        };
        let fine = read(&part, &finer, run.physical());
        let count = grid.cells.map(|c| c + 1);
        let between = |i: [usize; 3]| -> f64 {
            let at = |corner: usize| {
                let (mut n, mut weight) = ([0; 3], 1.0);
                for d in 0..3 {
                    let t = (i[d] % 3) as f64 / 3.0;
                    let far = corner >> d & 1;
                    n[d] = (i[d] / 3 + far).min(grid.cells[d]);
                    weight *= if far == 1 { t } else { 1.0 - t };
                }
                weight * f64::from(coarse[n[0] + count[0] * (n[1] + count[1] * n[2])])
            };
            (0..8).map(at).sum()
        };
        let (mut both, mut shown, mut real) = (0, 0, 0);
        for ((i, p), value) in nodes_of(&finer).zip(&fine) {
            if (0..3).all(|d| (0.0..=[8.0, 4.0, 4.0][d]).contains(&p[d])) {
                let (a, b) = (between(i) >= 0.5, *value >= 0.5);
                shown += usize::from(a);
                real += usize::from(b);
                both += usize::from(a && b);
            }
        }
        let share = |n: usize| n as f64 / real as f64;
        println!("{cut:?}: volume {:.4}, in common {:.4}", share(shown), share(both));
        assert!((share(shown) - 1.0).abs() < 0.01 && share(both) > 0.97);
    }
}

/// Two blocks that share a node, or an edge, would turn against each other like at a hinge.
#[test]
fn blocks_joined_at_a_node_or_an_edge_do_not_hold_each_other() {
    for layers in [4, 2] {
        let file = bricks([4, 4, layers], Cut::Hexahedra, false, |[x, y, z]| {
            [4.0 * x, 4.0 * y, layers as f64 * z]
        });
        let part = only(file, |c| {
            let (low_x, low_y, low_z) = (c % 4 < 2, c / 4 % 4 < 2, c / 16 < 2);
            low_x == low_y && (layers == 2 || low_x == low_z)
        });
        let at = |x: f64| where_all(&part.surface, |p| p[0] == x);
        let pull = force(at(4.0), [1.0, 0.0, 0.0], Per::Total);
        let message = refused(try_placed(&part, &[fixed(at(0.0)), pull.clone()]));
        assert!(
            message.contains("on a body that nothing holds in the x direction"),
            "{message}"
        );
        assert!(try_placed(&part, &[fixed(at(0.0)), fixed(at(2.0)), pull]).is_ok());
    }
}

/// A surface that touches itself along an edge has no volume, but its cells do.
#[test]
fn a_part_that_touches_itself_along_an_edge_is_computed() {
    let file = bricks([4, 4, 2], Cut::Hexahedra, false, |[x, y, z]| {
        [4.0 * x, 4.0 * y, 2.0 * z]
    });
    let part = only(file, |c| ![5, 10].contains(&(c % 16)));
    assert_eq!(part.report.volume, None);
    let own = volume(&part);
    let (nodes, size) = mesh_size(&own.mesh).unwrap();
    assert_eq!(nodes, 75);
    close(size, 28.0, 1e-12);
    let at = |x: f64| where_all(&part.surface, |p| p[0] == x);
    let problem = placed(&part, &[fixed(at(0.0)), force(at(4.0), [1.0, 0.0, 0.0], Per::Total)]);
    let (run, ..) = optimized(&part, problem, PARAMETERS);
    assert!(run.last().unwrap().compliance.is_finite());
}

/// Two cubes far apart: their box has room for far more nodes than there may be.
#[test]
fn the_grid_stays_small_in_a_large_box() {
    let file = bricks([5, 1, 1], Cut::Hexahedra, false, |[x, y, z]| {
        let away = if x > 0.5 { 100.0 } else { 0.0 };
        [5.0 * x + away, y + away, z + away]
    });
    let part = only(file, |c| c == 0 || c == 4);
    let grid = sampling_grid(&part.surface, volume(&part)).unwrap();
    assert!((14_000_000..=16_000_000).contains(&grid.node_count()));
    let shown = read(&part, &grid, &vec![1.0; volume(&part).mesh.points.len()]);
    // One up to three diagonals of a cell of the grid away from a cube.
    let far = 3.0 * grid.size[0] * 3f64.sqrt() * 1.001;
    for ((_, p), value) in nodes_of(&grid).zip(&shown) {
        let to_cube = |corner: [f64; 3]| {
            let beyond = |d: usize| (corner[d] - p[d]).max(p[d] - corner[d] - 1.0).max(0.0);
            (0..3).map(|d| beyond(d).powi(2)).sum::<f64>().sqrt()
        };
        let away = to_cube([0.0; 3]).min(to_cube([104.0, 100.0, 100.0]));
        assert!(*value == if away <= far { 1.0 } else { 0.0 } || (away - far).abs() < 0.01 * far);
    }
}

/// A thin rod across a large box, in space and in a plane: the grid is finer than the mesh in any unit.
#[test]
fn a_thin_part_is_shown_as_fine_as_it_is_computed() {
    for (long, layers) in [(160, 4), (1500, 1)] {
        let cells = [1e-3, 1.0, 1e3].map(|unit| {
            let file = bricks([long, 4, layers], Cut::Hexahedra, false, |[x, y, z]| {
                let (a, b) = ((long as f64 * x) / 2f64.sqrt(), (4.0 * y) / 2f64.sqrt());
                let up = if layers > 1 { long as f64 * x / 2f64.sqrt() } else { 0.0 };
                [a - b, a + b, up + layers as f64 * z].map(|p| p * unit)
            });
            let part = open("a.vtk", &file).unwrap();
            let grid = if layers > 1 {
                sampling_grid(&part.surface, volume(&part)).unwrap()
            } else {
                sampling_layer(&part.surface, volume(&part)).unwrap()
            };
            let (nodes, size) = mesh_size(&volume(&part).mesh).unwrap();
            let share = size / nodes as f64;
            let distance = if layers > 1 {
                share.cbrt()
            } else {
                (2.0 * share / unit).sqrt()
            };
            assert!(grid.size[0] < 0.601 * distance, "{} {distance}", grid.size[0]);
            assert!(grid.node_count() > 2_000_000);
            grid.cells
        });
        assert!(cells.iter().all(|c| *c == cells[1]), "{cells:?}");
    }
}

/// Long thin cells across the axes: their boxes have hundreds of times the nodes that lie in them.
#[test]
fn long_cells_across_the_axes_are_read_off_like_others() {
    let turned = |[x, y, z]: [f64; 3]| {
        let (a, b) = (100.0 * x, 5.0 * y);
        [0.6 * a - 0.8 * b, 0.8 * a + 0.6 * b, 5.0 * z + 0.5 * a]
    };
    let part = open("a.vtk", &bricks([2, 12, 12], Cut::Mixed, false, turned)).unwrap();
    let own = volume(&part);
    let grid = sampling_grid(&part.surface, own).unwrap();
    let height = |p: [f64; 3]| 1.0 + 0.01 * (0.6 * p[0] + 0.8 * p[1]);
    let density: Vec<f64> = own.mesh.points.iter().map(|p| height(*p)).collect();
    let shown = read(&part, &grid, &density);
    let (mut inside, reach) = (0, grid.size[0] * 3f64.sqrt());
    for ((_, p), value) in nodes_of(&grid).zip(&shown) {
        let (a, b) = (0.6 * p[0] + 0.8 * p[1], 0.6 * p[1] - 0.8 * p[0]);
        let own = [a / 100.0, b / 5.0, (p[2] - 0.5 * a) / 5.0];
        // Beside the part the density of the nearest place on its side counts, which is that of the same place along it.
        let beside =
            (b.max(5.0 - b) - 5.0).max(0.0) < 0.9 * reach && [own[0], own[2]].iter().all(|x| (0.1..0.9).contains(x));
        if beside || own.iter().all(|x| (0.001..0.999).contains(x)) {
            inside += 1;
            close(f64::from(*value), height(p), 1e-6);
        }
    }
    assert!(inside > 1000, "{inside}");
}

/// Nodes that no cell uses change neither the filter that is suggested from the size of the mesh nor the memory nor the grid.
#[test]
fn nodes_without_a_cell_count_for_nothing() {
    let part = uneven(Cut::Hexahedra);
    let mut own = volume(&part).clone();
    let of = |v: &Volume| {
        let grid = sampling_grid(&part.surface, v).unwrap();
        (
            mesh_size(&v.mesh).unwrap(),
            topo_core::mesh::memory(&v.mesh),
            grid.cells,
        )
    };
    let before = of(&own);
    own.mesh.points.extend([[1.0; 3]; 20_000]);
    assert_eq!(of(&own), before);
    assert_eq!(before.0.0, 175);
}
