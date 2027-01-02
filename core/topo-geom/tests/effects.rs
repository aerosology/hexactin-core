//! How loads move the finished part and how supports hold it.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, Status};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Parameters, Zone};
use topo_core::symmetry::Turn;
use topo_geom::place::{Effect, FaceCondition, Per, Spot, plan, sampling_grid};
use topo_geom::run::{PartInGrid, Stage, Start};
use topo_geom::{Part, Surface};

type Vec3 = [f64; 3];

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [0, 1, 2].map(|d| a[d] + b[d])
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [0, 1, 2].map(|d| a[(d + 1) % 3] * b[(d + 2) % 3] - a[(d + 2) % 3] * b[(d + 1) % 3])
}

fn size(a: Vec3) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Which way the part becomes cells
#[derive(Clone, Copy, Debug)]
enum In {
    /// Cubes with this edge
    Cubes(f64),
    /// So many times as many bricks along each edge as in the smallest mesh
    Own(Cut, usize),
}

const SIZE: Vec3 = [12.0, 4.0, 6.0];

struct Case {
    cells: In,
    unit: f64,
    poisson: f64,
    volume_fraction: f64,
    iterations: usize,
    chosen: Vec<Turn>,
    threads: usize,
}

const YOUNG: f64 = 1000.0;

impl Case {
    fn new(cells: In) -> Self {
        Self {
            cells,
            unit: 1.0,
            poisson: 0.3,
            volume_fraction: 1.0,
            iterations: 1,
            chosen: vec![],
            threads: 4,
        }
    }

    fn part(&self) -> Part {
        let at = |p: Vec3| [0, 1, 2].map(|d| p[d] * SIZE[d] * self.unit);
        match self.cells {
            In::Cubes(_) => open("", &text(&cuboid([0.0; 3], at([1.0; 3]), 2))).unwrap(),
            In::Own(cut, n) => open("", &bricks([6 * n, 2 * n, 2 * n], cut, false, at)).unwrap(),
        }
    }

    fn effects(&self, conditions: impl Fn(&Surface) -> Vec<FaceCondition>) -> Vec<Effect> {
        self.effects_on(self.part(), conditions)
    }

    fn effects_on(&self, part: Part, conditions: impl Fn(&Surface) -> Vec<FaceCondition>) -> Vec<Effect> {
        let (pool, cancel) = (NativePool::new(self.threads).unwrap(), CancelWord::new());
        let cx = &Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let grid = match (self.cells, &part.volume) {
            (In::Own(..), Some(volume)) => sampling_grid(&part.surface, volume).unwrap(),
            (In::Cubes(cell), _) => {
                plan(&part.surface, cell * self.unit, &self.chosen, false, cx)
                    .unwrap()
                    .grid
            }
            _ => panic!("a mesh without cells"),
        };
        let conditions = conditions(&part.surface);
        let part = PartInGrid {
            surface: part.surface,
            volume: part.volume,
            grid,
            material: Material {
                young: YOUNG,
                poisson: self.poisson,
            },
            conditions,
            together: vec![],
            weights: vec![],
            worst: false,
            swinging: None,
            chosen: self.chosen.clone(),
            mirror_each: false,
            half: [None; 3],
        };
        let parameters = Parameters {
            volume_fraction: self.volume_fraction,
            penalty: 3.0,
            epsilon: 1e-6,
            filter_radius: 1.5 * self.unit,
            move_limit: 0.1,
            beta_interval: 6,
            beta_max: 8.0,
            max_iterations: self.iterations,
            tolerance: 1e-9,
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
        let mut run = loop {
            stage = match stage.next(cx).unwrap() {
                Stage::Running(run) => break run,
                next => next,
            };
        };
        while run.step(cx).unwrap() == Status::Running {}
        let solid = run
            .job_mut()
            .solid(cx, 0.4, 0)
            .unwrap()
            .expect("a part that carries its load");
        run.effects(&solid, 0.4, 0).unwrap()
    }
}

fn face(surface: &Surface, axis: usize, share: f64, and: impl Fn(Vec3) -> bool) -> Vec<u32> {
    let most = surface
        .points
        .iter()
        .fold([0.0; 3], |m: Vec3, p| [0, 1, 2].map(|d| m[d].max(p[d])));
    let near = 1e-6 * most[0];
    where_all(surface, |p| {
        (p[axis] - share * most[axis]).abs() < near && and([0, 1, 2].map(|d| p[d] / most[d]))
    })
}

fn fixed(triangles: Vec<u32>) -> FaceCondition {
    FaceCondition::Fixed {
        triangles,
        components: [true; 3],
    }
}

fn force(triangles: Vec<u32>, force: Vec3) -> FaceCondition {
    FaceCondition::Force {
        triangles,
        force,
        per: Per::Total,
        aim: None,
    }
}

const DOWN: Vec3 = [0.0, 0.0, -100.0];

/// Two supports side by side at one end, a spring below, a zone, a force at the other end.
fn beam(surface: &Surface) -> Vec<FaceCondition> {
    vec![
        fixed(face(surface, 0, 0.0, |p| p[1] < 0.501)),
        FaceCondition::Zone {
            triangles: face(surface, 0, 1.0, |_| true),
            depth: 0.1 * surface.points.iter().fold(0.0, |m: f64, p| m.max(p[0])),
            straight: false,
            zone: Zone::Solid,
        },
        force(face(surface, 0, 1.0, |_| true), DOWN),
        fixed(face(surface, 0, 0.0, |p| p[1] > 0.499)),
        FaceCondition::Spring {
            triangles: face(surface, 2, 0.0, |p| p[0] > 0.499),
            stiffness: [30.0, 30.0, 300.0],
            per: Per::Total,
        },
    ]
}

fn holds(effect: &Effect) -> [Vec3; 3] {
    match effect {
        Effect::Holds { center, force, moment } => [*center, *force, *moment],
        other => panic!("{other:?} is no support"),
    }
}

fn moved(effect: &Effect) -> [Vec3; 3] {
    match effect {
        Effect::Moved {
            center,
            displacement,
            force,
        } => [*center, *displacement, *force],
        other => panic!("{other:?} is no load"),
    }
}

/// Forces and moments about the origin add up to nothing.
fn balance(effects: &[Effect], loads: &[(usize, Vec3)], within: f64) {
    let (mut force, mut moment) = ([0.0; 3], [0.0; 3]);
    let (mut most, mut most_moment) = (0.0, 0.0);
    let mut add_one = |at: Vec3, f: Vec3, m: Vec3| {
        force = add(force, f);
        let all = add(m, cross(at, f));
        moment = add(moment, all);
        most += size(f);
        most_moment += size(all);
    };
    for effect in effects.iter().filter(|e| matches!(e, Effect::Holds { .. })) {
        let [center, force, moment] = holds(effect);
        add_one(center, force, moment);
    }
    for (n, force) in loads {
        let [center, _, pulls] = moved(&effects[*n]);
        same(pulls, *force, 1e-9 * size(*force));
        add_one(center, *force, [0.0; 3]);
    }
    assert!(size(force) < within * most, "{force:?} {effects:?}");
    assert!(size(moment) < within * most_moment, "{moment:?} {effects:?}");
}

fn same(a: Vec3, b: Vec3, within: f64) {
    let off = size([0, 1, 2].map(|d| a[d] - b[d]));
    assert!(off <= within, "{a:?} is not {b:?} within {within}");
}

const ALL: [In; 7] = [
    In::Cubes(1.0),
    In::Cubes(0.7),
    In::Own(Cut::Hexahedra, 1),
    In::Own(Cut::Prisms, 1),
    In::Own(Cut::Pyramids, 1),
    In::Own(Cut::Tetrahedra, 1),
    In::Own(Cut::Mixed, 2),
];

#[test]
fn supports_and_springs_hold_exactly_the_load() {
    for cells in ALL {
        for (volume_fraction, iterations) in [(1.0, 1), (0.6, 12)] {
            let case = Case {
                volume_fraction,
                iterations,
                ..Case::new(cells)
            };
            let effects = case.effects(beam);
            assert_eq!(effects[1], Effect::None);
            balance(&effects, &[(2, DOWN)], 1e-4);
            assert!(moved(&effects[2])[1][2] < 0.0);
            assert!(
                holds(&effects[4])[1][2] > 1.0,
                "the spring carries a share: {effects:?}"
            );
        }
    }
}

/// Also what weighs on the held nodes of a mesh themselves.
#[test]
fn supports_hold_the_weight_as_well() {
    let weight = [0.1, 0.0, -0.5];
    let conditions = |surface: &Surface| {
        let mut all = beam(surface);
        let halved = || FaceCondition::BodyForce {
            force: weight.map(|f| 0.5 * f),
        };
        all.insert(2, halved());
        all.push(halved());
        all
    };
    for cells in ALL {
        let effects = Case::new(cells).effects(conditions);
        assert_eq!(effects[2], Effect::None);
        let held = [0, 4, 5].map(|n| holds(&effects[n]));
        let force = held.iter().fold([0.0; 3], |sum, [_, force, _]| add(sum, *force));
        let volume = SIZE.iter().product::<f64>();
        let pull = add(DOWN, weight.map(|f| volume * f));
        same(force, pull.map(|f| -f), 1e-4 * size(pull));
        let moment = held.iter().fold([0.0; 3], |sum, [center, force, moment]| {
            add(sum, add(*moment, cross(*center, *force)))
        });
        let middle = SIZE.map(|x| 0.5 * x);
        let end = moved(&effects[3])[0];
        let all = add(cross(middle, weight.map(|f| volume * f)), cross(end, DOWN));
        same(moment, all.map(|m| -m), 1e-4 * size(all));
    }
}

/// On circles a mesh has springs beside the nodes that it holds, in the same cells.
#[test]
fn supports_on_circles_beside_held_nodes_add_up_as_well() {
    let conditions = |surface: &Surface| {
        let within = |condition, center| FaceCondition::Within {
            spot: Spot::Ball { center, radius: 1.4 },
            condition: Box::new(condition),
        };
        let end = || face(surface, 0, 1.0, |_| true);
        vec![
            fixed(face(surface, 0, 0.0, |p| p[1] < 0.501)),
            within(fixed(face(surface, 0, 0.0, |_| true)), [0.0, 2.2, 3.0]),
            within(force(end(), [40.0, 20.0, -100.0]), [12.0, 1.5, 4.0]),
            force(end(), [0.0, 10.0, 0.0]),
        ]
    };
    for cells in ALL {
        let effects = Case::new(cells).effects(conditions);
        balance(&effects, &[(2, [40.0, 20.0, -100.0]), (3, [0.0, 10.0, 0.0])], 1e-4);
        assert!(size(holds(&effects[1])[1]) > 1.0, "{effects:?}");
    }
}

/// A force on a held node goes straight into the support. Two supports on the same nodes share what these hold.
#[test]
fn what_acts_on_a_held_face_counts() {
    let conditions = |surface: &Surface| {
        let held = || face(surface, 0, 0.0, |_| true);
        vec![
            fixed(held()),
            fixed(held()),
            force(face(surface, 0, 1.0, |_| true), DOWN),
            force(held(), [70.0, 0.0, 0.0]),
        ]
    };
    for cells in ALL {
        let effects = Case::new(cells).effects(conditions);
        balance(&effects, &[(2, DOWN), (3, [70.0, 0.0, 0.0])], 1e-4);
        let [one, other] = [0, 1].map(|n| holds(&effects[n]));
        (0..3).for_each(|i| same(one[i], other[i], 1e-6 * (1.0 + size(one[i]))));
    }
}

#[test]
fn a_force_per_area_is_given_with_all_of_its_faces() {
    for (unit, cells) in [1.0, 25.4].iter().flat_map(|unit| ALL.map(|cells| (*unit, cells))) {
        let effects = Case {
            unit,
            ..Case::new(cells)
        }
        .effects(|surface| {
            vec![
                fixed(face(surface, 0, 0.0, |_| true)),
                FaceCondition::Force {
                    triangles: face(surface, 0, 1.0, |_| true),
                    force: [0.0, 0.0, 5.0],
                    per: Per::Area,
                    aim: None,
                },
            ]
        });
        let all = 5.0 * SIZE[1] * SIZE[2] * unit * unit;
        balance(&effects, &[(1, [0.0, 0.0, all])], 1e-4);
    }
}

/// A bar that does not get thinner when it is pulled: F L / (E A). A face in a grid is held through a tenth of a cube.
#[test]
fn a_pulled_bar_gets_longer_by_what_the_book_says() {
    for (unit, cells) in [1.0, 1e-3, 25.4]
        .iter()
        .flat_map(|unit| ALL.map(|cells| (*unit, cells)))
    {
        let case = Case {
            unit,
            poisson: 0.0,
            ..Case::new(cells)
        };
        let effects = case.effects(|surface| {
            vec![
                fixed(face(surface, 0, 0.0, |_| true)),
                force(face(surface, 0, 1.0, |_| true), [100.0, 0.0, 0.0]),
            ]
        });
        let layer = match cells {
            In::Cubes(cell) => 0.1 * cell,
            In::Own(..) => 0.0,
        };
        let length = 100.0 * (SIZE[0] + layer) / (YOUNG * SIZE[1] * SIZE[2]) / unit;
        same(moved(&effects[1])[1], [length, 0.0, 0.0], 1e-3 * length);
        let [center, force, _] = holds(&effects[0]);
        same(center, [0.0, 2.0 * unit, 3.0 * unit], 1e-6 * unit);
        same(force, [-100.0, 0.0, 0.0], 1e-2);
    }
}

#[test]
fn neither_unit_nor_mesh_nor_threads_decide() {
    let effects = |cells, unit, threads| {
        let case = Case {
            unit,
            threads,
            ..Case::new(cells)
        };
        // A spring's stiffness has a length in it.
        case.effects(|surface| {
            let mut all = beam(surface);
            all.pop();
            all
        })
    };
    for [coarse, fine] in [
        [In::Cubes(1.0), In::Cubes(0.5)],
        [In::Own(Cut::Hexahedra, 2), In::Own(Cut::Hexahedra, 4)],
    ] {
        let one = effects(coarse, 1.0, 4);
        assert_eq!(one, effects(coarse, 1.0, 1));
        let scaled = effects(coarse, 1000.0, 4);
        let finer = effects(fine, 1.0, 4);
        for n in [0, 3] {
            let [_, force, moment] = holds(&one[n]);
            same(holds(&scaled[n])[1], force, 1e-4 * size(force));
            same(holds(&scaled[n])[2].map(|x| x / 1000.0), moment, 1e-4 * size(moment));
            same(holds(&finer[n])[1], force, 0.1 * size(force));
            same(holds(&finer[n])[2], moment, 0.1 * size(moment));
        }
        let down = moved(&one[2])[1];
        same(moved(&scaled[2])[1].map(|x| x * 1000.0), down, 1e-4 * size(down));
        same(moved(&finer[2])[1], down, 0.1 * size(down));
    }
}

/// Also where a support lies wholly on the side that is not computed, or on the plane, or the mirroring turns the load.
#[test]
fn a_share_of_the_part_gives_the_values_of_the_whole() {
    let reversed = |surface: &Surface| {
        vec![
            fixed(face(surface, 0, 0.0, |p| p[2] < 0.501)),
            fixed(face(surface, 0, 0.0, |p| p[2] > 0.499)),
            force(face(surface, 0, 1.0, |_| true), DOWN),
        ]
    };
    type Conditions<'a> = &'a dyn Fn(&Surface) -> Vec<FaceCondition>;
    let cases: [(Vec<Turn>, Conditions<'_>, usize); 3] = [
        (vec![Turn::mirror(1)], &beam, 2),
        (vec![Turn::mirror(2)], &reversed, 2),
        (vec![Turn::mirror(1), Turn::mirror(2)], &reversed, 2),
    ];
    for cells in [In::Cubes(1.0), In::Own(Cut::Hexahedra, 2)] {
        for (chosen, conditions, load) in &cases {
            let whole = Case::new(cells).effects(conditions);
            let share = Case {
                chosen: chosen.clone(),
                ..Case::new(cells)
            }
            .effects(conditions);
            balance(&share, &[(*load, DOWN)], 1e-4);
            agree(&whole, &share);
        }
    }
}

fn agree(whole: &[Effect], share: &[Effect]) {
    for (a, b) in whole.iter().zip(share) {
        match a {
            Effect::None => assert_eq!(a, b),
            Effect::Moved { displacement, .. } => {
                same(moved(b)[1], *displacement, 1e-4 * size(*displacement));
            }
            Effect::Holds { force, moment, .. } => {
                same(holds(b)[1], *force, 1e-4 * (size(*force) + 100.0));
                same(holds(b)[2], *moment, 1e-4 * (size(*moment) + 100.0));
            }
        }
    }
}

/// A plate with a loose bolt at each end, bent over them by a force along both long sides. Heads and nuts let go in places.
#[test]
fn bolts_hold_the_load_and_the_same_from_a_share_of_the_part() {
    let part = || {
        let mut all = [tile(10.0, 3.0, 6.0), tile(30.0, 3.0, 6.0)].concat();
        all.retain(|t| t.iter().any(|p| p[0] != 20.0));
        open("", &text(&all)).unwrap()
    };
    let load = [0.0, 0.0, -500.0];
    let conditions = |surface: &Surface| {
        let bolt = |middle: f64| FaceCondition::Bolt {
            triangles: where_all(surface, |[x, y, _]| {
                ((x - middle).powi(2) + (y - 10.0).powi(2)).sqrt() < 3.01
            }),
            head: None,
            ends: [true, true],
        };
        let sides = where_all(surface, |p| p[1] == 0.0)
            .into_iter()
            .chain(where_all(surface, |p| p[1] == 20.0))
            .collect();
        vec![bolt(10.0), bolt(30.0), force(sides, load)]
    };
    let run = |chosen: &[Turn]| {
        let case = Case {
            chosen: chosen.to_vec(),
            ..Case::new(In::Cubes(1.0))
        };
        case.effects_on(part(), conditions)
    };
    let whole = run(&[]);
    balance(&whole, &[(2, load)], 1e-4);
    same(holds(&whole[0])[1], [holds(&whole[0])[1][0], 0.0, 250.0], 0.1);
    for chosen in [
        &[Turn::mirror(1)][..],
        &[Turn::mirror(0)],
        &[Turn::mirror(0), Turn::mirror(1)],
    ] {
        let share = run(chosen);
        balance(&share, &[(2, load)], 1e-4);
        agree(&whole, &share);
    }
}

/// The plane x = y, along which nodes move in directions of their own. Each spring is the image of the other.
#[test]
fn an_oblique_plane_gives_the_values_of_the_whole() {
    let part = || open("", &bricks([4, 4, 4], Cut::Prisms, false, |p| p.map(|x| 4.0 * x))).unwrap();
    let conditions = |surface: &Surface| {
        let spring = |axis| FaceCondition::Spring {
            triangles: face(surface, axis, 0.0, |_| true),
            stiffness: [50.0, 50.0, 200.0],
            per: Per::Total,
        };
        vec![
            fixed(face(surface, 2, 0.0, |_| true)),
            force(face(surface, 2, 1.0, |_| true), [60.0, 60.0, -100.0]),
            spring(0),
            spring(1),
        ]
    };
    let run = |chosen: &[Turn]| {
        let case = Case {
            chosen: chosen.to_vec(),
            ..Case::new(In::Own(Cut::Prisms, 1))
        };
        case.effects_on(part(), conditions)
    };
    let (whole, half) = (run(&[]), run(&[Turn::diagonal([0, 1], false)]));
    balance(&half, &[(1, [60.0, 60.0, -100.0])], 1e-4);
    agree(&whole, &half);
}

/// Its design is solid beside some of the held faces only, and its two sides are not triangulated alike.
#[test]
fn the_holes_of_a_bracket_hold_what_pulls_its_pin() {
    for chosen in [vec![], vec![Turn::mirror(1)]] {
        let case = Case {
            volume_fraction: 0.4,
            iterations: 20,
            chosen,
            ..Case::new(In::Cubes(2.5))
        };
        let part = open("bracket.stl", &fixture("geometry/bracket.stl")).unwrap();
        let groups = part.faces(30.0).unwrap();
        let on = |faces: &[u32]| {
            let all = groups.of_triangle.iter().enumerate();
            all.filter(|(_, face)| faces.contains(face))
                .map(|(t, _)| t as u32)
                .collect::<Vec<_>>()
        };
        let (held, pulled) = (on(&[8, 9]), on(&[0]));
        let effects = case.effects_on(part, |_| {
            vec![fixed(held.clone()), force(pulled.clone(), [100.0, 0.0, 20.0])]
        });
        balance(&effects, &[(1, [100.0, 0.0, 20.0])], 1e-4);
    }
}

/// The held faces reach a thin row of cells farther on one side of the plane, too little for another symmetry.
#[test]
fn supports_with_a_rough_end_hold_the_load_from_a_share_of_a_mesh() {
    const ROWS: [f64; 7] = [0.0, 1.0, 1.015, 2.0, 2.985, 3.0, 4.0];
    let part = || {
        let at = |[x, y, z]: Vec3| [12.0 * x, ROWS[(6.0 * y).round() as usize], 6.0 * z];
        open("", &bricks([12, 6, 4], Cut::Hexahedra, false, at)).unwrap()
    };
    let run = |[from, to]: [f64; 2], load: Vec3, chosen: &[Turn]| {
        let case = Case {
            chosen: chosen.to_vec(),
            ..Case::new(In::Own(Cut::Hexahedra, 1))
        };
        case.effects_on(part(), |surface| {
            let held = |low: f64, high: f64| {
                let is_in = |p: Vec3| from < 4.0 * p[1] && 4.0 * p[1] < to && low < p[2] && p[2] < high;
                fixed(face(surface, 0, 0.0, is_in))
            };
            vec![
                held(-1.0, 0.51),
                held(0.49, 2.0),
                force(face(surface, 0, 1.0, |_| true), load),
            ]
        })
    };
    // Once the computed half has the row more, once the other one.
    for held in [[0.99, 2.99], [1.01, 3.01]] {
        // The mirroring keeps the first load and reverses the second.
        for load in [[0.0, 0.0, -100.0], [0.0, 30.0, 0.0]] {
            let (whole, half) = (run(held, load, &[]), run(held, load, &[Turn::mirror(1)]));
            balance(&half, &[(2, load)], 1e-4);
            for n in 0..2 {
                let (own, there) = (holds(&half[n])[1], holds(&whole[n])[1]);
                same(own, there, 0.02 * size(there));
            }
        }
    }
    // The first support holds along x only and alone has the rough end; nodes on its border get no more from the second.
    let effects = Case {
        chosen: vec![Turn::mirror(1)],
        ..Case::new(In::Own(Cut::Hexahedra, 1))
    }
    .effects_on(part(), |surface| {
        let held = |z: [f64; 2], from: f64, components| {
            let is_in = |p: Vec3| z[0] < p[2] && p[2] < z[1] && from < 4.0 * p[1] && 4.0 * p[1] < 2.99;
            let triangles = face(surface, 0, 0.0, is_in);
            FaceCondition::Fixed { triangles, components }
        };
        vec![
            held([0.49, 2.0], 0.99, [true, false, false]),
            held([-1.0, 0.51], 1.01, [true; 3]),
            FaceCondition::Spring {
                triangles: face(surface, 0, 0.0, |_| true),
                stiffness: [1e5; 3],
                per: Per::Total,
            },
            force(face(surface, 0, 1.0, |_| true), [0.0, 0.0, -100.0]),
        ]
    });
    balance(&effects, &[(3, [0.0, 0.0, -100.0])], 1e-4);
}
