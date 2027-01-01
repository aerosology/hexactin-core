//! What struts are held by and carry: supports, loads and zones as the optimization takes them.

mod support;

use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Zone};
use topo_geom::Surface;
use topo_geom::place::{Body, FaceCondition, Per, Spot};
use topo_geom::struts::{Design, Layout, Part, Struts, Wanted, check, read, whole};

const WIDE: f64 = 40.0;
const HEIGHT: f64 = 60.0;
const YOUNG: f64 = 100_000.0;

const WANTED: Wanted = Wanted {
    least: 1.0,
    stress: 300.0,
    buckling: 2.0,
    search: false,
};

fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

/// A box with its middle at the origin along x and y
fn block() -> Surface {
    let sides = cuboid([-WIDE / 2.0, -WIDE / 2.0, 0.0], [WIDE, WIDE, HEIGHT], 1);
    open("", &text(&sides)).unwrap().surface
}

fn at(surface: &Surface, height: f64) -> Vec<u32> {
    where_all(surface, |p| (p[2] - height).abs() < 1e-4)
}

fn held(triangles: Vec<u32>) -> FaceCondition {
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

fn zone(body: Body, zone: Zone) -> FaceCondition {
    FaceCondition::ZoneIn { body, zone }
}

/// Of four upright bars between the bottom and the top, each 4 thick
fn bars(
    surface: &Surface,
    conditions: &[FaceCondition],
    together: &[Vec<usize>],
    cell: f64,
    cx: &Context<'_>,
) -> Result<Struts, JobError> {
    bars_under(1.0, surface, conditions, together, cell, cx)
}

/// `plate`: how thick the one under a load is
fn bars_under(
    plate: f64,
    surface: &Surface,
    conditions: &[FaceCondition],
    together: &[Vec<usize>],
    cell: f64,
    cx: &Context<'_>,
) -> Result<Struts, JobError> {
    let cells = [WIDE, WIDE, HEIGHT].map(|x| (x / cell).ceil() as usize);
    let size = [WIDE / cells[0] as f64, WIDE / cells[1] as f64, HEIGHT / cells[2] as f64];
    let origin = [-WIDE / 2.0, -WIDE / 2.0, 0.0];
    let [nx, ny, nz] = cells.map(|n| n + 1);
    let density: Vec<f32> = (0..nx * ny * nz)
        .map(|n| {
            let [x, y] = [n % nx, n / nx % ny].map(|i| i as f64);
            let off = [origin[0] + x * size[0], origin[1] + y * size[1]].map(|x| x.abs() - 12.0);
            let solid = (2.0 - off[0].hypot(off[1])) / cell;
            (0.5 + solid).clamp(0.0, 1.0) as f32
        })
        .collect();
    read(
        &Part {
            surface,
            conditions,
            together,
            grid: &Grid { cells, size, origin },
            density: &density,
            level: 0.5,
            plate,
            material: Material {
                young: YOUNG,
                poisson: 0.3,
            },
        },
        cx,
    )
}

/// All that a load does, in the unit of the forces
fn all_of(struts: &Struts, load: usize) -> [f64; 3] {
    let share = struts.case.planes.iter().filter(|p| **p).count() as i32;
    let forces = struts.case.loads[load].forces.iter().map(|(pad, force, _)| {
        let on = struts.case.pads[*pad].on.iter().filter(|on| **on).count() as i32;
        force.map(|f| f * YOUNG * 2f64.powi(share - on))
    });
    forces.fold([0.0; 3], |sum, f| [0, 1, 2].map(|d| sum[d] + f[d]))
}

#[test]
fn a_force_per_area_depends_on_no_cells_and_acts_where_nothing_stays_empty() {
    let surface = block();
    let down = force(at(&surface, HEIGHT), [0.0, 0.0, -2.0], Per::Area);
    let mut conditions = vec![held(at(&surface, 0.0)), down];
    with(|cx| {
        for cell in [1.0, 1.37] {
            let struts = bars(&surface, &conditions, &[], cell, cx).unwrap();
            close(all_of(&struts, 0)[2], -2.0 * WIDE * WIDE, 1e-6);
        }
        let middle = Body::Box {
            min: [-5.0, -WIDE, 30.0],
            max: [5.0, WIDE, 2.0 * HEIGHT],
        };
        conditions.push(zone(middle, Zone::Void));
        for cell in [1.0, 1.37] {
            let struts = bars(&surface, &conditions, &[], cell, cx).unwrap();
            close(all_of(&struts, 0)[2], -2.0 * WIDE * (WIDE - 10.0), 0.03);
        }
    });
}

#[test]
fn what_stays_solid_has_weight() {
    let surface = block();
    let top = Body::Box {
        min: [-WIDE, -WIDE, 50.0],
        max: [WIDE, WIDE, 2.0 * HEIGHT],
    };
    let conditions = [
        held(at(&surface, 0.0)),
        zone(top, Zone::Solid),
        FaceCondition::BodyForce {
            force: [0.5, 0.0, -2.0],
        },
    ];
    with(|cx| {
        for cell in [1.0, 1.37] {
            let struts = bars(&surface, &conditions, &[], cell, cx).unwrap();
            let volume = WIDE * WIDE * 10.0;
            let [x, _, z] = all_of(&struts, 0);
            close(z, -2.0 * volume, 0.05);
            close(x, 0.5 * volume, 0.05);
        }
    });
}

#[test]
fn a_zone_on_one_side_counts_on_the_other_as_well() {
    let surface = block();
    let side = Body::Box {
        min: [-WIDE, -WIDE, 25.0],
        max: [-17.0, WIDE, 35.0],
    };
    let conditions = [
        held(at(&surface, 0.0)),
        force(at(&surface, HEIGHT), [0.0, 0.0, -2000.0], Per::Total),
        zone(side, Zone::Solid),
    ];
    with(|cx| {
        let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
        assert_eq!(struts.case.planes, [true, true, false]);
        let mut design = Design::new(struts, WANTED).unwrap();
        while design.step(cx).unwrap() == Status::Running {}
        let points = design.solid(cx).unwrap().points;
        let is_there = |x: f64| {
            let mut middle = points.iter().filter(|p| p[1].abs() < 5.0 && (p[2] - 30.0).abs() < 4.0);
            middle.any(|p| (p[0] - x).abs() < 0.3)
        };
        assert!(is_there(-17.0) && is_there(17.0));
        // Nothing of it goes far beyond the part, or the cells would be wasted on that.
        assert!(points.iter().all(|p| p[0].abs() < WIDE / 2.0 + 10.0));
    });
}

#[test]
fn a_zone_that_ends_in_the_middle_is_one_body_with_its_image() {
    let surface = block();
    let side = Body::Box {
        min: [-WIDE, -WIDE, 25.0],
        // Coordinates of files are this inexact.
        max: [-4e-6, WIDE, 35.0],
    };
    let conditions = [
        held(at(&surface, 0.0)),
        force(at(&surface, HEIGHT), [0.0, 0.0, -2000.0], Per::Total),
        zone(side, Zone::Solid),
    ];
    with(|cx| {
        let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
        assert_eq!(struts.case.planes, [true, true, false]);
        let mut design = Design::new(struts, WANTED).unwrap();
        while design.step(cx).unwrap() == Status::Running {}
        let points = design.solid(cx).unwrap().points;
        let is_within = |p: &&[f64; 3]| (p[2] - 30.0).abs() < 4.0 && p[1].abs() < WIDE / 2.0 - 1.0;
        let slit = points.iter().filter(is_within).find(|p| p[0].abs() < 1.0);
        assert_eq!(slit, None);
    });
}

/// The feet begin where the empty space ends, and with struts of the least thickness places lie exactly there.
#[test]
fn a_solid_zone_through_an_empty_one_goes_on_in_the_struts() {
    let surface = block();
    let (min, max) = ([-WIDE, -WIDE, 0.0], [WIDE, WIDE, 10.0]);
    let behind = |straight| FaceCondition::Zone {
        triangles: at(&surface, 0.0),
        depth: 10.0,
        straight,
        zone: Zone::Void,
    };
    for empty in [zone(Body::Box { min, max }, Zone::Void), behind(false), behind(true)] {
        let mut conditions = vec![
            held(at(&surface, 0.0)),
            force(at(&surface, HEIGHT), [0.0, 0.0, -20.0], Per::Total),
            empty,
        ];
        let feet = [[12.0, 12.0], [-12.0, 12.0], [12.0, -12.0], [-12.0, -12.0]];
        conditions.extend(feet.map(|[x, y]| {
            let (from, to) = ([x, y, 0.0], [x, y, 10.0]);
            zone(Body::Cylinder { from, to, radius: 4.0 }, Zone::Solid)
        }));
        with(|cx| {
            let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
            let mut design = Design::new(struts, WANTED).unwrap();
            while design.step(cx).unwrap() == Status::Running {}
            assert!((design.thinnest() - WANTED.least).abs() < 1e-6, "{}", design.thinnest());
            // Seen from the middle of the part, a strut crosses the height of 10 here.
            let layout = design.layout();
            let ends = layout.bars.iter().map(|bar| bar.map(|j| layout.joints[j]));
            let [a, b] = ends
                .into_iter()
                .find(|[a, b]| (a[2] + 20.0) * (b[2] + 20.0) < 0.0)
                .unwrap();
            let [x, y] = [0, 1].map(|d| a[d] + (b[d] - a[d]) * (-20.0 - a[2]) / (b[2] - a[2]));
            let points = design.solid(cx).unwrap().points;
            let is_cut = |p: &&[f64; 3], [x, y]: [f64; 2], z: f64, near: f64| {
                (p[2] - z).abs() < 0.3 && (p[0].abs() - x).hypot(p[1].abs() - y) < near
            };
            assert_eq!(points.iter().find(|p| is_cut(p, [x, y], 10.0, 0.3)), None);
            // Where the foot reaches the side of the part
            assert_eq!(points.iter().find(|p| is_cut(p, [12.0, 12.0], 0.0, 3.0)), None);
        });
    }
}

/// The empty zone ends where the solid one does, at the side of the part that the force pulls at.
#[test]
fn an_empty_zone_in_a_solid_one_gets_no_lid() {
    let surface = block();
    let round = |from: f64, radius| {
        let (from, to) = ([0.0, 0.0, from], [0.0, 0.0, HEIGHT]);
        Body::Cylinder { from, to, radius }
    };
    let conditions = [
        held(at(&surface, 0.0)),
        force(at(&surface, HEIGHT), [0.0, 0.0, -20.0], Per::Total),
        zone(round(HEIGHT - 20.0, 20.0), Zone::Solid),
        zone(round(HEIGHT - 10.0, 10.0), Zone::Void),
    ];
    with(|cx| {
        let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
        let mut design = Design::new(struts, WANTED).unwrap();
        while design.step(cx).unwrap() == Status::Running {}
        assert!((design.thinnest() - WANTED.least).abs() < 1e-6, "{}", design.thinnest());
        let points = design.solid(cx).unwrap().points;
        let is_within = |p: &&[f64; 3]| p[0].hypot(p[1]) < 9.5 && p[2] > HEIGHT - 9.5 && p[2] < HEIGHT;
        assert_eq!(points.iter().find(is_within), None);
    });
}

#[test]
fn struts_end_in_the_plate_under_a_load_and_not_at_the_side_of_the_part() {
    let surface = block();
    let conditions = [
        held(at(&surface, 0.0)),
        force(at(&surface, HEIGHT), [0.0, 0.0, -20.0], Per::Total),
    ];
    let struts = with(|cx| bars_under(4.0, &surface, &conditions, &[], 1.0, cx).unwrap());
    let highest = |layout: &Layout| layout.joints.iter().fold(0.0f64, |a, p| a.max(p[2]));
    let top = HEIGHT / 2.0;
    let found = highest(&struts.layout);
    assert!(found > top - 4.0 && found < top - 2.0, "{found}");
    // They are still held there when they come back from the page.
    let mut layout = whole(&struts.layout, struts.case.planes).layout;
    layout.joints.iter_mut().for_each(|p| p[2] += top);
    let again = struts.with(layout).unwrap();
    assert!((highest(&again.layout) - found).abs() < 1e-9);
}

/// The empty zone divides the loaded face, so that two pads have one plate.
#[test]
fn struts_that_come_back_end_on_the_pads_they_had() {
    let surface = block();
    let (min, max) = ([-3.0, -WIDE, HEIGHT - 30.0], [3.0, WIDE, HEIGHT]);
    let conditions = [
        held(at(&surface, 0.0)),
        force(at(&surface, HEIGHT), [5.0, 0.0, -20.0], Per::Total),
        zone(Body::Box { min, max }, Zone::Void),
    ];
    let struts = with(|cx| bars_under(4.0, &surface, &conditions, &[], 1.0, cx).unwrap());
    let loaded = |struts: &Struts| {
        let on = struts.layout.joints.iter().zip(&struts.layout.pads);
        let mut on: Vec<_> = on
            .filter(|(p, _)| p[2] > 0.0)
            .map(|(p, pad)| (p[0] > 0.0, *pad))
            .collect();
        on.sort_unstable();
        on
    };
    let before = loaded(&struts);
    assert!(
        before.len() > 1 && before[0].1 != before[before.len() - 1].1,
        "{before:?}"
    );
    let mut layout = whole(&struts.layout, struts.case.planes).layout;
    layout.joints.iter_mut().for_each(|p| p[2] += HEIGHT / 2.0);
    assert_eq!(loaded(&struts.with(layout).unwrap()), before);
}

#[test]
fn a_plate_under_a_load_ends_where_the_load_ends() {
    let surface = block();
    let radius = 19.0;
    let conditions = [
        held(at(&surface, 0.0)),
        FaceCondition::Within {
            spot: Spot::Ball {
                center: [0.0, 0.0, HEIGHT],
                radius,
            },
            condition: Box::new(force(at(&surface, HEIGHT), [0.0, 0.0, -2000.0], Per::Total)),
        },
    ];
    with(|cx| {
        let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
        let mut design = Design::new(struts, WANTED).unwrap();
        while design.step(cx).unwrap() == Status::Running {}
        // Between the struts, and in the part: what goes on beyond it is cut off later.
        let widest = |design: &Design| {
            let points = design.solid(cx).unwrap().points;
            let here = |p: &&[f64; 3]| p[2] > HEIGHT - 2.0 && p[1].abs() < 5.0 && p[0].abs() < WIDE / 2.0;
            points.iter().filter(here).map(|p| p[0].abs()).fold(0.0, f64::max)
        };
        let before = widest(&design);
        assert!((before - radius).abs() < 0.2, "{before}");
        // Too much stress in the middle of the plate makes it thicker, but not wider.
        design.learn(1.0, 0.3, &[[0.0, 0.0, HEIGHT]], &[1000.0], cx).unwrap();
        let after = widest(&design);
        assert!((after - radius).abs() < 0.2, "{after}");
    });
}

/// The same force acts on two faces that are far from each other.
#[test]
fn a_strut_may_only_come_close_to_the_face_that_it_ends_at() {
    let surface = block();
    let (bottom, top) = (at(&surface, 0.0), at(&surface, HEIGHT));
    let conditions = [
        held(bottom.clone()),
        force([&bottom[..], &top].concat(), [0.0, 0.0, -2000.0], Per::Total),
    ];
    with(|cx| {
        let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
        let sides = &struts.case.space.at_pads;
        assert!(sides.contains(&bottom) && sides.contains(&top), "{sides:?}");
        assert!(sides.iter().all(|own| *own == bottom || *own == top), "{sides:?}");
    });
}

#[test]
fn stress_beside_a_support_counts_at_none_of_its_images() {
    let surface = block();
    let top = at(&surface, HEIGHT);
    let bottom = at(&surface, 0.0);
    let feet = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]].map(|[x, y]| [12.0 * x, 12.0 * y, 0.0]);
    let mut conditions: Vec<_> = feet
        .iter()
        .map(|center| FaceCondition::Within {
            spot: Spot::Ball {
                center: *center,
                radius: 4.0,
            },
            condition: Box::new(held(bottom.clone())),
        })
        .collect();
    conditions.push(force(top, [0.0, 0.0, -2000.0], Per::Total));
    with(|cx| {
        let learned = |at: [f64; 3]| {
            let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
            let mut design = Design::new(struts, WANTED).unwrap();
            while design.step(cx).unwrap() == Status::Running {}
            design.learn(1.0, 0.3, &[at], &[1000.0], cx).unwrap()
        };
        for foot in feet {
            let learned = learned(foot);
            assert!(learned.holds && learned.stress == 0.0, "{foot:?}: {learned:?}");
        }
        for [x, y, _] in feet {
            let learned = learned([x, y, 30.0]);
            assert!(!learned.holds && learned.stress == 1000.0, "{learned:?}");
        }
    });
}

#[test]
fn stress_at_a_load_beside_a_support_counts() {
    let surface = block();
    let (top, bottom) = (at(&surface, HEIGHT), at(&surface, 0.0));
    let on = |x: f64, y: f64, condition: FaceCondition| FaceCondition::Within {
        spot: Spot::Ball {
            center: [x, y, 0.0],
            radius: 3.0,
        },
        condition: Box::new(condition),
    };
    let mut conditions = vec![force(top, [0.0, 0.0, -2000.0], Per::Total)];
    for [x, y] in [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]] {
        conditions.push(on(12.0 * x, 12.0 * y, held(bottom.clone())));
        conditions.push(on(
            17.0 * x,
            12.0 * y,
            force(bottom.clone(), [0.0, 0.0, -100.0], Per::Total),
        ));
    }
    with(|cx| {
        let learned = |x: f64| {
            let struts = bars(&surface, &conditions, &[], 1.0, cx).unwrap();
            let shared = struts
                .case
                .pads
                .iter()
                .filter(|pad| pad.held.contains(&true) && pad.faces.len() == 2);
            assert_eq!(shared.count(), 1);
            let mut design = Design::new(struts, WANTED).unwrap();
            while design.step(cx).unwrap() == Status::Running {}
            design.learn(1.0, 0.3, &[[x, 12.0, 0.0]], &[1000.0], cx).unwrap().stress
        };
        assert_eq!([learned(12.0), learned(19.0)], [0.0, 1000.0]);
    });
}

#[test]
fn loads_that_name_what_is_no_force_or_leave_one_out_are_refused() {
    let conditions = [
        held(vec![0]),
        force(vec![1], [0.0, 0.0, 1.0], Per::Total),
        force(vec![1], [1.0, 0.0, 0.0], Per::Total),
        FaceCondition::BodyForce { force: [1.0; 3] },
    ];
    let says = |together: &[Vec<usize>]| check(&conditions, together).err().map(|e| e.to_string());
    assert_eq!(says(&[]), None);
    assert_eq!(says(&[vec![1], vec![2]]), None);
    assert_eq!(says(&[vec![1, 3], vec![1, 2]]), None);
    for (together, expected) in [
        (vec![vec![1]], "condition 3 (force) belongs to no load"),
        (vec![vec![1, 2], vec![0]], "load 2: condition 1 is no force"),
        (vec![vec![1, 2, 9]], "load 1: condition 10 is no force"),
    ] {
        let found = says(&together).unwrap();
        assert!(found.contains(expected), "{found}");
    }
}
