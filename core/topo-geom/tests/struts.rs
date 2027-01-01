//! Struts read off a result that is known: four legs under a plate, in two planes of symmetry. Then their sizes, and whether units, cells
//! and threads change any of it.

mod support;

use support::*;
use topo_core::discretization::Grid;
use topo_core::job::{CancelWord, Context, Job, JobError, Status};
use topo_core::pool::NativePool;
use topo_core::problem::{Material, Zone};
use topo_geom::Surface;
use topo_geom::place::{Body, FaceCondition, Per, Spot};
use topo_geom::struts::{Design, Layout, Part, Struts, Wanted, read, whole};

type Vec3 = [f64; 3];

const HEIGHT: f64 = 80.0;
/// Of the feet, from the middle along x and y
const FOOT: f64 = 14.0;
const PLACE: Vec3 = [7.0, -3.0, 11.0];

/// A result in a box that is 40 wide and deep
struct Table {
    /// Of all lengths
    unit: f64,
    /// Of Young's modulus and the forces
    strong: f64,
    /// In its own unit
    cell: f64,
    radius: f64,
}

const TABLE: Table = Table {
    unit: 1.0,
    strong: 1.0,
    cell: 1.0,
    radius: 2.5,
};

fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
    let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
    run(&Context {
        pool: &pool,
        cancel: &cancel,
        id: 1,
    })
}

fn from_line(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let way = [0, 1, 2].map(|d| b[d] - a[d]);
    let to = [0, 1, 2].map(|d| p[d] - a[d]);
    let along = (0..3).map(|d| to[d] * way[d]).sum::<f64>() / way.iter().map(|x| x * x).sum::<f64>();
    let t = along.clamp(0.0, 1.0);
    (0..3).map(|d| (to[d] - t * way[d]).powi(2)).sum::<f64>().sqrt()
}

impl Table {
    fn place(&self, p: Vec3) -> Vec3 {
        [0, 1, 2].map(|d| self.unit * (p[d] + PLACE[d]))
    }

    fn surface(&self) -> Surface {
        let min = self.place([-20.0, -20.0, 0.0]);
        open("", &text(&cuboid(min, [40.0, 40.0, HEIGHT].map(|x| x * self.unit), 1)))
            .unwrap()
            .surface
    }

    /// Feet that hold, and two loads on top of the legs: down and to the side
    fn conditions(&self, surface: &Surface) -> Vec<FaceCondition> {
        let at = |height: f64| {
            let z = self.place([0.0, 0.0, height])[2];
            where_all(surface, |p| (p[2] - z).abs() < 1e-4 * self.unit)
        };
        let within = |center: Vec3, condition: FaceCondition| FaceCondition::Within {
            spot: Spot::Ball {
                center: self.place(center),
                radius: 3.5 * self.unit,
            },
            condition: Box::new(condition),
        };
        let held = FaceCondition::Fixed {
            triangles: at(0.0),
            components: [true; 3],
        };
        let feet = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];
        let mut all: Vec<_> = feet
            .iter()
            .map(|[x, y]| within([x * FOOT, y * FOOT, 0.0], held.clone()))
            .collect();
        let size = self.strong * self.unit * self.unit;
        for force in [[0.0, 0.0, -2000.0], [400.0, 0.0, 0.0]] {
            let force = FaceCondition::Force {
                triangles: at(HEIGHT),
                force: force.map(|f| f * size),
                per: Per::Total,
                aim: None,
            };
            all.push(within([0.0, 0.0, HEIGHT], force));
        }
        all
    }

    fn read(&self, inside: impl Fn(Vec3) -> f64, cx: &Context<'_>) -> Result<Struts, JobError> {
        self.read_under(&self.conditions(&self.surface()), inside, cx)
    }

    fn read_under(
        &self,
        conditions: &[FaceCondition],
        inside: impl Fn(Vec3) -> f64,
        cx: &Context<'_>,
    ) -> Result<Struts, JobError> {
        let surface = self.surface();
        let cells = [40.0, 40.0, HEIGHT].map(|x| (x / self.cell).round() as usize);
        let grid = Grid {
            cells,
            size: [self.cell * self.unit; 3],
            origin: self.place([-20.0, -20.0, 0.0]),
        };
        let [nx, ny, nz] = cells.map(|n| n + 1);
        let density: Vec<f32> = (0..nx * ny * nz)
            .map(|n| {
                let at = [n % nx, n / nx % ny, n / nx / ny].map(|i| i as f64 * self.cell);
                let inside = inside([at[0] - 20.0, at[1] - 20.0, at[2]]) / self.cell;
                (0.5 + inside).clamp(0.0, 1.0) as f32
            })
            .collect();
        read(
            &Part {
                surface: &surface,
                conditions,
                together: &[vec![4], vec![5]],
                grid: &grid,
                density: &density,
                level: 0.5,
                plate: self.unit,
                material: Material {
                    young: 100_000.0 * self.strong,
                    poisson: 0.3,
                },
            },
            cx,
        )
    }

    fn legs(&self, cx: &Context<'_>) -> Struts {
        self.legs_under(&self.conditions(&self.surface()), cx)
    }

    fn legs_under(&self, conditions: &[FaceCondition], cx: &Context<'_>) -> Struts {
        let feet = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]].map(|[x, y]| [x * FOOT, y * FOOT, 0.0]);
        let inside = |p: Vec3| {
            let off = feet.map(|foot| from_line(p, foot, [0.0, 0.0, HEIGHT]));
            self.radius - off.into_iter().fold(f64::INFINITY, f64::min)
        };
        self.read_under(conditions, inside, cx).unwrap()
    }

    fn design(&self, struts: Struts, search: bool, cx: &Context<'_>) -> Design {
        let wanted = Wanted {
            least: self.unit,
            stress: 300.0 * self.strong,
            buckling: 2.0,
            search,
        };
        let mut design = Design::new(struts, wanted).unwrap();
        let mut before = 0.0;
        while design.step(cx).unwrap() == Status::Running {
            assert!(design.fraction() >= before && design.fraction() <= 1.0);
            before = design.fraction();
        }
        design
    }
}

fn of_whole(struts: &Struts, layout: &Layout) -> Layout {
    let mut all = whole(layout, struts.case.planes).layout;
    for p in &mut all.joints {
        (0..3).for_each(|d| p[d] += struts.middle[d]);
    }
    all
}

fn same(a: &Layout, b: &Layout) -> bool {
    a.bars == b.bars && a.diameters == b.diameters && a.joints == b.joints
}

#[test]
fn legs_are_read_with_their_ends() {
    with(2, |cx| {
        for cell in [1.0, 0.7] {
            let table = Table { cell, ..TABLE };
            let struts = table.legs(cx);
            assert_eq!(struts.case.planes, [true, true, false]);
            assert!(
                struts.quality.is_good() && struts.quality.covered > 0.93,
                "{:?}",
                struts.quality
            );
            assert!((struts.quality.across * cell - 5.0).abs() < 1.0, "{:?}", struts.quality);
            let all = of_whole(&struts, &struts.layout);
            // Close to the top the legs become one.
            let low = |bar: &[usize; 2]| bar.iter().any(|j| all.joints[*j][2] < table.place([0.0, 0.0, 3.0])[2]);
            let legs: Vec<_> = all
                .bars
                .iter()
                .zip(&all.diameters)
                .filter(|(bar, _)| low(bar))
                .collect();
            assert_eq!(legs.len(), 4, "{all:?}");
            for (bar, d) in legs {
                let mut ends = bar.map(|j| all.joints[j]);
                ends.sort_by(|a, b| a[2].total_cmp(&b[2]));
                let off = |i: usize, to: Vec3| (0..3).map(|d| (ends[i][d] - to[d]).abs()).fold(0.0, f64::max);
                let feet = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];
                let to_foot = feet.map(|[x, y]| off(0, table.place([x * FOOT, y * FOOT, 0.0])));
                // An end is a place on the foot, not always its middle.
                assert!(to_foot.iter().any(|o| *o < 2.5), "{ends:?}");
                let top = table.place([0.0, 0.0, HEIGHT]);
                assert!(
                    (0..2).all(|d| (ends[1][d] - top[d]).abs() < 1.0) && top[2] - ends[1][2] < 20.0,
                    "{ends:?}"
                );
                assert!((d - 5.0).abs() < 0.9, "{d}");
            }
        }
    });
}

#[test]
fn a_block_is_not_made_of_struts() {
    with(2, |cx| {
        let inside = |p: Vec3| 18.0 - p[0].abs().max(p[1].abs());
        match TABLE.read(inside, cx) {
            Ok(struts) => assert!(!struts.quality.is_good(), "{:?}", struts.quality),
            Err(e) => assert!(matches!(e, JobError::BadInput(_)), "{e}"),
        }
    });
}

#[test]
fn loads_that_hang_loose_are_refused() {
    with(2, |cx| {
        let inside = |p: Vec3| 10.0 - (p[2] - HEIGHT).abs();
        let refused = TABLE.read(inside, cx).err().unwrap();
        assert!(matches!(refused, JobError::BadInput(_)), "{refused}");
    });
}

#[test]
fn units_change_no_struts() {
    with(4, |cx| {
        let plain = TABLE.design(TABLE.legs(cx), false, cx);
        let (unit, strong) = (0.001, 1e6);
        let other = Table { unit, strong, ..TABLE };
        let scaled = other.design(other.legs(cx), false, cx);
        let (a, b) = (plain.found().unwrap(), scaled.found().unwrap());
        close(b.volume, a.volume * unit.powi(3), 1e-3);
        close(b.buckling, a.buckling, 1e-3);
        assert!(a.stable && a.inside && b.stable && b.inside);
        for (a, b) in plain.layout().diameters.iter().zip(&scaled.layout().diameters) {
            close(*b, a * unit, 5e-3);
        }
    });
}

#[test]
fn smaller_cells_change_the_volume_little() {
    with(4, |cx| {
        let volume = |cell: f64| {
            let table = Table { cell, ..TABLE };
            table.design(table.legs(cx), false, cx).found().unwrap().volume
        };
        close(volume(0.6), volume(1.0), 0.02);
    });
}

#[test]
fn threads_change_nothing_and_new_struts_save_material() {
    let run = |threads: usize| {
        with(threads, |cx| {
            let without = TABLE.design(TABLE.legs(cx), false, cx).found().unwrap();
            let design = TABLE.design(TABLE.legs(cx), true, cx);
            let found = design.found().unwrap();
            assert!(found.stable && found.inside && found.buckling > 1.99, "{found:?}");
            // Slender legs buckle, unless others hold them in between.
            assert!(found.volume < 0.8 * without.volume, "{found:?} {without:?}");
            assert!(design.layout().added.contains(&true));
            (design.layout().clone(), design.solid(cx).unwrap())
        })
    };
    let (one, four) = (run(1), run(4));
    assert!(same(&one.0, &four.0));
    assert_eq!(one.1, four.1);
}

#[test]
fn struts_of_the_user_take_the_place_of_those_read() {
    with(4, |cx| {
        let struts = TABLE.legs(cx);
        let mut drawn = of_whole(&struts, &struts.layout);
        // A ring halfway up
        let first = drawn.joints.len();
        let half = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
        let middle = half.map(|[x, y]| TABLE.place([x * FOOT / 2.0, y * FOOT / 2.0, HEIGHT / 2.0]));
        drawn.joints.extend(middle);
        for i in 0..4 {
            drawn.bars.push([first + i, first + (i + 1) % 4]);
            drawn.diameters.push(1.0);
            drawn.added.push(true);
        }
        let held = TABLE.design(struts.with(drawn).unwrap(), false, cx);
        let without = TABLE.design(TABLE.legs(cx), false, cx);
        let (without_bars, without) = (without.layout().bars.len(), without.found().unwrap());
        let found = held.found().unwrap();
        assert!(
            found.stable && found.inside && found.volume < 0.9 * without.volume,
            "{found:?} {without:?}"
        );
        // The leg in two, and half of two sides of the ring
        assert_eq!(held.layout().bars.len(), without_bars + 3, "{:?}", held.layout());
        let loose = Layout {
            joints: vec![[0.0; 3], [1.0; 3]],
            bars: vec![[0, 1]],
            diameters: vec![1.0],
            added: vec![true],
            pads: vec![],
        };
        assert!(TABLE.legs(cx).with(loose).is_err());
    });
}

#[test]
fn a_void_zone_at_a_side_of_the_part_leaves_no_film() {
    const DEEP: f64 = 6.0;
    with(4, |cx| {
        let mut conditions = TABLE.conditions(&TABLE.surface());
        let body = |body: Body, zone: Zone| FaceCondition::ZoneIn { body, zone };
        conditions.push(body(
            Body::Box {
                min: TABLE.place([-20.0, -20.0, 0.0]),
                max: TABLE.place([20.0, 20.0, DEEP]),
            },
            Zone::Void,
        ));
        let feet = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]];
        for [x, y] in feet {
            let leg = Body::Cylinder {
                from: TABLE.place([x * FOOT, y * FOOT, 0.0]),
                to: TABLE.place([x * FOOT, y * FOOT, DEEP]),
                radius: 2.0,
            };
            conditions.push(body(leg, Zone::Solid));
        }
        let design = TABLE.design(TABLE.legs_under(&conditions, cx), false, cx);
        let side = TABLE.place([0.0; 3])[2];
        let at_the_side = design.solid(cx).unwrap().points;
        let at_the_side: Vec<_> = at_the_side.iter().filter(|p| (p[2] - side).abs() < 0.5).collect();
        assert!(!at_the_side.is_empty());
        for p in at_the_side {
            let off = |[x, y]: [f64; 2]| {
                let foot = TABLE.place([x * FOOT, y * FOOT, 0.0]);
                (p[0] - foot[0]).hypot(p[1] - foot[1])
            };
            let off = feet.map(off).into_iter().fold(f64::INFINITY, f64::min);
            assert!((off - 2.0).abs() < 0.3, "{off} at {p:?}");
        }
    });
}
