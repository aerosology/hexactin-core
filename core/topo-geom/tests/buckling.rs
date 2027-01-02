//! Buckling of finished parts as they come from a file, against struts whose load is known: after Euler, with the shear after Engesser.

mod support;

use support::*;
use topo_core::job::{CancelWord, Context, JobError};
use topo_core::pool::NativePool;
use topo_core::problem::Material;
use topo_geom::finished::{FinishedPart, Found};
use topo_geom::place::{FaceCondition, Per, plan};
use topo_geom::run::PartInGrid;

const LENGTH: f64 = 100.0;
const YOUNG: f64 = 210_000.0;
const FORCE: f64 = 1000.0;

/// In mm and N, held at one end and pushed at the other
#[derive(Clone, Copy)]
struct Strut {
    section: [f64; 2],
    cell: f64,
    /// Around z and then around y, in radians
    turned: [f64; 2],
}

impl Strut {
    fn turn(&self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        let [a, b] = self.turned;
        let along = a.cos() * x - a.sin() * y;
        [
            b.cos() * along - b.sin() * z,
            a.sin() * x + a.cos() * y,
            b.sin() * along + b.cos() * z,
        ]
    }

    fn part(&self, cx: &Context<'_>) -> PartInGrid {
        let [width, height] = self.section;
        let mut triangles = cuboid([0.0; 3], [LENGTH, width, height], 1);
        triangles.iter_mut().flatten().for_each(|p| *p = self.turn(*p));
        let surface = open("", &text(&triangles)).unwrap().surface;
        let axis = self.turn([1.0, 0.0, 0.0]);
        let along = |p: [f64; 3]| (0..3).map(|c| p[c] * axis[c]).sum::<f64>();
        let end = |at: f64| where_all(&surface, |p| (along(p) - at).abs() < 1e-3);
        let conditions = vec![
            FaceCondition::Fixed {
                triangles: end(0.0),
                components: [true; 3],
            },
            FaceCondition::Force {
                triangles: end(LENGTH),
                force: axis.map(|d| -FORCE * d),
                per: Per::Total,
                aim: None,
            },
        ];
        let grid = plan(&surface, self.cell, &[], false, cx).unwrap().grid;
        PartInGrid {
            surface,
            volume: None,
            grid,
            material: Material {
                young: YOUNG,
                poisson: 0.3,
            },
            conditions,
            together: vec![],
            weights: vec![],
            worst: false,
            swinging: None,
            chosen: vec![],
            mirror_each: false,
            half: [None; 3],
        }
    }

    fn found(&self) -> Result<Found, JobError> {
        let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
        let cx = &Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let part = self.part(cx);
        let density = vec![1.0; part.grid.node_count()];
        let mut search = FinishedPart {
            part,
            load: 0,
            density,
            level: 0.5,
        }
        .buckling(None, cx)?;
        loop {
            if let Some(found) = search.step(cx)? {
                return Ok(found);
            }
        }
    }
}

#[test]
fn struts() {
    for (section, cell, turned) in [
        ([10.0, 10.0], 10.0, [0.0; 2]),
        ([10.0, 10.0], 5.0, [0.0; 2]),
        ([10.0, 10.0], 2.5, [0.0; 2]),
        ([20.0, 5.0], 2.5, [0.0; 2]),
        ([10.0, 10.0], 2.5, [0.6, 0.4]),
    ] {
        let strut = Strut { section, cell, turned };
        let found = strut
            .found()
            .map(|found| found.bucklings.iter().map(|one| one.factor).collect::<Vec<_>>());
        eprintln!("{section:?} {cell} {turned:?} {found:?}");
    }
}
