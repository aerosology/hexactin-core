//! Moves the surface of a result until the strictest limit just holds, and calculates it. The twin of `module/src/adjust.ts`.

use crate::cut;
use crate::evaluate::{DEVIATION, cut_solid, faces_of, pockets_of};
use crate::job_file::{Entry, PerEntry, SpotEntry};
use crate::part::{Computed, Result};
use crate::tidy::tidy;
use serde::Deserialize;
use std::fmt::Write;
use topo_core::discretization::Grid;
use topo_core::job::{Context, Job, JobError, Status};
use topo_geom::Surface;
use topo_geom::place::{Body, FaceCondition};
use topo_geom::recalculate::{Mass, Recalculated, Recalculation, Swinging, by_load};
use topo_geom::shift::{Adjustment, Limit, Limits, Shape, Tried, check};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdjustEntry {
    /// The least that moving inwards may leave
    #[serde(default)]
    thickness: f64,
    max_stress: Option<f64>,
    max_displacement: Option<f64>,
    least_frequency: Option<f64>,
    /// Per volume, for the frequency
    mass_density: Option<f64>,
    #[serde(default)]
    masses: Vec<MassEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MassEntry {
    faces: Vec<u32>,
    within: Option<SpotEntry>,
    mass: f64,
    at: [f64; 3],
}

pub struct Adjust {
    limits: Limits,
    /// If there is a limit for the frequency
    swinging: Option<Swinging>,
    /// So close to supports and loads the stress does not count.
    beside: f64,
}

impl AdjustEntry {
    /// Refuses what the surface cannot be moved for, before a run that may take hours. `on_faces` finds the triangles of a condition.
    pub fn read(
        self,
        conditions: &[FaceCondition],
        beside: f64,
        on_faces: &dyn Fn(Entry) -> Result<FaceCondition>,
    ) -> Result<Adjust> {
        let limits = Limits {
            thickness: self.thickness,
            stress: self.max_stress,
            displacement: self.max_displacement,
            frequency: self.least_frequency,
        };
        limits.check()?;
        check(conditions)?;
        let mass = |MassEntry {
                        faces,
                        within,
                        mass,
                        at,
                    }| {
            let pull = Entry::Force {
                faces,
                within,
                force: [1.0, 0.0, 0.0],
                per: PerEntry::Total,
                aim: None,
                at: None,
            };
            let pull = on_faces(pull)?;
            Ok(Mass { mass, at, pull })
        };
        let masses = self.masses.into_iter().map(mass).collect::<Result<Vec<_>>>()?;
        let swinging = match (self.least_frequency, self.mass_density) {
            (None, _) => None,
            (Some(_), Some(density)) => Some(Swinging { density, masses }),
            (Some(_), None) => return Err("\"leastFrequency\" needs \"massDensity\", the mass per volume".into()),
        };
        if let Some(swinging) = &swinging {
            swinging.check()?;
        }
        Ok(Adjust {
            limits,
            swinging,
            beside,
        })
    }
}

/// The inner error if no mesh fits it, which is found out sooner if the search `can_go_back`
fn calculate(
    surface: &Surface,
    part: &Computed,
    swinging: Option<&Swinging>,
    size: f64,
    can_go_back: bool,
    cx: &Context<'_>,
) -> Result<std::result::Result<Recalculated, String>> {
    let each = by_load(&part.conditions, &part.together);
    // The values on a grid are not needed.
    let grid = Grid {
        cells: [1; 3],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    let job = Recalculation::of_loads(surface.clone(), &part.surface, part.material, each, size, grid, cx)?;
    let mut job = job.once();
    if can_go_back {
        job = job.in_search();
    }
    if let Some(swinging) = swinging {
        job = job.swinging(swinging.clone());
    }
    loop {
        match job.step(cx) {
            Ok(Status::Running) => {}
            Ok(Status::Done) => return Ok(Ok(job.take().ok_or("there are no values")?)),
            Err(JobError::BadInput(why)) => return Ok(Err(why)),
            Err(e) => return Err(e.into()),
        }
    }
}

fn values_of(tried: &Tried) -> String {
    let mut text = format!(
        "volume {:.5e}, largest von Mises stress {:.5e}, farthest displacement {:.5e}",
        tried.volume, tried.stress, tried.displacement
    );
    if let Some(frequency) = tried.frequency {
        let _ = write!(text, ", lowest frequency {frequency:.5e}");
    }
    text
}

fn report(adjustment: &Adjustment) -> Result<String> {
    let (Some(first), Some(best)) = (adjustment.tried().first(), adjustment.best()) else {
        return Err("there are no values".into());
    };
    let limit = match best.strictest {
        Limit::Stress => "stress",
        Limit::Displacement => "displacement",
        Limit::Frequency => "frequency",
    };
    let end = if !best.holds() {
        format!("the limit of the {limit} does not hold: run again with more material")
    } else if adjustment.has_reserve() {
        "the limits hold with a reserve: a run with less material gives a lighter part".into()
    } else {
        format!("the limit of the {limit} just holds")
    };
    Ok(format!(
        "Surface moved by {:.4e} in {} rounds: {end}\nbefore: {}\nafter: {}\n",
        best.shift,
        adjustment.tried().len(),
        values_of(first),
        values_of(best)
    ))
}

/// The best part and what to print about it. `solid`: the surface around everything dense
pub fn adjust(part: &Computed, how: &Adjust, solid: &Surface, cx: &Context<'_>) -> Result<(Surface, String)> {
    let pockets = pockets_of(part, cx)?;
    let bodies = pockets.iter().map(|pocket| Body::Cylinder {
        from: pocket.from,
        to: pocket.to,
        radius: pocket.radius,
    });
    let bodies: Vec<Body> = bodies.collect();
    let (result, volume, cell) = cut_solid(part, solid.clone(), &pockets, cx)?;
    let shape = Shape {
        surface: &result,
        part: &part.surface,
        conditions: &part.conditions,
        together: &part.together,
        pockets: &bodies,
        cell,
    };
    let mut adjustment = Adjustment::new(&shape, how.limits, volume, how.beside, cx)?;
    let size = adjustment.size();
    let mut best = None;
    // Whether another round follows
    let mut round = |best: &mut Option<Surface>| -> Result<bool> {
        let (surface, volume) = match adjustment.surface(cx)? {
            None => (result.clone(), volume),
            Some(moved) => {
                let deviation = DEVIATION * adjustment.fineness();
                let cut = cut::cut(&moved, &part.surface, deviation, &faces_of(&part.conditions), &pockets);
                // The cut may leave crumbs at the sides of the part, which no cell of the optimization fits into.
                let is_whole = |b: &&cut::Body| b.volume > cell * cell * cell;
                let cut = cut
                    .ok()
                    .filter(|cut| cut.joined && cut.kept.iter().any(|b| is_whole(&b)));
                let Some(cut) = cut else {
                    return Ok(adjustment.learn_apart());
                };
                let bodies = || cut.kept.iter().filter(is_whole);
                let surface = tidy(&cut.surface, bodies().flat_map(|b| b.shells.iter().flatten().copied()));
                (surface, bodies().map(|b| b.volume).sum())
            }
        };
        let can_go_back = adjustment.can_go_back();
        let values = match calculate(&surface, part, how.swinging.as_ref(), size, can_go_back, cx)? {
            Ok(values) => values,
            Err(_) if adjustment.vary() => return Ok(true),
            Err(why) => return Err(why.into()),
        };
        let learned = adjustment.learn(volume, &values, cx)?;
        if learned.is_best {
            *best = Some(surface);
        }
        Ok(!learned.is_enough)
    };
    loop {
        match round(&mut best) {
            Ok(true) => {}
            Err(e) if best.is_none() => return Err(e),
            // The best so far holds all the same.
            Ok(false) | Err(_) => break,
        }
    }
    let surface = best.ok_or("there is no part")?;
    Ok((surface, report(&adjustment)?))
}

#[cfg(test)]
mod tests {
    use super::{Adjust, Grid, adjust};
    use crate::part::{Computed, Then, optimize};
    use std::path::Path;
    use topo_core::job::{CancelWord, Context};
    use topo_core::pool::NativePool;
    use topo_core::problem::Material;
    use topo_geom::Surface;
    use topo_geom::place::{FaceCondition, Per};
    use topo_geom::shift::Limits;

    fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
        let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
        run(&Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        })
    }

    const SIDES: [f64; 3] = [12.0, 12.0, 40.0];
    const HALF: f64 = 3.0;

    /// A bar along z, 6 x 6, in the middle of a part of 12 x 12 x 40, clamped at z = 0 and pulled along x at its other end
    fn bar(unit: f64, cell: f64, cx: &Context<'_>) -> (Computed, Surface) {
        let points = (0..8).map(|n| [n & 1, n >> 1 & 1, n >> 2].map(|k: usize| k as f64));
        let points = points.map(|p| [0, 1, 2].map(|d| p[d] * SIDES[d] * unit));
        let sides = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        let triangles = sides.iter().flat_map(|s| [[s[0], s[1], s[2]], [s[0], s[2], s[3]]]);
        let surface = Surface {
            points: points.collect(),
            triangles: triangles.collect(),
        };
        let grid = Grid {
            cells: SIDES.map(|s| (s / cell).round() as usize),
            size: [cell * unit; 3],
            origin: [0.0; 3],
        };
        let nodes = grid.cells.map(|n| n + 1);
        let density = (0..nodes.iter().product::<usize>()).map(|n| {
            let (x, y) = (n % nodes[0], n / nodes[0] % nodes[1]);
            let beside = [x, y].map(|k| (k as f64 * cell - 0.5 * SIDES[0]).abs());
            (0.5 + 0.5 * (HALF - beside[0].max(beside[1])) / cell).clamp(0.0, 1.0) as f32
        });
        let conditions = vec![
            FaceCondition::Fixed {
                triangles: vec![0, 1],
                components: [true; 3],
            },
            FaceCondition::Force {
                triangles: vec![2, 3],
                force: [100.0, 0.0, 0.0],
                per: Per::Total,
                aim: None,
            },
        ];
        let part = Computed {
            surface,
            volume: None,
            grid,
            material: Material {
                young: 2e5 / (unit * unit),
                poisson: 0.3,
            },
            conditions,
            together: vec![vec![1]],
            density: density.collect(),
            level: 0.5,
        };
        let solid = part.solid(cx).unwrap();
        (part, solid)
    }

    /// Of the theory of bars, with sides of `2 half`
    fn bends(half: f64) -> f64 {
        100.0 * SIDES[2].powi(3) / (3.0 * 2e5 * (2.0 * half).powi(4) / 12.0)
    }

    /// Its half width
    fn half_of(surface: &Surface, unit: f64) -> f64 {
        let points = surface.points.iter();
        points.map(|p| (p[0] / unit - 6.0).abs()).fold(0.0, f64::max)
    }

    fn limited(displacement: f64, thickness: f64, unit: f64) -> Adjust {
        Adjust {
            limits: Limits {
                thickness: thickness * unit,
                displacement: Some(displacement * unit),
                ..Limits::default()
            },
            swinging: None,
            beside: 0.0,
        }
    }

    #[test]
    fn a_bar_gets_as_thin_or_thick_as_its_limit_asks_in_every_unit_and_on_a_finer_grid() {
        with(4, |cx| {
            let half = |wanted: f64, unit: f64, cell: f64| {
                let (part, solid) = bar(unit, cell, cx);
                let (surface, said) = adjust(&part, &limited(bends(wanted), 0.0, unit), &solid, cx).unwrap();
                assert!(said.contains("the limit of the displacement just holds"), "{said}");
                half_of(&surface, unit)
            };
            for wanted in [2.6, 3.4] {
                let found = half(wanted, 1.0, 1.0);
                // The edges of the bar are as blunt as its cells are large.
                assert!((found - wanted).abs() < 0.25, "{wanted}: {found}");
                if wanted > HALF {
                    continue;
                }
                let other = half(wanted, 1e-3, 1.0);
                assert!((other - found).abs() < 1e-3, "{found} {other}");
                let finer = half(wanted, 1.0, 0.5);
                assert!((finer - wanted).abs() < 0.125, "{wanted}: {finer}");
            }
        });
    }

    #[test]
    fn what_is_out_of_reach_is_said() {
        with(4, |cx| {
            let (part, solid) = bar(1.0, 1.0, cx);
            let (surface, said) = adjust(&part, &limited(bends(6.0), 0.0, 1.0), &solid, cx).unwrap();
            assert!(said.contains("does not hold"), "{said}");
            assert!((half_of(&surface, 1.0) - 4.5).abs() < 0.02);
            // The least thickness keeps it from getting as thin as the limit allows.
            let (surface, said) = adjust(&part, &limited(bends(2.0), 5.0, 1.0), &solid, cx).unwrap();
            assert!(said.contains("with a reserve"), "{said}");
            assert!((half_of(&surface, 1.0) - 2.5).abs() < 0.02);
        });
    }

    #[test]
    fn a_step_that_leaves_nothing_is_taken_back() {
        with(4, |cx| {
            // The first step may be 4.5, more than half of the bar.
            let (part, solid) = bar(1.0, 6.0, cx);
            let (_, said) = adjust(&part, &limited(bends(1.5), 0.0, 1.0), &solid, cx).unwrap();
            assert!(said.contains("moved by -") && said.contains("just holds"), "{said}");
        });
    }

    #[test]
    fn threads_change_nothing() {
        let made = |threads: usize| {
            with(threads, |cx| {
                let (part, solid) = bar(1.0, 1.0, cx);
                adjust(&part, &limited(bends(2.7), 0.0, 1.0), &solid, cx).unwrap()
            })
        };
        assert_eq!(made(1), made(3));
    }

    #[test]
    fn what_cannot_be_adjusted_is_refused_before_the_run() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let text = std::fs::read(folder.join("jobs/bracket-symmetric.json")).unwrap();
        let says = |name: &str, entry: serde_json::Value| {
            let mut job: serde_json::Value = serde_json::from_slice(&text).unwrap();
            job["file"] = folder.join("geometry/bracket.stl").to_str().unwrap().into();
            job["adjust"] = entry;
            let path = std::env::temp_dir().join(format!("adjust-{name}-{}.json", std::process::id()));
            std::fs::write(&path, job.to_string()).unwrap();
            let then = Then {
                adjust: true,
                ..Then::default()
            };
            let refused = with(2, |cx| {
                optimize(&path, then, cx, None, |_| panic!("the run has begun"))
                    .err()
                    .unwrap()
                    .to_string()
            });
            std::fs::remove_file(&path).unwrap();
            refused
        };
        for (name, entry, why) in [
            ("none", serde_json::Value::Null, "is missing"),
            ("limit", serde_json::json!({"thickness": 1}), "limit"),
            ("zero", serde_json::json!({"maxStress": 0}), "above zero"),
            ("density", serde_json::json!({"leastFrequency": 9}), "massDensity"),
            (
                "mass",
                serde_json::json!({"leastFrequency": 9, "massDensity": 1, "masses": [{"faces": [0], "mass": -1, "at": [0, 0, 0]}]}),
                "must not be below zero",
            ),
        ] {
            let said = says(name, entry);
            assert!(said.contains(why), "{name}: {said}");
        }
    }
}
