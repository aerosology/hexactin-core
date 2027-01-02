//! Rebuilds a result from round struts that keep the limits, and calculates it. The twin of `module/src/struts.ts`.

use crate::cut;
use crate::evaluate::{DEVIATION, faces_of, pockets_of};
use crate::part::{Computed, Result};
use crate::pockets::Pocket;
use crate::tidy::tidy;
use serde::Deserialize;
use topo_core::job::{Context, Job, JobError, Status};
use topo_geom::Surface;
use topo_geom::place::FaceCondition;
use topo_geom::recalculate::{Recalculated, Recalculation, by_load};
use topo_geom::struts::{Design, Part, Wanted, check, read};

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StrutsEntry {
    /// The least diameter
    thickness: f64,
    max_stress: f64,
    buckling: f64,
    #[serde(default = "yes")]
    search: bool,
}

const fn yes() -> bool {
    true
}

impl StrutsEntry {
    fn wanted(&self) -> Wanted {
        Wanted {
            least: self.thickness,
            stress: self.max_stress,
            buckling: self.buckling,
            search: self.search,
        }
    }

    /// Refuses what no struts can be designed for, before a run that may take hours.
    pub fn check(&self, conditions: &[FaceCondition], together: &[Vec<usize>]) -> Result<()> {
        self.wanted().check()?;
        Ok(check(conditions, together)?)
    }
}

/// The part as it is designed now, its volume and the values of its calculation; the inner error if no mesh fits it
type Tried = std::result::Result<(Surface, f64, Recalculated), String>;

fn calculate(design: &Design, part: &Computed, pockets: &[Pocket], cx: &Context<'_>) -> Result<Tried> {
    let cut = cut::cut(
        &design.solid(cx)?,
        &part.surface,
        DEVIATION * design.thinnest(),
        &faces_of(&part.conditions),
        pockets,
    )?;
    if !cut.joined {
        return Err("the struts do not join the loads with the supports".into());
    }
    let cell = design.cell();
    // The cut may leave crumbs at the sides of the part, which no cell fits into.
    let bodies = || cut.kept.iter().filter(|b| b.volume > cell * cell * cell);
    let surface = tidy(&cut.surface, bodies().flat_map(|b| b.shells.iter().flatten().copied()));
    let each = by_load(&part.conditions, &part.together);
    let job = Recalculation::of_loads(surface.clone(), &part.surface, part.material, each, cell, part.grid, cx)?;
    let mut job = job.once();
    let done = loop {
        match job.step(cx) {
            Ok(Status::Running) => {}
            Ok(Status::Done) => break job.take().ok_or("there are no values")?,
            Err(JobError::BadInput(why)) => return Ok(Err(why)),
            Err(e) => return Err(e.into()),
        }
    };
    Ok(Ok((surface, bodies().map(|b| b.volume).sum(), done)))
}

/// The best part and what to print about it
pub fn rebuild(part: &Computed, entry: &StrutsEntry, cx: &Context<'_>) -> Result<(Surface, String)> {
    let wanted = entry.wanted();
    let struts = read(
        &Part {
            surface: &part.surface,
            conditions: &part.conditions,
            together: &part.together,
            grid: &part.grid,
            density: &part.density,
            level: part.level,
            plate: wanted.least,
            material: part.material,
        },
        cx,
    )?;
    let quality = struts.quality;
    let mut report = format!(
        "{:.0} % of the result are struts, about {:.1} cells thick",
        100.0 * quality.covered,
        quality.across
    );
    if !quality.is_good() {
        report += "; the result hardly consists of struts, so the new part has little to do with it";
    }
    report += "\n";
    let mut design = Design::new(struts, wanted)?;
    while design.step(cx)? == Status::Running {}
    let pockets = pockets_of(part, cx)?;
    let mut best = None;
    loop {
        let found = design.found().ok_or("there are no struts")?;
        let (surface, volume, done) = match calculate(&design, part, &pockets, cx) {
            Ok(Ok(all)) => all,
            Ok(Err(_)) if design.vary() => continue,
            Ok(Err(why)) if best.is_none() => return Err(why.into()),
            Err(e) if best.is_none() => return Err(e),
            // The best so far holds all the same.
            _ => break,
        };
        // As the module gets it
        let stress: Vec<f64> = done.stress.iter().map(|s| f64::from(*s as f32)).collect();
        let learned = design.learn(volume, done.values.size, &done.surface.points, &stress, cx)?;
        if learned.is_best {
            let holds = if learned.holds { "allowed" } else { "too high" };
            let stable = if found.stable { "" } else { " (too low)" };
            let inside = if found.inside {
                ""
            } else {
                ", without what is cut off of struts at the sides of the part"
            };
            let values = format!(
                "{} struts in the computed share, volume {volume:.5e}, largest von Mises stress {:.5e} ({holds}), buckling factor {:.3}{stable}{inside}\n",
                design.layout().bars.len(),
                learned.stress,
                found.buckling,
            );
            best = Some((surface, values));
        }
        if learned.is_enough {
            break;
        }
    }
    let (surface, values) = best.ok_or("there is no part")?;
    Ok((surface, report + &values))
}

#[cfg(test)]
mod tests {
    use crate::part::{Then, optimize};
    use std::path::Path;
    use topo_core::job::{CancelWord, Context};
    use topo_core::pool::NativePool;

    #[test]
    fn what_no_struts_can_be_made_for_is_refused_before_the_run() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let text = std::fs::read(folder.join("jobs/bracket-symmetric.json")).unwrap();
        let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let says = |change: &dyn Fn(&mut serde_json::Value)| {
            let mut job: serde_json::Value = serde_json::from_slice(&text).unwrap();
            job["struts"] = serde_json::json!({"thickness": 2, "maxStress": 100, "buckling": 2});
            job["file"] = folder.join("geometry/bracket.stl").to_str().unwrap().into();
            change(&mut job);
            let path = std::env::temp_dir().join(format!("struts-{}.json", std::process::id()));
            std::fs::write(&path, job.to_string()).unwrap();
            let refused = optimize(
                &path,
                Then {
                    struts: true,
                    ..Then::default()
                },
                &cx,
                None,
                |_| panic!("the run has begun"),
            );
            std::fs::remove_file(&path).unwrap();
            refused.err().unwrap().to_string()
        };
        let thin = says(&|job| job["struts"]["thickness"] = 0.into());
        assert!(thin.contains("have to be above zero"), "{thin}");
        let spring = says(&|job| {
            let all = job["conditions"].as_array_mut().unwrap();
            all.push(serde_json::json!({"type": "spring", "faces": [0], "stiffness": [1, 1, 1], "per": "total"}));
        });
        assert!(spring.contains("elastic support"), "{spring}");
    }
}
