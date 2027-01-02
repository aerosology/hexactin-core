//! Stress and displacement of a finished result: on the cells of its run, or calculated once more on a mesh along its
//! surface. The values are those of the module for the browser, which `module/test/command-line.test.ts` compares.

use crate::cut::{self, Faces};
use crate::part::{Computed, Outcome, Result};
use crate::pockets::{Pocket, up_to_pockets};
use crate::tidy::tidy;
use std::collections::HashSet;
use topo_core::job::{Context, Job, Status};
use topo_core::math::pow;
use topo_core::problem::Zone;
use topo_geom::place::{Body, Effect, FaceCondition, cubes, holes, mesh_size};
use topo_geom::recalculate::Recalculation;
use topo_geom::{AtNodes, Surface, iso_surface, vtu};

/// How far the surface of a result may move to need fewer triangles, in cells of the grid that shows it. It changes the
/// volume of the bracket in `fixtures/` by at most 0.0003 %; with 0 the recalculation takes twice as long.
pub const DEVIATION: f64 = 0.025;

pub struct Values {
    /// The file for ParaView
    pub file: Vec<u8>,
    /// For the terminal
    pub report: String,
}

/// The numbers of the conditions that act in the load case `load`: of the forces only those it has, and the body forces that no case
/// has.
fn acting(part: &Computed, load: usize) -> Vec<usize> {
    let Computed {
        conditions, together, ..
    } = part;
    let acts = |n: &usize| match whole(&conditions[*n]) {
        FaceCondition::Force { .. } | FaceCondition::ForceAt { .. } | FaceCondition::BodyForce { .. } => {
            together.get(load).is_none_or(|own| own.contains(n)) || !together.iter().any(|case| case.contains(n))
        }
        _ => true,
    };
    (0..conditions.len()).filter(acts).collect()
}

/// On the cells of the run, for the load case with this number, from 0; without load cases it is 0.
pub fn evaluate(out: &mut Outcome, load: usize, cx: &Context<'_>) -> Result<Values> {
    let Outcome { part, run, .. } = out;
    let Some(solid) = run.job_mut().solid(cx, part.level, load)? else {
        return Err("the result does not carry its loads yet: let it compute longer".into());
    };
    let effects = run.effects(&solid, part.level, load)?;
    let (stress, moved) = (solid.stress.as_chunks::<1>().0, solid.displacement.as_chunks::<3>().0);
    let taken_out;
    let (mesh, density, stress, displacement) = if let Some(volume) = &part.volume {
        let density = run.on_mesh(run.job().physical().as_chunks::<1>().0, 0)?;
        let own = density.zip(run.on_mesh(stress, load)?).zip(run.on_mesh(moved, load)?);
        let ((density, stress), displacement) = own.ok_or("the run has lost its mesh")?;
        (&volume.mesh, density, stress, displacement)
    } else {
        let mut in_grid = (vec![[0.0]; run.nodes()], vec![[0.0; 3]; run.nodes()]);
        run.read(stress, load, &mut in_grid.0)?;
        run.read(moved, load, &mut in_grid.1)?;
        let (mesh, nodes) = cubes(&part.surface, &part.grid, cx)?;
        taken_out = mesh;
        let nodes = || nodes.iter().map(|n| *n as usize);
        (
            &taken_out,
            nodes().map(|n| part.density[n]).collect(),
            nodes().map(|n| in_grid.0[n][0]).collect(),
            nodes().flat_map(|n| in_grid.1[n]).collect(),
        )
    };
    let in_solid = in_solid(&density, &stress, part.level);
    let at_nodes = AtNodes {
        density: Some(&density),
        stress: Some(&stress),
        displacement: Some(&displacement),
    };
    Ok(Values {
        file: vtu(mesh, at_nodes, cx)?,
        report: format!(
            "Evaluation on the {} cells of the run\n{}{}",
            mesh.kinds.len(),
            largest_of(&in_solid),
            effects_of(
                acting(part, load)
                    .into_iter()
                    .map(|n| (n, &part.conditions[n], &effects[n]))
            )
        ),
    })
}

/// The values at the nodes of the part: the strain of the void beside it says nothing about it.
fn in_solid(density: &[f32], values: &[f32], level: f64) -> Vec<f32> {
    let own = density.iter().zip(values).filter(|(rho, _)| f64::from(**rho) > level);
    own.map(|(_, value)| *value).collect()
}

/// The surface of a result, cut where the part ends, for a [recalculation](recalculate)
pub struct Cut {
    part: Computed,
    result: Surface,
    cell: f64,
}

/// The surface of a result, cut where the part ends, its volume, and the size of the cells to calculate it with at first. `solid` is that
/// around everything dense.
pub fn cut_solid(part: &Computed, solid: Surface, pockets: &[Pocket], cx: &Context<'_>) -> Result<(Surface, f64, f64)> {
    let around = if pockets.is_empty() {
        solid
    } else {
        let filled = up_to_pockets(&part.grid, &part.density, pockets, part.volume.is_some());
        iso_surface(&part.grid, &filled, part.level, cx)?
    };
    if around.triangles.is_empty() {
        return Err("nothing of the result is dense enough yet: let it compute longer".into());
    }
    let cell = match &part.volume {
        // The edge of the cube that each node has for itself
        Some(volume) => {
            let (nodes, size) = mesh_size(&volume.mesh)?;
            pow(size / nodes as f64, 1.0 / 3.0)
        }
        None => part.grid.size[0],
    };
    let smallest = part.grid.size.iter().fold(f64::INFINITY, |least: f64, x| least.min(*x));
    let cut = cut::cut(
        &around,
        &part.surface,
        DEVIATION * smallest,
        &faces_of(&part.conditions),
        pockets,
    )?;
    if !cut.joined {
        return Err("the result does not join its loads with its supports yet: let it compute longer".into());
    }
    // The cut may leave crumbs at the sides of the part, which no cell fits into.
    let bodies = || cut.kept.iter().filter(|b| b.volume > cell * cell * cell);
    let result = tidy(&cut.surface, bodies().flat_map(|b| b.shells.iter().flatten().copied()));
    Ok((result, bodies().map(|b| b.volume).sum(), cell))
}

/// `solid` as in [`cut_solid`]
pub fn cut_out(part: Computed, solid: Surface, cx: &Context<'_>) -> Result<Cut> {
    let pockets = pockets_of(&part, cx)?;
    let (result, _, cell) = cut_solid(&part, solid, &pockets, cx)?;
    Ok(Cut { part, result, cell })
}

/// On two meshes along the surface of the result; the values are those of the finer one. For one load case, as [`evaluate`].
pub fn recalculate(cut: &Cut, load: usize, cx: &Context<'_>) -> Result<Values> {
    let Cut { part, result, cell } = cut;
    let acting = acting(part, load);
    let conditions = acting.iter().map(|n| part.conditions[*n].clone()).collect();
    let result = result.clone();
    let mut job = Recalculation::new(result, &part.surface, part.material, conditions, *cell, part.grid, cx)?;
    while job.step(cx)? == Status::Running {}
    let done = job.take().ok_or("there are no values")?;

    let single = |values: &[f64]| -> Vec<f32> { values.iter().map(|x| *x as f32).collect() };
    let at_nodes = AtNodes {
        density: None,
        stress: Some(&single(&done.stress_at_nodes)),
        displacement: Some(&single(&done.moved_at_nodes)),
    };
    let mut report = format!(
        "Recalculation on {} cells of about {:.3e}\n",
        done.values.cells, done.values.size
    );
    report += &largest_of(&single(&done.stress));
    report += &match &done.larger {
        Some((stress, values)) => format!(
            "with {} cells of about {:.3e}: {:.5e}\n",
            values.cells,
            values.size,
            largest(&single(stress))
        ),
        None => "no second mesh to compare with, so the error is unknown\n".into(),
    };
    let effects = acting.iter().zip(&done.values.effects);
    report += &effects_of(effects.map(|(n, effect)| (*n, &part.conditions[*n], effect)));
    Ok(Values {
        file: vtu(&done.volume.mesh, at_nodes, cx)?,
        report,
    })
}

/// Without what restricts it to a part of its faces.
fn whole(condition: &FaceCondition) -> &FaceCondition {
    match condition {
        FaceCondition::Within { condition, .. } => whole(condition),
        condition => condition,
    }
}

pub fn faces_of(conditions: &[FaceCondition]) -> Faces {
    let weighs = conditions.iter().any(|c| matches!(c, FaceCondition::BodyForce { .. }));
    let mut faces = Faces::default();
    for condition in conditions.iter().map(whole) {
        match condition {
            FaceCondition::Fixed { triangles, .. }
            | FaceCondition::Spring { triangles, .. }
            | FaceCondition::Bolt { triangles, .. } => faces.held.extend(triangles),
            FaceCondition::Force { triangles, .. } | FaceCondition::ForceAt { triangles, .. } => {
                faces.loaded.extend(triangles)
            }
            // On supports of its own it carries its weight, so it is no loose piece.
            FaceCondition::Zone {
                triangles,
                zone: Zone::Solid,
                ..
            } if weighs => faces.loaded.extend(triangles),
            FaceCondition::Output { triangles, .. } => {
                faces.moved.push(HashSet::from_iter(triangles.iter().copied()));
            }
            _ => {}
        }
    }
    faces
}

/// What heads inside of a hole keep empty up to its ends.
pub fn pockets_of(part: &Computed, cx: &Context<'_>) -> Result<Vec<Pocket>> {
    let mut pockets = vec![];
    for condition in &part.conditions {
        let FaceCondition::Within { spot, condition } = condition else {
            continue;
        };
        let FaceCondition::Bolt { triangles, head, ends } = &**condition else {
            continue;
        };
        for hole in holes(&part.surface, triangles, Some(spot), cx)? {
            for end in (0..2).filter(|end| ends[*end] && hole.sunk[*end] && hole.flat[*end]) {
                if let Body::Cylinder { from, to, radius } = hole.pocket(end, hole.head_radius(end, *head)) {
                    pockets.push(Pocket { from, to, radius });
                }
            }
        }
    }
    Ok(pockets)
}

fn largest(stress: &[f32]) -> f32 {
    stress.iter().fold(0.0, |most, x| most.max(*x))
}

fn largest_of(stress: &[f32]) -> String {
    format!("largest von Mises stress {:.5e}\n", largest(stress))
}

/// A line for each condition that does something, by its place in the job file.
fn effects_of<'a>(effects: impl Iterator<Item = (usize, &'a FaceCondition, &'a Effect)>) -> String {
    let vector = |v: &[f64; 3]| v.map(|x| format!("{x:12.5e}")).join(" ");
    let mut text = String::new();
    for (number, condition, effect) in effects {
        let number = number + 1;
        let name = match whole(condition) {
            FaceCondition::Fixed { .. } => "fixed",
            FaceCondition::Force { .. } | FaceCondition::ForceAt { .. } => "force",
            FaceCondition::Output { .. } => "output",
            FaceCondition::Spring { .. } => "spring",
            FaceCondition::Bolt { .. } => "bolt",
            _ => continue,
        };
        text += &match effect {
            Effect::None => format!("condition {number}, {name}: does not act on the result\n"),
            Effect::Moved { displacement, .. } => {
                format!(
                    "condition {number}, {name}: mean displacement {}\n",
                    vector(displacement)
                )
            }
            Effect::Holds { force, moment, .. } => format!(
                "condition {number}, {name}: force {}, moment {}\n",
                vector(force),
                vector(moment)
            ),
        };
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::part::{Then, mesh, mesh_file, optimize, stl};
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    fn with<T>(run: impl FnOnce(&Context<'_>) -> T) -> T {
        let (pool, cancel) = (NativePool::new(2).unwrap(), CancelWord::new());
        run(&Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        })
    }

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("topo-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A box with one corner in the origin. Its faces are 0 and 1 at both ends along x, then those along y and z.
    fn block(size: [f64; 3]) -> Surface {
        let points = (0..8)
            .map(|c| [0, 1, 2].map(|d| f64::from(c >> d & 1) * size[d]))
            .collect();
        let sides = [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ];
        let triangles = sides.iter().flat_map(|[a, b, c, d]| [[*a, *b, *c], [*a, *c, *d]]);
        Surface {
            points,
            triangles: triangles.collect(),
        }
    }

    const PULL: f64 = 1000.0;
    const YOUNG: f64 = 2000.0;
    const SIZE: [f64; 3] = [40.0, 20.0, 20.0];
    /// Of a bar of this size
    const STRESS: f64 = PULL / (SIZE[1] * SIZE[2]);
    const STRETCH: f64 = STRESS / YOUNG * SIZE[0];

    /// A solid bar pulled along x, with its lengths times `scale`.
    fn bar(file: &str, cell: Option<f64>, scale: f64) -> Value {
        json!({
            "file": file, "angle": 30, "cellSize": cell.map(|c| c * scale),
            "material": {"young": YOUNG / scale / scale, "poisson": 0},
            "conditions": [
                {"type": "fixed", "faces": [0], "components": [true, true, true]},
                {"type": "force", "faces": [1], "force": [PULL, 0, 0], "per": "total"},
            ],
            "parameters": {
                "volumeFraction": 1, "penalty": 3, "epsilon": 1e-6, "filterRadius": 3.0 * scale, "moveLimit": 0.05,
                "betaInterval": 10, "betaMax": 128, "maxIterations": 2, "tolerance": 1e-5,
            },
        })
    }

    /// Both reports for the load case `load`
    fn reports(folder: &Folder, job: &Value, load: usize) -> [String; 2] {
        let path = folder.0.join("job.json");
        std::fs::write(&path, job.to_string()).unwrap();
        with(|cx| {
            let mut out = optimize(&path, Then::default(), cx, None, |_| ()).unwrap();
            let evaluated = evaluate(&mut out, load, cx).unwrap().report;
            let solid = out.part.solid(cx).unwrap();
            let cut = cut_out(out.part, solid, cx).unwrap();
            [evaluated, recalculate(&cut, load, cx).unwrap().report]
        })
    }

    /// The numbers that follow a text
    fn after(report: &str, text: &str) -> Vec<f64> {
        let rest = report
            .split(text)
            .nth(1)
            .unwrap_or_else(|| panic!("no {text} in {report}"));
        let line = rest.lines().next().unwrap();
        line.split([' ', ',']).filter_map(|word| word.parse().ok()).collect()
    }

    /// Lengths times `scale` divide the stress by its square.
    fn expect_bar(report: &str, scale: f64) {
        let near = |found: f64, exact: f64, off: f64, what: &str| {
            assert!(
                (found / exact - 1.0).abs() < off,
                "{what}: {found}, not {exact}\n{report}"
            );
        };
        near(
            after(report, "von Mises stress ")[0],
            STRESS / scale / scale,
            1e-3,
            "stress",
        );
        // Supports give way a little, as springs over the faces.
        near(
            after(report, "force: mean displacement")[0],
            STRETCH * scale,
            0.011,
            "displacement",
        );
        near(after(report, "fixed: force")[0], -PULL, 1e-3, "support");
    }

    #[test]
    fn a_pulled_bar_has_its_stress_and_stretch_in_every_unit_and_with_smaller_cells() {
        for (name, scale, cell) in [
            ("mm", 1.0, 4.0),
            ("fine", 1.0, 2.0),
            ("small", 0.1, 4.0),
            ("large", 8.0, 4.0),
        ] {
            let folder = Folder::new(name);
            let file = stl(&block(SIZE.map(|x| x * scale)));
            std::fs::write(folder.0.join("bar.stl"), file).unwrap();
            for report in reports(&folder, &bar("bar.stl", Some(cell), scale), 0) {
                expect_bar(&report, scale);
            }
        }
    }

    /// A pull along x that one case has and a second one that only the other has; the body force across the bar belongs to the first.
    #[test]
    fn each_load_case_has_values_of_its_own() {
        let folder = Folder::new("cases");
        std::fs::write(folder.0.join("bar.stl"), stl(&block(SIZE))).unwrap();
        let mut job = bar("bar.stl", Some(4.0), 1.0);
        let more = [
            json!({"type": "force", "faces": [1], "force": [-3.0 * PULL, 0, 0], "per": "total"}),
            json!({"type": "body-force", "force": [0, 1e-3, 0]}),
        ];
        job["conditions"].as_array_mut().unwrap().extend(more);
        job["cases"] =
            json!([{"weight": 2, "forces": [2]}, {"weight": 1, "forces": [1]}, {"weight": 1, "forces": [1, 3]}]);
        for report in reports(&folder, &job, 1) {
            expect_bar(&report, 1.0);
            assert!(!report.contains("condition 3"), "{report}");
        }
        let stretch =
            |load: usize| reports(&folder, &job, load).map(|report| after(&report, "force: mean displacement"));
        for moved in stretch(0) {
            assert!((moved[0] / (-3.0 * STRETCH) - 1.0).abs() < 0.011, "{moved:?}");
            assert!(moved[1].abs() < 1e-3 * STRETCH);
        }
        for moved in stretch(2) {
            assert!(moved[1] > 1e-2 * STRETCH, "{moved:?}");
        }
        // In no case, so in each
        job["cases"] = json!([{"weight": 2, "forces": [2]}, {"weight": 1, "forces": [1]}]);
        let of = |load: usize| reports(&folder, &job, load).map(|report| after(&report, "force: mean displacement"));
        for moved in [0, 1].into_iter().flat_map(of) {
            assert!(moved[1] > 1e-2 * STRETCH, "{moved:?}");
        }
    }

    #[test]
    fn a_mesh_file_gives_the_same_also_with_a_symmetry() {
        let folder = Folder::new("mesh");
        let source = folder.0.join("bar.stl");
        std::fs::write(&source, stl(&block(SIZE))).unwrap();
        let file = with(|cx| mesh_file(false, &mesh(&source, 4.0, 30.0, false, cx).unwrap(), cx).unwrap());
        std::fs::write(folder.0.join("bar.msh"), file).unwrap();
        let mut job = bar("bar.msh", None, 1.0);
        job.as_object_mut().unwrap().remove("cellSize");
        let faces = with(|cx| crate::part::faces(&folder.0.join("bar.msh"), 30.0, cx)).unwrap();
        // The order of the faces of a mesh is its own.
        let at = |x: &str| {
            let line = faces.lines().skip(1).find(|line| {
                let words: Vec<&str> = line.split_whitespace().collect();
                words[3] == x && words[6] == x
            });
            line.unwrap().split_whitespace().next().unwrap().parse::<u32>().unwrap()
        };
        job["conditions"][0]["faces"] = json!([at("0.000")]);
        job["conditions"][1]["faces"] = json!([at("40.000")]);
        for symmetry in [json!([]), json!(["y"])] {
            job["symmetry"] = symmetry;
            for report in reports(&folder, &job, 0) {
                expect_bar(&report, 1.0);
            }
        }
    }

    #[test]
    fn the_void_beside_the_part_does_not_count() {
        assert_eq!(in_solid(&[0.0, 0.5, 0.6, 1.0], &[9.0, 8.0, 2.0, 1.0], 0.5), [2.0, 1.0]);
    }

    #[test]
    fn a_result_in_pieces_has_no_values() {
        let folder = Folder::new("pieces");
        std::fs::write(folder.0.join("bar.stl"), stl(&block(SIZE))).unwrap();
        let mut job = bar("bar.stl", Some(4.0), 1.0);
        let gap = json!({"type": "void", "body": {"kind": "box", "min": [12, -1, -1], "max": [28, 21, 21]}});
        job["conditions"].as_array_mut().unwrap().push(gap);
        let path = folder.0.join("job.json");
        std::fs::write(&path, job.to_string()).unwrap();
        with(|cx| {
            let mut out = optimize(&path, Then::default(), cx, None, |_| ()).unwrap();
            let refused = evaluate(&mut out, 0, cx).err().expect("no values").to_string();
            assert!(refused.contains("does not carry its loads"));
            let solid = out.part.solid(cx).unwrap();
            let refused = cut_out(out.part, solid, cx).err().expect("no values").to_string();
            assert!(refused.contains("does not join its loads"));
        });
    }

    #[test]
    fn only_a_part_that_weighs_keeps_its_solid_zones() {
        let zone = FaceCondition::Zone {
            triangles: vec![7],
            depth: 1.0,
            straight: false,
            zone: Zone::Solid,
        };
        assert!(faces_of(std::slice::from_ref(&zone)).loaded.is_empty());
        let weight = FaceCondition::BodyForce {
            force: [0.0, 0.0, -1.0],
        };
        assert_eq!(faces_of(&[zone, weight]).loaded, HashSet::from([7]));
    }
}
