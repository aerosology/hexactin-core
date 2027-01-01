//! Own parts: the faces of a file, and a job file computed to an STL file. `docs/command-line.md` describes both.

use crate::threads::Look;
use serde::Deserialize;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use topo_core::check::checksum;
use topo_core::discretization::Grid;
use topo_core::job::{Context, Job, Status};
use topo_core::opt::Iteration;
use topo_core::problem::{Aim, Material, Parameters, Zone};
use topo_core::symmetry::Turn;
use topo_geom::place::{Body, FaceCondition, Per, Spot, plan, sampling_grid, turns};
use topo_geom::run::{PartInGrid, Run, Stage, Start};
use topo_geom::{AtNodes, Fitted, OpenFile, Part, Surface, Volume, body_fitted, flat_fitted, iso_surface, msh, vtu};

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The names are those of `OptimizePartSpec` in `interface/protocol.ts`, with faces instead of triangles.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct JobFile {
    /// Relative to the job file.
    file: String,
    /// Between the triangles of two faces, in degrees.
    angle: f64,
    /// Edge of the cubes. A mesh file has its own cells and none of these.
    cell_size: Option<f64>,
    material: MaterialEntry,
    conditions: Vec<Entry>,
    #[serde(default)]
    symmetry: Vec<String>,
    continuation: Option<ContinuationEntry>,
    parameters: ParametersEntry,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaterialEntry {
    young: f64,
    poisson: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ContinuationEntry {
    coarse_iterations: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ParametersEntry {
    volume_fraction: f64,
    penalty: f64,
    epsilon: f64,
    filter_radius: f64,
    move_limit: f64,
    beta_interval: usize,
    beta_max: f64,
    max_iterations: usize,
    tolerance: f64,
    max_compliance: Option<f64>,
    max_displacement: Option<f64>,
    max_stress: Option<f64>,
    conservatism: Option<f64>,
    #[serde(default)]
    bending_modes: bool,
    solver_tolerance: Option<f64>,
    #[serde(default)]
    keeps_best: bool,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum PerEntry {
    Total,
    Area,
}

impl From<PerEntry> for Per {
    fn from(per: PerEntry) -> Self {
        match per {
            PerEntry::Total => Self::Total,
            PerEntry::Area => Self::Area,
        }
    }
}

#[derive(Clone, Copy, Deserialize)]
#[serde(
    rename_all = "lowercase",
    deny_unknown_fields,
    expecting = "`aim` needs \"any\", or `normal` and `angle` and nothing else"
)]
enum AimEntry {
    Any,
    #[serde(untagged)]
    Around {
        normal: usize,
        angle: f64,
    },
}

/// The condition then acts on what lies at most `radius` away from `center` only, or between the planes through both
/// points, across the line from one to the other.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpotEntry {
    center: Option<[f64; 3]>,
    radius: Option<f64>,
    from: Option<[f64; 3]>,
    to: Option<[f64; 3]>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Entry {
    Fixed {
        faces: Vec<u32>,
        within: Option<SpotEntry>,
        components: [bool; 3],
    },
    Force {
        faces: Vec<u32>,
        within: Option<SpotEntry>,
        force: [f64; 3],
        per: PerEntry,
        aim: Option<AimEntry>,
        /// Where the whole force acts, which may be beside the part.
        at: Option<[f64; 3]>,
    },
    Output {
        faces: Vec<u32>,
        within: Option<SpotEntry>,
        direction: [f64; 3],
    },
    Spring {
        faces: Vec<u32>,
        within: Option<SpotEntry>,
        stiffness: [f64; 3],
        per: PerEntry,
    },
    Bolt {
        faces: Vec<u32>,
        within: Option<SpotEntry>,
        head: Option<f64>,
        ends: [bool; 2],
    },
    #[serde(rename = "body-force")]
    BodyForce {
        force: [f64; 3],
    },
    Solid(ZoneEntry),
    Void(ZoneEntry),
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum ZoneEntry {
    Near {
        faces: Vec<u32>,
        within: Option<SpotEntry>,
        depth: f64,
        #[serde(default)]
        straight: bool,
    },
    In {
        body: BodyEntry,
    },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum BodyEntry {
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    Cylinder {
        from: [f64; 3],
        to: [f64; 3],
        radius: f64,
    },
    Cone {
        from: [f64; 3],
        to: [f64; 3],
        radii: [f64; 2],
    },
    /// What the surface in a file encloses, in the coordinates of the part. Relative to the job file.
    File {
        file: String,
    },
}

/// In the order of [`turns`].
const SYMMETRIES: [&str; 12] = [
    "x", "y", "z", "x=y", "x=-y", "y=z", "y=-z", "z=x", "z=-x", "turn-x", "turn-y", "turn-z",
];

fn read(path: &Path, cx: &Context<'_>) -> Result<Part> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut open = OpenFile::new(&path.to_string_lossy(), bytes)?;
    while open.step(cx)? == Status::Running {}
    open.take().ok_or_else(|| "the file has no part".into())
}

/// `open` reads a file beside the job file.
fn condition(entry: Entry, of_triangle: &[u32], open: &dyn Fn(&str) -> Result<Part>) -> Result<FaceCondition> {
    let on = |faces: Vec<u32>| -> Result<Vec<u32>> {
        if let Some(missing) = faces.iter().find(|f| !of_triangle.contains(f)) {
            return Err(format!("the part has no face {missing} at this angle; `hexactine faces` lists them").into());
        }
        let all = (0..).zip(of_triangle);
        Ok(all.filter(|(_, face)| faces.contains(face)).map(|(t, _)| t).collect())
    };
    let zone = |entry, zone| -> Result<_> {
        Ok(match entry {
            ZoneEntry::Near {
                faces,
                within,
                depth,
                straight,
            } => (
                FaceCondition::Zone {
                    triangles: on(faces)?,
                    depth,
                    straight,
                    zone,
                },
                within,
            ),
            ZoneEntry::In { body } => {
                let of = |body| FaceCondition::ZoneIn { body, zone };
                let condition = match body {
                    BodyEntry::Box { min, max } => of(Body::Box { min, max }),
                    BodyEntry::Cylinder { from, to, radius } => of(Body::Cylinder { from, to, radius }),
                    BodyEntry::Cone { from, to, radii } => of(Body::Cone { from, to, radii }),
                    BodyEntry::File { file } => FaceCondition::ZoneInside {
                        surface: Arc::new(open(&file)?.surface),
                        zone,
                    },
                };
                (condition, None)
            }
        })
    };
    let (condition, within) = match entry {
        Entry::Fixed {
            faces,
            within,
            components,
        } => (
            FaceCondition::Fixed {
                triangles: on(faces)?,
                components,
            },
            within,
        ),
        Entry::Force {
            faces,
            within,
            force,
            per,
            aim,
            at: Some(at),
        } => {
            if matches!(per, PerEntry::Area) || aim.is_some() {
                return Err("a force with `at` needs \"per\": \"total\" and has no `aim`".into());
            }
            let triangles = on(faces)?;
            (FaceCondition::ForceAt { triangles, force, at }, within)
        }
        Entry::Force {
            faces,
            within,
            force,
            per,
            aim,
            at: None,
        } => (
            FaceCondition::Force {
                triangles: on(faces)?,
                force,
                per: per.into(),
                aim: aim.map(|aim| match aim {
                    AimEntry::Any => Aim::Any,
                    AimEntry::Around { normal, angle } => Aim::Around { normal, angle },
                }),
            },
            within,
        ),
        Entry::Output {
            faces,
            within,
            direction,
        } => (
            FaceCondition::Output {
                triangles: on(faces)?,
                direction,
            },
            within,
        ),
        Entry::Spring {
            faces,
            within,
            stiffness,
            per,
        } => (
            FaceCondition::Spring {
                triangles: on(faces)?,
                stiffness,
                per: per.into(),
            },
            within,
        ),
        Entry::Bolt {
            faces,
            within,
            head,
            ends,
        } => (
            FaceCondition::Bolt {
                triangles: on(faces)?,
                head,
                ends,
            },
            within,
        ),
        Entry::BodyForce { force } => (FaceCondition::BodyForce { force }, None),
        Entry::Solid(entry) => zone(entry, Zone::Solid)?,
        Entry::Void(entry) => zone(entry, Zone::Void)?,
    };
    Ok(match within {
        Some(spot) => FaceCondition::Within {
            spot: match (spot.center, spot.radius, spot.from, spot.to) {
                (Some(center), Some(radius), None, None) => Spot::Ball { center, radius },
                (None, None, Some(from), Some(to)) => Spot::Stretch { from, to },
                _ => return Err("`within` needs either `center` and `radius` or `from` and `to`".into()),
            },
            condition: Box::new(condition),
        },
        None => condition,
    })
}

/// Hexahedra along the surface of a part, or a single `layer` in a flat one.
pub fn mesh(path: &Path, size: f64, angle: f64, layer: bool, cx: &Context<'_>) -> Result<Fitted> {
    let fit = if layer { flat_fitted } else { body_fitted };
    Ok(fit(&read(path, cx)?, angle, size, cx)?)
}

/// Whether a mesh goes to a `.vtu` or a `.msh` file.
pub fn is_vtu(name: &str) -> Result<bool> {
    match name.to_ascii_lowercase().rsplit('.').next() {
        Some("vtu") => Ok(true),
        Some("msh") => Ok(false),
        _ => Err(format!("{name}: a mesh can be written as .msh or .vtu").into()),
    }
}

pub fn mesh_file(as_vtu: bool, fitted: &Fitted, cx: &Context<'_>) -> Result<Vec<u8>> {
    let mesh = &fitted.part.volume.as_ref().ok_or("the part has no mesh")?.mesh;
    Ok(if as_vtu {
        vtu(mesh, AtNodes::default(), cx)?
    } else {
        msh(mesh, cx)?
    })
}

/// One line per face: its number, area, number of triangles and bounding box.
pub fn faces(path: &Path, angle: f64, cx: &Context<'_>) -> Result<String> {
    let part = read(path, cx)?;
    let faces = part.faces(angle)?;
    let mut boxes = vec![(0, [f64::MAX; 3], [f64::MIN; 3]); faces.areas.len()];
    for (triangle, face) in part.surface.triangles.iter().zip(&faces.of_triangle) {
        let (count, min, max) = &mut boxes[*face as usize];
        *count += 1;
        for p in triangle.map(|p| part.surface.points[p as usize]) {
            *min = std::array::from_fn(|d| min[d].min(p[d]));
            *max = std::array::from_fn(|d| max[d].max(p[d]));
        }
    }
    let place = |p: &[f64; 3]| p.map(|x| format!("{x:10.3}")).join(" ");
    let mut text = format!(
        "face         area  triangles {:>32}   {:>32}\n",
        "from x, y, z", "to x, y, z"
    );
    for (face, ((count, min, max), area)) in boxes.iter().zip(&faces.areas).enumerate() {
        text += &format!("{face:4} {area:12.3} {count:10} {}   {}\n", place(min), place(max));
    }
    Ok(text)
}

pub struct Outcome {
    pub part: Computed,
    pub run: Box<Run>,
    /// As from `Optimization::show_kept`
    pub kept: Option<Iteration>,
}

/// What was computed, for an evaluation.
pub struct Computed {
    pub surface: Surface,
    /// Of a mesh file
    pub volume: Option<Volume>,
    pub grid: Grid,
    pub material: Material,
    pub conditions: Vec<FaceCondition>,
    /// At the nodes of the grid
    pub density: Vec<f32>,
    /// The result is solid from this density on.
    pub level: f64,
}

impl Computed {
    /// Around everything solid, not yet cut where the part ends.
    pub fn solid(&self, cx: &Context<'_>) -> Result<Surface> {
        Ok(iso_surface(&self.grid, &self.density, self.level, cx)?)
    }
}

impl Outcome {
    pub fn checksum(&self) -> u64 {
        checksum(&self.run.job().state().design)
    }
}

/// With a `look` the pool ends up with the number of threads that computes fastest.
pub fn optimize(
    path: &Path,
    cx: &Context<'_>,
    mut look: Option<Look>,
    mut each: impl FnMut(&Iteration),
) -> Result<Outcome> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file: JobFile = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let open = |name: &str| read(&path.parent().unwrap_or(Path::new("")).join(name), cx);
    let part = open(&file.file)?;
    let of_triangle = part.faces(file.angle)?.of_triangle;
    let conditions = file
        .conditions
        .into_iter()
        .map(|entry| condition(entry, &of_triangle, &open));
    let conditions = conditions.collect::<Result<Vec<_>>>()?;
    let turn = |name: &String| {
        let number = SYMMETRIES.iter().position(|s| s == name);
        number
            .map(|n| turns()[n])
            .ok_or(format!("there is no symmetry {name:?}"))
    };
    let chosen = file
        .symmetry
        .iter()
        .map(turn)
        .collect::<std::result::Result<Vec<Turn>, _>>()?;
    let coarse = file.continuation.map(|c| c.coarse_iterations);
    let grid = match (&part.volume, file.cell_size) {
        (Some(volume), None) => sampling_grid(&part.surface, volume)?,
        (None, Some(cell)) => plan(&part.surface, cell, &chosen, coarse.is_some(), cx)?.grid,
        (Some(_), Some(_)) => return Err("a mesh file is computed on its own cells: leave out \"cellSize\"".into()),
        (None, None) => return Err("\"cellSize\", the edge of the cubes, is missing".into()),
    };
    let ParametersEntry {
        volume_fraction,
        penalty,
        epsilon,
        filter_radius,
        move_limit,
        beta_interval,
        beta_max,
        max_iterations,
        tolerance,
        max_compliance,
        max_displacement,
        max_stress,
        conservatism,
        bending_modes,
        solver_tolerance,
        keeps_best,
    } = file.parameters;
    let start = Start {
        parameters: Parameters {
            volume_fraction,
            penalty,
            epsilon,
            filter_radius,
            move_limit,
            beta_interval,
            beta_max,
            max_iterations,
            tolerance,
            max_compliance,
            max_displacement,
            max_stress,
            conservatism,
            bending_modes,
            solver_tolerance,
        },
        from: None,
        keeps_best,
        kept: None,
        coarse,
        for_evaluation: false,
    };
    let material = Material {
        young: file.material.young,
        poisson: file.material.poisson,
    };
    let Part { surface, volume, .. } = part;
    let part = PartInGrid {
        surface: surface.clone(),
        volume: volume.clone(),
        grid,
        material,
        conditions: conditions.clone(),
        together: vec![],
        chosen,
        mirror_each: false,
        half: [None; 3],
    };
    let mut stage = Stage::Part(part, start);
    let mut run = loop {
        stage = match stage.next(cx)? {
            Stage::Running(run) => break run,
            next => next,
        };
    };
    let (mut shown, mut before, mut cells) = (0, Instant::now(), run.job().zones().len());
    loop {
        let status = run.step(cx)?;
        // Bolts take some steps without an iteration.
        if let Some(last) = run.job().last().filter(|i| i.number > shown) {
            shown = last.number;
            each(&last);
            if let Some(look) = &mut look {
                // The small cubes, which follow the large ones, need a look of their own.
                if run.job().zones().len() != cells {
                    cells = run.job().zones().len();
                    look.restart();
                }
                cx.pool
                    .set_threads(look.took(before.elapsed().as_secs_f64(), last.solver_iterations));
            }
            before = Instant::now();
        }
        if status == Status::Done {
            break;
        }
    }
    let kept = run.job_mut().show_kept();
    let mut density = vec![0.0; grid.node_count()];
    run.read(
        run.job().physical().as_chunks::<1>().0,
        0,
        density.as_chunks_mut::<1>().0,
    )?;
    // As `shownFrom` in `interface/protocol.ts`
    let largest = density.iter().fold(0.0, |most: f32, x| most.max(*x));
    let level = f64::from(largest / 2.0).min(0.5);
    Ok(Outcome {
        part: Computed {
            surface,
            volume,
            grid,
            material,
            conditions,
            density,
            level,
        },
        run,
        kept,
    })
}

/// Binary.
pub fn stl(surface: &Surface) -> Vec<u8> {
    let mut bytes = vec![0; 80];
    bytes.extend((surface.triangles.len() as u32).to_le_bytes());
    for triangle in &surface.triangles {
        // Readers work out the normal themselves when it is zero.
        bytes.extend([0; 12]);
        for x in triangle.iter().flat_map(|p| surface.points[*p as usize]) {
            bytes.extend((x as f32).to_le_bytes());
        }
        bytes.extend([0; 2]);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    fn with<T>(threads: usize, run: impl FnOnce(&Context<'_>) -> T) -> T {
        let (pool, cancel) = (NativePool::new(threads).unwrap(), CancelWord::new());
        run(&Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        })
    }

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(name)
    }

    /// Writes the job next to the others, so that its file is found, and says why it is refused.
    fn refusal(name: &str, change: impl FnOnce(&mut serde_json::Value)) -> String {
        let mut job = serde_json::from_slice(&std::fs::read(fixture("jobs/bracket.json")).unwrap()).unwrap();
        change(&mut job);
        job["file"] = fixture("geometry/bracket.stl").to_str().unwrap().into();
        let path = std::env::temp_dir().join(format!("topo-{}-{name}.json", std::process::id()));
        std::fs::write(&path, job.to_string()).unwrap();
        let result = with(2, |cx| optimize(&path, cx, None, |_| ()));
        std::fs::remove_file(&path).unwrap();
        result.err().map_or(String::new(), |e| e.to_string())
    }

    #[test]
    fn the_faces_of_the_bracket_are_listed() {
        let text = with(2, |cx| faces(&fixture("geometry/bracket.stl"), 30.0, cx)).unwrap();
        assert_eq!(text.lines().count(), 11, "{text}");
    }

    /// The browser tests compare the same jobs with the browser.
    #[test]
    fn a_job_ends_with_a_closed_surface_and_the_same_on_any_number_of_threads() {
        let run = |threads| {
            with(threads, |cx| {
                let mut iterations = vec![];
                let out = optimize(&fixture("jobs/bracket-symmetric.json"), cx, None, |i| {
                    iterations.push(*i)
                })
                .unwrap();
                (out.checksum(), stl(&out.part.solid(cx).unwrap()), iterations)
            })
        };
        let (checksum, file, iterations) = run(4);
        assert_eq!(
            iterations.iter().map(|i| i.number).collect::<Vec<_>>(),
            (1..=20).collect::<Vec<_>>()
        );
        assert!(iterations[19].compliance < iterations[0].compliance);
        let part = with(2, |cx| {
            let mut open = OpenFile::new("result.stl", file.clone()).unwrap();
            while open.step(cx).unwrap() == Status::Running {}
            open.take().unwrap()
        });
        let volume = part.report.volume.expect("a closed surface");
        // 40 % of the bracket, at most a cell more around it
        assert!(volume > 0.3 * 227_496.46 && volume < 0.7 * 227_496.46, "{volume}");
        assert_eq!(run(1), (checksum, file, iterations));
    }

    /// On a mesh, with bolts
    #[test]
    fn the_best_design_is_the_result() {
        let text = std::fs::read(fixture("jobs/bracket-mesh.json")).unwrap();
        let mut job: serde_json::Value = serde_json::from_slice(&text).unwrap();
        job["file"] = fixture("../core/topo-geom/tests/files/bracket.msh")
            .to_str()
            .unwrap()
            .into();
        for (name, value) in [("volumeFraction", 1.0), ("maxDisplacement", 0.4)] {
            job["parameters"][name] = value.into();
        }
        job["parameters"]["betaInterval"] = 2.into();
        job["parameters"]["maxIterations"] = 13.into();
        job["parameters"]["keepsBest"] = true.into();
        let path = std::env::temp_dir().join(format!("topo-{}-best.json", std::process::id()));
        std::fs::write(&path, job.to_string()).unwrap();
        let mut rows = vec![];
        with(4, |cx| {
            let out = optimize(&path, cx, None, |i| rows.push(*i));
            std::fs::remove_file(&path).unwrap();
            let Outcome { part, mut run, kept } = out.unwrap();
            let kept = kept.unwrap();
            assert!(
                kept.number == 12 && kept == rows[11] && kept.volume < rows[12].volume,
                "{kept:?}"
            );
            let solid = run.job_mut().solid(cx, part.level, 0).unwrap().unwrap();
            let moved = solid.displacement.chunks(3).zip(&solid.density);
            let moved = moved.filter(|(_, density)| **density >= part.level);
            let moves = moved.map(|(u, _)| u.iter().map(|x| x * x).sum::<f64>().sqrt());
            let far = moves.fold(0.0, f64::max);
            assert!(
                far <= 0.4 && (far / kept.displacement.unwrap() - 1.0).abs() < 1e-5,
                "{far} {kept:?}"
            );
        });
    }

    /// Job files name faces by these numbers, so they are part of the format.
    #[test]
    fn the_faces_keep_their_numbers() {
        // Each face by its first triangle and how many it has
        let numbered = |name: &str| {
            let part = with(2, |cx| read(&fixture(name), cx)).unwrap();
            let of_triangle = part.faces(30.0).unwrap().of_triangle;
            let count = of_triangle.iter().max().unwrap() + 1;
            let of = |face| {
                (0..of_triangle.len()).filter({
                    let of_triangle = &of_triangle;
                    move |t| of_triangle[*t] == face
                })
            };
            (0..count)
                .map(|face| (of(face).next().unwrap(), of(face).count()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            numbered("geometry/bracket.stl"),
            [
                (0, 1118),
                (1118, 212),
                (1330, 536),
                (1866, 346),
                (2212, 1288),
                (3500, 1288),
                (4788, 348),
                (5136, 222),
                (5358, 4732),
                (10090, 4724)
            ]
        );
        assert_eq!(
            numbered("../core/topo-geom/tests/files/bracket.msh"),
            [
                (0, 392),
                (1, 1104),
                (4, 1108),
                (5, 392),
                (9, 76),
                (16, 118),
                (50, 120),
                (54, 464),
                (307, 206),
                (351, 84)
            ]
        );
    }

    #[test]
    fn a_force_beside_its_faces_is_a_total() {
        let say = |more: serde_json::Value| {
            refusal("beside", |job| {
                let force = &mut job["conditions"][2];
                force["at"] = serde_json::json!([40, 25, 90]);
                for (name, value) in more.as_object().unwrap() {
                    force[name] = value.clone();
                }
                job["parameters"]["maxIterations"] = 1.into();
            })
        };
        assert_eq!(say(serde_json::json!({})), "");
        assert!(say(serde_json::json!({"per": "area"})).contains("a force with `at` needs"));
        assert!(say(serde_json::json!({"aim": "any"})).contains("has no `aim`"));
        let missing = refusal("obstacle", |job| {
            job["conditions"][7] = serde_json::json!({"type": "void", "body": {"kind": "file", "file": "none.stl"}});
        });
        assert!(missing.contains("none.stl"), "{missing}");
    }

    /// Every entry there is in version 1.0. This text only changes with version 2.0.
    #[test]
    fn a_job_file_of_version_1_0_is_read() {
        let read = |job: &str| serde_json::from_str::<JobFile>(job).unwrap();
        let all = read(
            r#"{
                "file": "part.stl", "angle": 30, "cellSize": 2.5, "material": {"young": 2000, "poisson": 0.3},
                "symmetry": ["x", "y", "z", "x=y", "x=-y", "y=z", "y=-z", "z=x", "z=-x", "turn-x", "turn-y", "turn-z"],
                "continuation": {"coarseIterations": 60},
                "conditions": [
                    {"type": "fixed", "faces": [8], "components": [true, false, true], "within": {"center": [1, 2, 3], "radius": 6}},
                    {"type": "force", "faces": [0], "force": [100, 0, 20], "per": "total", "aim": "any"},
                    {"type": "force", "faces": [0], "force": [1, 0, 2], "per": "area", "aim": {"normal": 1, "angle": 15}},
                    {"type": "spring", "faces": [3], "stiffness": [1, 0, 3], "per": "area", "within": {"from": [1, 2, 3], "to": [1, 2, 6]}},
                    {"type": "bolt", "faces": [9], "head": 22, "ends": [true, false], "within": {"from": [1, 2, 3], "to": [1, 2, 6]}},
                    {"type": "bolt", "faces": [9], "head": null, "ends": [true, true]},
                    {"type": "output", "faces": [1], "direction": [0, 0, 1], "within": {"center": [1, 2, 3], "radius": 6}},
                    {"type": "body-force", "force": [0, 0, -7.7e-5]},
                    {"type": "solid", "faces": [1], "depth": 5, "straight": true, "within": {"center": [1, 2, 3], "radius": 6}},
                    {"type": "void", "faces": [7], "depth": 5},
                    {"type": "void", "body": {"kind": "box", "min": [0, 0, 0], "max": [5, 5, 5]}},
                    {"type": "solid", "body": {"kind": "cylinder", "from": [0, 0, 0], "to": [0, 0, 5], "radius": 2}}
                ],
                "parameters": {
                    "volumeFraction": 0.4, "penalty": 3, "epsilon": 1e-6, "filterRadius": 3.75, "moveLimit": 0.05,
                    "betaInterval": 10, "betaMax": 128, "maxIterations": 100, "tolerance": 1e-5,
                    "maxCompliance": 1, "maxDisplacement": 0.1, "maxStress": 50, "conservatism": 1, "bendingModes": true, "solverTolerance": 1e-6
                }
            }"#,
        );
        assert!(all.symmetry.iter().all(|name| SYMMETRIES.contains(&name.as_str())));
        assert!(all.parameters.bending_modes && all.parameters.solver_tolerance == Some(1e-6));
        let least = read(
            r#"{
                "file": "part.msh", "angle": 30, "material": {"young": 2000, "poisson": 0.3},
                "conditions": [{"type": "solid", "faces": [1], "depth": 5}],
                "parameters": {
                    "volumeFraction": 0.4, "penalty": 3, "epsilon": 1e-6, "filterRadius": 3.75, "moveLimit": 0.05,
                    "betaInterval": 10, "betaMax": 128, "maxIterations": 100, "tolerance": 1e-5
                }
            }"#,
        );
        assert!(
            least.symmetry.is_empty() && !least.parameters.bending_modes && least.parameters.solver_tolerance.is_none()
        );
        assert!(matches!(
            least.conditions[0],
            Entry::Solid(ZoneEntry::Near { straight: false, .. })
        ));
    }

    #[test]
    fn a_job_that_cannot_be_meant_is_refused_by_name() {
        let face = refusal("face", |job| job["conditions"][0]["faces"][0] = 99.into());
        assert!(face.contains("no face 99"), "{face}");
        let typo = refusal("typo", |job| job["parameters"]["moveLimits"] = 1.into());
        assert!(typo.contains("moveLimits"), "{typo}");
        let cell = refusal("cell", |job| job["cellSize"] = serde_json::Value::Null);
        assert!(cell.contains("\"cellSize\""), "{cell}");
        let symmetry = refusal("symmetry", |job| job["symmetry"] = serde_json::json!(["w"]));
        assert!(symmetry.contains("\"w\""), "{symmetry}");
    }

    #[test]
    fn a_force_may_point_anywhere_or_turn_in_a_plane() {
        let aim = |text: &str| serde_json::from_str::<AimEntry>(text).unwrap();
        assert!(matches!(aim("\"any\""), AimEntry::Any));
        assert!(matches!(
            aim("{\"normal\": 2, \"angle\": 15}"),
            AimEntry::Around { normal: 2, .. }
        ));
    }

    #[test]
    fn a_misspelled_name_is_refused_in_an_uncertain_direction() {
        let aimed = |name, aim: serde_json::Value| {
            refusal(name, |job| {
                job["conditions"] = serde_json::json!([
                    {"type": "fixed", "faces": [8], "components": [true, true, true]},
                    {"type": "force", "faces": [0], "force": [100, 0, 20], "per": "total", "aim": aim},
                ]);
                job["parameters"]["conservatism"] = 1.into();
                job["parameters"]["maxIterations"] = 1.into();
            })
        };
        assert_eq!(aimed("aim-right", serde_json::json!({"normal": 1, "angle": 15})), "");
        let refused = aimed("aim-extra", serde_json::json!({"normal": 1, "angle": 15, "spread": 1}));
        assert!(refused.contains("`aim` needs"), "{refused}");
    }
}
