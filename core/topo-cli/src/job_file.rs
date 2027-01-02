//! The job file of an optimization, as `docs/command-line.md` describes it.

use crate::adjust::AdjustEntry;
use crate::part::Result;
use crate::struts::StrutsEntry;
use serde::Deserialize;
use std::path::Path;
use topo_geom::place::{FaceCondition, Mass, Per, Swinging};

/// The names are those of `OptimizePartSpec` in `interface/protocol.ts`, with faces instead of triangles.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct JobFile {
    /// Relative to the job file.
    pub file: String,
    /// Between the triangles of two faces, in degrees.
    pub angle: f64,
    /// Edge of the cubes. A mesh file has its own cells and none of these.
    pub cell_size: Option<f64>,
    pub material: MaterialEntry,
    pub conditions: Vec<Entry>,
    /// Without it all forces act together.
    pub cases: Option<Vec<CaseEntry>>,
    /// The highest compliance of the cases, each times its weight, is to become small instead of their mean.
    #[serde(default)]
    pub worst: bool,
    /// The slowest natural frequency is to become high, or the part light with a least one.
    pub vibration: Option<VibrationEntry>,
    #[serde(default)]
    pub symmetry: Vec<String>,
    pub continuation: Option<ContinuationEntry>,
    pub parameters: ParametersEntry,
    pub struts: Option<StrutsEntry>,
    pub adjust: Option<AdjustEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialEntry {
    pub young: f64,
    pub poisson: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseEntry {
    pub weight: f64,
    /// Their numbers among the conditions, from 0
    pub forces: Vec<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VibrationEntry {
    /// Per volume of solid material
    pub mass_density: f64,
    #[serde(default)]
    pub masses: Vec<MassEntry>,
    pub least_frequency: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MassEntry {
    pub faces: Vec<u32>,
    pub within: Option<SpotEntry>,
    pub mass: f64,
    /// Its center of gravity, which may be beside the part
    pub at: [f64; 3],
}

impl VibrationEntry {
    /// `on_faces` finds the triangles of a condition.
    pub fn read(self, on_faces: &dyn Fn(Entry) -> Result<FaceCondition>) -> Result<Swinging> {
        let masses = self.masses.into_iter().map(|one| one.read(on_faces));
        Ok(Swinging {
            density: self.mass_density,
            masses: masses.collect::<Result<_>>()?,
        })
    }
}

impl MassEntry {
    pub fn read(self, on_faces: &dyn Fn(Entry) -> Result<FaceCondition>) -> Result<Mass> {
        let pull = Entry::Force {
            faces: self.faces,
            within: self.within,
            force: [1.0, 0.0, 0.0],
            per: PerEntry::Total,
            aim: None,
            at: None,
        };
        Ok(Mass {
            mass: self.mass,
            at: self.at,
            pull: on_faces(pull)?,
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ContinuationEntry {
    pub coarse_iterations: usize,
    pub near_material: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ParametersEntry {
    pub volume_fraction: f64,
    pub penalty: f64,
    pub epsilon: f64,
    pub filter_radius: f64,
    pub move_limit: f64,
    pub beta_interval: usize,
    pub beta_max: f64,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub max_compliance: Option<f64>,
    pub max_displacement: Option<f64>,
    pub max_stress: Option<f64>,
    pub conservatism: Option<f64>,
    #[serde(default)]
    pub bending_modes: bool,
    pub solver_tolerance: Option<f64>,
    #[serde(default)]
    pub keeps_best: bool,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PerEntry {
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
pub enum AimEntry {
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
pub struct SpotEntry {
    pub center: Option<[f64; 3]>,
    pub radius: Option<f64>,
    pub from: Option<[f64; 3]>,
    pub to: Option<[f64; 3]>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum Entry {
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
pub enum ZoneEntry {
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
pub enum BodyEntry {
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

pub fn read(path: &Path) -> Result<JobFile> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file: JobFile = serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.cases.as_ref().is_some_and(Vec::is_empty) {
        return Err("\"cases\" has no load case".into());
    }
    if file.worst && file.cases.is_none() {
        return Err("\"worst\" needs \"cases\"".into());
    }
    Ok(file)
}

/// How many load cases a job has; `None` if all its forces act together.
pub fn cases(path: &Path) -> Result<Option<usize>> {
    Ok(read(path)?.cases.map(|cases| cases.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::part::SYMMETRIES;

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
    fn a_force_may_point_anywhere_or_turn_in_a_plane() {
        let aim = |text: &str| serde_json::from_str::<AimEntry>(text).unwrap();
        assert!(matches!(aim("\"any\""), AimEntry::Any));
        assert!(matches!(
            aim("{\"normal\": 2, \"angle\": 15}"),
            AimEntry::Around { normal: 2, .. }
        ));
    }
}
