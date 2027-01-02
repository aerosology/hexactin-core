//! The reference cases of `fixtures/reference/` on a grid or as a free mesh: reading, computing and comparing them. The
//! format is described in `fixtures/README.md`.

use serde_json::Value;
use std::error::Error;
use std::path::Path;
use topo_core::discretization::{CellKind, Grid, Mesh, number as grid_number};
use topo_core::job::{Context, Job, Status};
use topo_core::opt::{Iteration, Optimization};
use topo_core::problem::{Aim, Block, Condition, Material, Parameters, Problem, Turning, Zone};
use topo_core::symmetry::Symmetry;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub struct Densities {
    pub design: Vec<f64>,
    pub physical: Vec<f64>,
}

pub enum Place {
    Grid(Grid),
    Mesh(Mesh),
}

pub struct Case {
    pub place: Place,
    pub problem: Problem,
    /// Only for a grid, whose case must have it.
    pub symmetry: Symmetry,
    pub parameters: Parameters,
    /// Compliance, volume and change of every iteration.
    pub history: Vec<[f64; 3]>,
    pub end: Option<Densities>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Deviation {
    /// Relative, while β < 16.
    pub compliance: f64,
    /// Relative, from β = 16 on.
    pub compliance_sharp: f64,
    pub volume: f64,
    pub change: f64,
}

struct Arrays<'a> {
    about: &'a Value,
    bytes: Vec<u8>,
}

impl Arrays<'_> {
    fn has(&self, name: &str) -> bool {
        self.about[name].is_object()
    }

    fn read<const N: usize, T>(&self, name: &str, one: fn([u8; N]) -> T) -> Result<Vec<T>> {
        let about = &self.about[name];
        let number = |v: &Value| v.as_u64().map(|v| v as usize).ok_or(format!("no array {name}"));
        let start = number(&about["offset"])?;
        let shape = about["shape"].as_array().ok_or(format!("no shape of {name}"))?;
        let mut count = 1;
        for size in shape {
            count *= number(size)?;
        }
        let bytes = self
            .bytes
            .get(start..start + N * count)
            .ok_or(format!("{name} is cut off"))?;
        Ok(bytes.as_chunks::<N>().0.iter().map(|b| one(*b)).collect())
    }
}

/// The example `beam_3d` has no arrays; its supports and loads are those of `fixtures/examples/beam_3d.json`.
fn beam_3d(cells: usize) -> Result<(Grid, Vec<Condition>)> {
    let across = (1..).find(|n| 3 * n * n * n >= cells).unwrap_or(1);
    if 3 * across * across * across != cells {
        return Err(format!("beam_3d with {cells} cells").into());
    }
    let grid = Grid {
        cells: [across, 3 * across, across],
        size: [10.0 / across as f64; 3],
        origin: [0.0; 3],
    };
    let block = |min, max| Block { min, max };
    let conditions = vec![
        Condition::Fixed {
            blocks: vec![
                block([0.0, 0.0, 0.0], [1.5, 0.0, 10.0]),
                block([8.5, 0.0, 0.0], [10.0, 0.0, 10.0]),
            ],
            components: [true; 3],
        },
        Condition::Load {
            blocks: vec![block([4.5, 30.0, 4.5], [5.5, 30.0, 5.5])],
            traction: [0.0, 0.0, -2.0],
        },
    ];
    Ok((grid, conditions))
}

fn zone(number: u8) -> Zone {
    match number {
        0 => Zone::Free,
        1 => Zone::Solid,
        _ => Zone::Void,
    }
}

/// Takes the cells as they are. The files number the corners of a cube along its axes, and a cell may be mirrored.
fn free_mesh(arrays: &Arrays<'_>, kind: CellKind, material: Material) -> Result<(Mesh, Problem, Option<Densities>)> {
    let points = arrays.read("nodes", f64::from_le_bytes)?.as_chunks::<3>().0.to_vec();
    let mut nodes = arrays.read("cells", u32::from_le_bytes)?;
    for cell in nodes.chunks_exact_mut(kind.nodes()) {
        let origin = points[cell[0] as usize];
        let [a, b, c] = [1, 2, if kind == CellKind::Hexahedron { 4 } else { 3 }]
            .map(|corner: usize| std::array::from_fn::<f64, 3, _>(|d| points[cell[corner] as usize][d] - origin[d]));
        let volume = a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if kind == CellKind::Hexahedron {
            cell.swap(2, 3);
            cell.swap(6, 7);
            if volume < 0.0 {
                let (base, top) = cell.split_at_mut(4);
                base.swap_with_slice(top);
            }
        } else if volume < 0.0 {
            cell.swap(0, 1);
        }
    }
    let problem = Problem {
        load: arrays.read("load", f64::from_le_bytes)?,
        fixed: arrays.read("fixed", |[b]: [u8; 1]| b != 0)?,
        zones: arrays.read("zones", |[b]: [u8; 1]| zone(b))?,
        ..Problem::new(material, 0, 0)?
    };
    let end = if arrays.has("design") {
        Some(Densities {
            design: arrays.read("design", f64::from_le_bytes)?,
            physical: arrays.read("physical", f64::from_le_bytes)?,
        })
    } else {
        None
    };
    let kinds = vec![kind; nodes.len() / kind.nodes()];
    Ok((Mesh { points, kinds, nodes }, problem, end))
}

fn turning(about: &Value, arrays: &Arrays<'_>) -> Result<Vec<Turning>> {
    let one = |(n, about): (usize, &Value)| {
        let force = |d: usize| about["force"][d].as_f64().ok_or("a force needs three values");
        let normal = match about["mode"].as_str() {
            Some("any") => None,
            Some("yz") => Some(0),
            Some("xz") => Some(1),
            Some("xy") => Some(2),
            other => return Err(format!("no direction {other:?}").into()),
        };
        let angle = about["direction_angle"].as_f64().unwrap_or(0.0);
        Ok(Turning {
            spread: arrays.read(&format!("spread_{n}"), f64::from_le_bytes)?,
            force: [force(0)?, force(1)?, force(2)?],
            aim: normal.map_or(Aim::Any, |normal| Aim::Around { normal, angle }),
        })
    };
    about.as_array().into_iter().flatten().enumerate().map(one).collect()
}

/// Finds the grid behind nodes and cells in any order. A plane case gets one layer of cells of thickness 1, with half
/// of each load on either side. Also returns the place of each node of the file in the first layer.
fn from_arrays(
    arrays: &Arrays<'_>,
    dimension: usize,
    material: Material,
) -> Result<(Grid, Problem, Densities, Vec<usize>)> {
    let nodes = arrays.read("nodes", f64::from_le_bytes)?;
    let cells = arrays.read("cells", u32::from_le_bytes)?;
    let fixed = arrays.read("fixed", |[b]: [u8; 1]| b != 0)?;
    let load = arrays.read("load", f64::from_le_bytes)?;
    let zones = arrays.read("zones", |[b]: [u8; 1]| b)?;
    let design = arrays.read("design", f64::from_le_bytes)?;
    let physical = arrays.read("physical", f64::from_le_bytes)?;

    let mut grid = Grid {
        cells: [1; 3],
        size: [1.0; 3],
        origin: [0.0; 3],
    };
    for d in 0..dimension {
        let mut places: Vec<f64> = nodes.iter().skip(d).step_by(dimension).copied().collect();
        places.sort_by(f64::total_cmp);
        let (first, last) = (places[0], places[places.len() - 1]);
        places.dedup_by(|a, b| (*a - *b).abs() < 1e-9 * (last - first));
        grid.cells[d] = places.len() - 1;
        grid.size[d] = (last - first) / grid.cells[d] as f64;
        grid.origin[d] = first;
    }
    let place = |node: usize| -> [usize; 3] {
        std::array::from_fn(|d| {
            if d < dimension {
                ((nodes[dimension * node + d] - grid.origin[d]) / grid.size[d]).round() as usize
            } else {
                0
            }
        })
    };

    let count = grid.node_count();
    let mut problem = Problem::new(material, grid.cell_count(), count)?;
    let mut end = Densities {
        design: vec![f64::NAN; grid.cell_count()],
        physical: vec![f64::NAN; count],
    };
    let layers = if dimension == 2 { 2 } else { 1 };
    // The Python version makes the movement along the load at the output small, so against it large.
    let optional = |name| {
        if arrays.has(name) {
            arrays.read(name, f64::from_le_bytes)
        } else {
            Ok(vec![])
        }
    };
    let (springs, output) = (optional("springs")?, optional("output_load")?);
    if !output.is_empty() {
        problem.springs = vec![0.0; 3 * count];
        problem.output = vec![0.0; 3 * count];
    }
    for node in 0..nodes.len() / dimension {
        for layer in 0..layers {
            let mut at = place(node);
            at[2] += layer;
            let to = grid_number(grid.cells.map(|c| c + 1), at);
            end.physical[to] = physical[node];
            for d in 0..dimension {
                problem.load[3 * to + d] = load[dimension * node + d] / layers as f64;
                problem.fixed[3 * to + d] = fixed[dimension * node + d];
                if !output.is_empty() {
                    problem.springs[3 * to + d] = springs[dimension * node + d] / layers as f64;
                    problem.output[3 * to + d] = -output[dimension * node + d] / layers as f64;
                }
            }
            if dimension == 2 {
                problem.fixed[3 * to + 2] = true;
            }
        }
    }
    for (cell, corners) in cells.chunks_exact(1 << dimension).enumerate() {
        let first = corners
            .iter()
            .map(|n| place(*n as usize))
            .min()
            .ok_or("a cell without nodes")?;
        let to = grid_number(grid.cells, first);
        end.design[to] = design[cell];
        problem.zones[to] = zone(zones[cell]);
    }
    if end.design.iter().chain(&end.physical).any(|x| x.is_nan()) {
        return Err("the mesh is not a full grid".into());
    }
    let numbers = (0..nodes.len() / dimension).map(|node| grid_number(grid.cells.map(|c| c + 1), place(node)));
    let places = numbers.collect();
    Ok((grid, problem, end, places))
}

impl Case {
    /// Squares and cubes that form a grid are computed on it, unless `free` asks for the free mesh.
    pub fn read(path: &Path, free: bool) -> Result<Self> {
        let json: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let number = |name: &str| json[name].as_f64().ok_or(format!("{name} is missing"));
        let (dimension, kind) = match json["cell"].as_str() {
            Some("quadrilateral") if !free => (2, None),
            Some("hexahedron") if !free => (3, None),
            Some("hexahedron") => (3, Some(CellKind::Hexahedron)),
            Some("tetrahedron") => (3, Some(CellKind::Tetrahedron)),
            other => return Err(format!("cells of the kind {other:?} cannot be computed this way").into()),
        };
        let max_compliance = match (json["use_oc"].as_bool(), json["opt_compliance"].as_bool()) {
            (Some(true), Some(true)) => None,
            (Some(false), Some(false)) if !free => Some(number("compliance_bound")?),
            _ => return Err("this goal cannot be computed with this method".into()),
        };
        let mut history = vec![];
        for row in json["history"].as_array().ok_or("no history")? {
            let value = |i: usize| row[i].as_f64().ok_or("a gap in the history");
            history.push([value(0)?, value(1)?, value(2)?]);
        }
        let parameters = Parameters {
            volume_fraction: number("vol_frac")?,
            penalty: number("penalty")?,
            epsilon: number("epsilon")?,
            filter_radius: number("filter_radius")?,
            move_limit: number("move")?,
            beta_interval: number("beta_interval")? as usize,
            beta_max: number("beta_max")?,
            max_iterations: history.len(),
            // The references never stop early.
            tolerance: 1e-12,
            max_compliance,
            max_displacement: None,
            max_stress: None,
            least_frequency: None,
            conservatism: json["conservatism"].as_f64(),
            bending_modes: json["bendingModes"].as_bool().unwrap_or(false),
            solver_tolerance: None,
        };
        let material = Material {
            young: number("E")?,
            poisson: number("nu")?,
        };
        let about = &json["arrays"];
        let (place, problem, end) = if about["nodes"].is_object() {
            let bytes = std::fs::read(path.with_extension("bin"))?;
            let arrays = Arrays { about, bytes };
            let turning = turning(&json["turning"], &arrays)?;
            if let Some(kind) = kind {
                let (mesh, mut problem, end) = free_mesh(&arrays, kind, material)?;
                problem.turning = turning;
                (Place::Mesh(mesh), problem, end)
            } else {
                let (grid, mut problem, end, places) = from_arrays(&arrays, dimension, material)?;
                problem.turning = turning;
                for Turning { spread, .. } in &mut problem.turning {
                    let mut sorted = vec![0.0; spread.len()];
                    places.iter().zip(&*spread).for_each(|(to, x)| sorted[*to] = *x);
                    *spread = sorted;
                }
                (Place::Grid(grid), problem, Some(end))
            }
        } else if kind.is_none()
            && path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("beam_3d"))
        {
            let (grid, conditions) = beam_3d(number("cells")? as usize)?;
            (Place::Grid(grid), grid.problem(material, &conditions)?, None)
        } else {
            return Err("this case has no arrays, and its loads are not known here".into());
        };
        Ok(Self {
            place,
            problem,
            symmetry: Symmetry::new(&[], [false; 3]),
            parameters,
            history,
            end,
        })
    }

    pub fn run(&self, cx: &Context<'_>, mut each: impl FnMut(&Iteration)) -> Result<(Optimization, Deviation)> {
        let mut job = match &self.place {
            Place::Grid(grid) => {
                let problem = self.problem.clone();
                Optimization::on_symmetric_grid(grid, None, problem, &self.symmetry, self.parameters, None)?
            }
            Place::Mesh(mesh) => Optimization::on_mesh(mesh, self.problem.clone(), self.parameters, None)?,
        };
        let mut most = Deviation::default();
        let raise = |most: &mut f64, by: f64| *most = if by > *most || by.is_nan() { by } else { *most };
        loop {
            let status = job.step(cx)?;
            let last = job.last().ok_or("no iteration")?;
            let [compliance, volume, change] = self.history[last.number - 1];
            let relative = (last.compliance / compliance - 1.0).abs();
            raise(
                if last.beta < 16.0 {
                    &mut most.compliance
                } else {
                    &mut most.compliance_sharp
                },
                relative,
            );
            raise(&mut most.volume, (last.volume - volume).abs());
            raise(&mut most.change, (last.change - change).abs());
            each(&last);
            if status == Status::Done {
                return Ok((job, most));
            }
        }
    }

    pub fn compare_end(&self, job: &Optimization) -> Option<[f64; 2]> {
        // Unlike f64::max this keeps a NaN.
        let more = |most: f64, x: f64| if x <= most || most.is_nan() { most } else { x };
        let largest = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0, |most, (a, b)| more(most, (a - b).abs()));
        let end = self.end.as_ref()?;
        Some([
            largest(&end.design, &job.state().design),
            largest(&end.physical, job.physical()),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use topo_core::job::CancelWord;
    use topo_core::pool::NativePool;

    fn try_read(name: &str, free: bool) -> Result<Case> {
        let path = format!("{}/../../fixtures/reference/{name}.json", env!("CARGO_MANIFEST_DIR"));
        Case::read(Path::new(&path), free)
    }

    fn deviations(name: &str, free: bool) -> (Case, Optimization, Deviation) {
        let case = try_read(name, free).unwrap();
        let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let (job, most) = case.run(&cx, |_| ()).unwrap();
        println!("{name}: {most:?}");
        assert!(
            most.compliance < 1e-6 && most.compliance_sharp < 1e-5,
            "{name}: {most:?}"
        );
        assert!(most.volume < 1e-6 && most.change < 1e-6, "{name}: {most:?}");
        (case, job, most)
    }

    fn end(name: &str, free: bool) {
        let (case, job, _) = deviations(name, free);
        let [design, physical] = case.compare_end(&job).unwrap();
        println!("{name}: design {design:.1e}, physical {physical:.1e}");
        assert!(design < 1e-3 && physical < 1e-3, "{name}: {design} {physical}");
    }

    #[test]
    fn beam_2d_agrees_with_the_python_version() {
        end("beam_2d", false);
    }

    #[test]
    fn block_hex_agrees_with_the_python_version() {
        end("block_hex", false);
    }

    #[test]
    fn block_hex_as_a_free_mesh_agrees_with_the_python_version() {
        end("block_hex", true);
    }

    #[test]
    fn zones_agree_with_the_python_version() {
        end("block_zones", false);
        end("block_zones", true);
    }

    #[test]
    fn uncertain_directions_agree_with_the_python_version() {
        end("block_directions", false);
        end("block_directions", true);
    }

    /// The same cubes with a stored matrix and without.
    #[test]
    fn block_hex_is_the_same_on_a_grid_and_as_a_free_mesh() {
        let histories = [false, true].map(|free| {
            let case = try_read("block_hex", free).unwrap();
            let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
            let cx = Context {
                pool: &pool,
                cancel: &cancel,
                id: 1,
            };
            let mut history = vec![];
            case.run(&cx, |i| history.push(*i)).unwrap();
            history
        });
        assert_eq!(histories.each_ref().map(|h| h.len()), [60; 2]);
        for (grid, free) in histories[0].iter().zip(&histories[1]) {
            let compliance = (grid.compliance / free.compliance - 1.0).abs();
            assert!(compliance < 1e-6, "{}: {compliance}", grid.number);
            assert!((grid.volume - free.volume).abs() < 1e-6, "{}", grid.number);
        }
    }

    /// The first iterations agree as closely as in the other cases. Later a density at a bound does not change at all
    /// here, while the inner solver of the Python version leaves changes of 1e-12 whose signs move its asymptotes. So
    /// the designs take slightly different ways to the same result.
    #[test]
    fn mechanism_2d_agrees_with_the_python_version() {
        let mut case = try_read("mechanism_2d", false).unwrap();
        let (pool, cancel) = (NativePool::new(4).unwrap(), CancelWord::new());
        let cx = Context {
            pool: &pool,
            cancel: &cancel,
            id: 1,
        };
        let (_, whole) = case.run(&cx, |_| ()).unwrap();
        println!("{whole:?}");
        assert!(
            whole.compliance < 1e-2 && whole.compliance_sharp < 1e-2 && whole.volume < 1e-2,
            "{whole:?}"
        );
        case.parameters.max_iterations = 15;
        let (_, start) = case.run(&cx, |_| ()).unwrap();
        println!("{start:?}");
        assert!(
            start.compliance < 1e-6 && start.volume < 1e-6 && start.change < 1e-6,
            "{start:?}"
        );
    }

    #[test]
    fn block_tet_agrees_with_the_python_version() {
        end("block_tet", true);
    }

    #[test]
    #[ignore = "takes a minute"]
    fn beam_3d_24_agrees_with_the_python_version() {
        deviations("beam_3d_24", false);
    }

    #[test]
    #[ignore = "takes several minutes"]
    fn beam_3d_48_agrees_with_the_python_version() {
        deviations("beam_3d_48", false);
    }

    /// Loads and supports from blocks must be those the Python version computed from its regions.
    #[test]
    fn blocks_give_the_loads_and_supports_of_beam_2d() {
        let case = try_read("beam_2d", false).unwrap();
        let Place::Grid(grid) = &case.place else {
            panic!("no grid")
        };
        let block = |min, max| vec![Block { min, max }];
        let conditions = [
            Condition::Fixed {
                blocks: block([0.0, 0.0, 0.0], [0.0, 20.0, 1.0]),
                components: [true; 3],
            },
            Condition::Fixed {
                blocks: block([0.0, 0.0, 0.0], [60.0, 20.0, 1.0]),
                components: [false, false, true],
            },
            // The region of the example excludes its ends at y = 8 and 12.
            Condition::Load {
                blocks: block([60.0, 8.5, 0.0], [60.0, 11.5, 1.0]),
                traction: [0.0, -0.2, 0.0],
            },
        ];
        let problem = grid.problem(case.problem.material, &conditions).unwrap();
        assert_eq!(problem.fixed, case.problem.fixed);
        for (ours, reference) in problem.load.iter().zip(&case.problem.load) {
            assert!((ours - reference).abs() < 1e-15, "{ours} {reference}");
        }
    }

    #[test]
    fn a_case_that_cannot_be_computed_is_refused() {
        for (name, free) in [("mechanism_2d", true), ("shell_3d", true), ("beam_2d", true)] {
            assert!(try_read(name, free).is_err(), "{name}");
        }
    }
}
