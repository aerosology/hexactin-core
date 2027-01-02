//! Parts and their surface: reading files, checking what they contain, and grouping triangles into faces.
//!
//! Face numbers change with the angle that separates faces. Whatever has to last, such as a load, refers to triangles.

#![feature(portable_simd)]
#![cfg_attr(not(test), warn(clippy::disallowed_methods))]

mod angle;
mod chords;
mod fewer;
pub mod finished;
mod fitted;
mod iso;
mod memory;
mod mesh;
pub mod place;
pub mod recalculate;
mod repair;
pub mod run;
mod scan;
pub mod shift;
pub mod smooth;
mod stl;
pub mod struts;
mod surface;
mod vector;
mod weld;

pub use fitted::{Fitted, body_fitted, flat_fitted};
pub use iso::iso_surface;
pub use mesh::write::{AtNodes, msh, vtu};
use scan::{bad, find, starts_with};
use topo_core::discretization::Mesh;
use topo_core::job::{Context, Job, JobError, Status};
use vector::{bounds, cross, dot};
use weld::Welder;

/// Triangles with shared points, counterclockwise as seen from outside.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    pub points: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// The triangles grouped at one angle. Faces count from 0 in the order of their first triangle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Faces {
    pub of_triangle: Vec<u32>,
    pub areas: Vec<f64>,
    /// Pairs of points: the edges between two faces and the open ones.
    pub edges: Vec<[u32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Stl,
    /// Gmsh 2.2 and 4.1
    Msh,
    Vtu,
    Vtk,
    /// Abaqus, CalculiX
    Inp,
    /// Nastran
    Bdf,
    /// Read by OpenCascade outside of this crate, see [`OpenFile::from_step`].
    Step,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    Millimeter,
    Centimeter,
    Meter,
    Inch,
}

/// Edges are pairs of points.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub area: f64,
    /// None unless the surface is closed and consistently oriented.
    pub volume: Option<f64>,
    /// Connected pieces. A hollow inside a body counts as one of its own.
    pub bodies: usize,
    /// Millimeters for STEP files, whose reader converts into them; otherwise a guess from the size.
    pub unit: Unit,
    /// Triangles whose corners fall together, left out. Flat ones with three different corners stay: without them the
    /// surface would be open.
    pub dropped: usize,
    pub turned: usize,
    /// With a single triangle.
    pub open_edges: Vec<[u32; 2]>,
    /// With more than two triangles.
    pub crowded_edges: Vec<[u32; 2]>,
    /// With two triangles that face opposite ways and could not be turned.
    pub twisted_edges: Vec<[u32; 2]>,
}

/// What was changed to mend a surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Repair {
    /// Doubled triangles, and sheets that hang on the surface by one side.
    pub removed: usize,
    /// Points of open edges, joined with one very close by.
    pub joined: usize,
    /// Filled with new triangles.
    pub holes: usize,
    pub hole_area: f64,
    /// Holes too narrow to see.
    pub cracks: usize,
    /// Edges that had more than two triangles and now belong to each piece on its own.
    pub separated: usize,
    /// Pairs of points: the rims of the holes and the separated edges.
    pub places: Vec<[u32; 2]>,
}

/// Named members of a mesh file.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub name: String,
    pub members: Members,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Members {
    Cells(Vec<u32>),
    Triangles(Vec<u32>),
    Nodes(Vec<u32>),
}

/// The mesh of a file and the way back to it from its outer surface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Volume {
    pub mesh: Mesh,
    pub groups: Vec<Group>,
    pub node_of_point: Vec<u32>,
    pub cell_of_triangle: Vec<u32>,
    /// The outer cell side of each triangle, counted from 0: both halves of a quadrilateral have the same.
    pub side_of_triangle: Vec<u32>,
}

pub struct Part {
    pub format: Format,
    pub surface: Surface,
    pub report: Report,
    pub volume: Option<Volume>,
    /// None unless asked for.
    pub repair: Option<Repair>,
    links: surface::Links,
    /// The face of the CAD model behind each triangle. Only from STEP files.
    cad_faces: Option<Vec<u32>>,
}

impl Part {
    /// Joins neighboring triangles whose normals differ by less than `angle` degrees (above 0, at most 180). Open and
    /// crowded edges always separate. Fast enough to follow a slider.
    ///
    /// Only the step from one triangle to the next counts: a cylinder is one face, and so are a plane and a fillet that
    /// runs smoothly into it. The faces of a STEP file are the same at every angle.
    pub fn faces(&self, angle: f64) -> Result<Faces, JobError> {
        match &self.cad_faces {
            Some(faces) => self.links.named(faces),
            None => self.links.faces(angle),
        }
    }
}

enum Stage {
    Stl(stl::Reader),
    Mesh(Format),
    Cells(Format, Box<mesh::Raw>),
    /// The triangles of a STEP file with their faces, still without shared points.
    Step(Welder, Vec<u32>),
    Surface(Format, Surface, usize, Option<Volume>),
    Done,
}

/// The content decides about the format; the name only helps where the content leaves a doubt.
pub struct OpenFile {
    bytes: Vec<u8>,
    stage: Stage,
    fraction: f64,
    cad_faces: Option<Vec<u32>>,
    mends: bool,
    /// For x, y and z the axis of the file that points there, from 0, and whether it does so backward.
    turn: Option<[(usize, bool); 3]>,
    part: Option<Part>,
}

impl OpenFile {
    pub fn new(name: &str, mut bytes: Vec<u8>) -> Result<Self, JobError> {
        // The byte order mark that some editors write.
        if bytes.starts_with(b"\xef\xbb\xbf") {
            bytes.drain(..3);
        }
        if bytes.is_empty() {
            return bad("the file is empty");
        }
        let stage = match recognize(name, &bytes)? {
            Format::Stl => Stage::Stl(stl::Reader::new(&bytes)?),
            format => Stage::Mesh(format),
        };
        Ok(Self {
            bytes,
            stage,
            fraction: 0.0,
            cad_faces: None,
            mends: false,
            turn: None,
            part: None,
        })
    }

    /// Goes on where OpenCascade has read a STEP file: `faces` has the face of the CAD model for each triangle. Points
    /// are in millimeters; those that two faces share may be there twice.
    pub fn from_step(points: &[[f64; 3]], triangles: &[[u32; 3]], faces: Vec<u32>) -> Result<Self, JobError> {
        if faces.len() != triangles.len() {
            return bad("every triangle needs its face");
        }
        if !points.as_flattened().iter().all(|x| x.is_finite()) {
            return bad("a point of the part is not a number");
        }
        let mut welder = Welder::default();
        welder.reserve(triangles.len())?;
        for triangle in triangles {
            let [Some(a), Some(b), Some(c)] = triangle.map(|p| points.get(p as usize)) else {
                return bad("a triangle has a point that does not exist");
            };
            welder.add([*a, *b, *c])?;
        }
        Ok(Self {
            bytes: Vec::new(),
            stage: Stage::Step(welder, faces),
            fraction: 0.5,
            cad_faces: None,
            mends: false,
            turn: None,
            part: None,
        })
    }

    /// Mends the surface where that has a clear answer. The surface of a mesh stays: it belongs to the cells.
    pub fn mend(&mut self) {
        self.mends = true;
    }

    /// Turns the part about the origin once it is read: `axes` says for x, y and z which axis of the file points there,
    /// 1 to 3, negative for its opposite. Neither rounds a coordinate nor changes the number of a triangle, face or cell.
    pub fn turn(&mut self, axes: [f64; 3]) -> Result<(), JobError> {
        let from = axes.map(|axis| (0..3).find(|&d| axis.abs() == (d + 1) as f64));
        let [Some(x), Some(y), Some(z)] = from else {
            return bad("a turn names the axes 1 to 3 of the file");
        };
        let row = |d: usize, axis: f64| std::array::from_fn(|k| if k == d { axis.signum() } else { 0.0 });
        // 0 with an axis named twice, -1 for a mirror image.
        if dot(cross(row(x, axes[0]), row(y, axes[1])), row(z, axes[2])) != 1.0 {
            return bad("a turn needs each axis once and must not mirror the part");
        }
        self.turn = Some([(x, axes[0] < 0.0), (y, axes[1] < 0.0), (z, axes[2] < 0.0)]);
        Ok(())
    }

    pub fn fraction(&self) -> f64 {
        self.fraction
    }

    pub fn take(&mut self) -> Option<Part> {
        self.part.take()
    }
}

fn recognize(name: &str, bytes: &[u8]) -> Result<Format, JobError> {
    let start = bytes.trim_ascii_start();
    let begins = |word: &str| starts_with(start, word);
    if stl::is_binary(bytes) || stl::is_text(bytes) {
        return Ok(Format::Stl);
    }
    if begins("$MeshFormat") {
        return Ok(Format::Msh);
    }
    if begins("# vtk DataFile") {
        return Ok(Format::Vtk);
    }
    if begins("<VTKFile") || begins("<?xml") && find(&start[..start.len().min(4096)], b"<VTKFile", 0).is_some() {
        return Ok(Format::Vtu);
    }
    if begins("ISO-10303-21") {
        return bad("a STEP file needs OpenCascade, which only the module for the browser has");
    }
    if start.starts_with(b"\x89HDF") {
        return bad("files based on HDF5 cannot be read yet; please save the mesh as .vtu or .msh");
    }
    // The other two are text without a mark of their own: Abaqus begins its keywords with *, Nastran its lines with
    // names.
    let ending = name.rsplit('.').next().unwrap_or_default().to_ascii_lowercase();
    if ending != "stl" && !start[..start.len().min(4096)].contains(&0) {
        let mut scan = scan::Scanner::new(start);
        while scan.rest() > 0 {
            let line = scan.line();
            if line.starts_with(b"*") && !line.starts_with(b"**") {
                return Ok(Format::Inp);
            }
            if ["GRID", "BEGIN", "CEND", "SOL ", "CTETRA", "CHEXA", "CPENTA", "CPYRAM"]
                .iter()
                .any(|w| starts_with(line, w))
            {
                return Ok(Format::Bdf);
            }
            // Comments of either format and other cards of Nastran may come first.
            let comment = line.is_empty() || line.starts_with(b"**") || line.starts_with(b"$");
            if !comment && !["bdf", "nas", "dat", "fem"].contains(&ending.as_str()) {
                break;
            }
        }
    }
    if ending == "stl" {
        return bad(stl::damaged(bytes));
    }
    bad("the file is neither an STL nor a mesh file that can be read (.msh, .vtu, .vtk, .inp, .bdf)")
}

impl Job for OpenFile {
    fn step(&mut self, cx: &Context<'_>) -> Result<Status, JobError> {
        cx.check_cancelled()?;
        let bytes = &self.bytes;
        self.stage = match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Stl(mut reader) => {
                if reader.step(&self.bytes)? {
                    self.bytes = Vec::new();
                    let (surface, dropped) = reader.welder.finish(&mut Vec::new(), cx)?;
                    self.fraction = 0.8;
                    Stage::Surface(Format::Stl, surface, dropped, None)
                } else {
                    self.fraction = 0.7 * reader.fraction(&self.bytes);
                    Stage::Stl(reader)
                }
            }
            Stage::Mesh(format) => {
                let raw = match format {
                    Format::Msh => mesh::msh::read(bytes, cx),
                    Format::Vtk => mesh::vtk::read(bytes, cx),
                    Format::Vtu => mesh::vtu::read(bytes, cx),
                    Format::Inp => mesh::inp::read(bytes, cx),
                    _ => mesh::bdf::read(bytes, cx),
                }?;
                self.bytes = Vec::new();
                self.fraction = 0.5;
                Stage::Cells(format, Box::new(raw))
            }
            Stage::Cells(format, raw) => {
                let (surface, volume) = raw.finish(cx)?;
                self.fraction = 0.8;
                Stage::Surface(format, surface, 0, Some(volume))
            }
            Stage::Step(welder, mut faces) => {
                let (mut surface, dropped) = welder.finish(&mut faces, cx)?;
                chords::part(&mut surface, &mut faces, cx)?;
                self.cad_faces = Some(faces);
                self.fraction = 0.8;
                Stage::Surface(Format::Step, surface, dropped, None)
            }
            Stage::Surface(format, mut surface, dropped, mut volume) => {
                let sides = volume.as_ref().map(|v| v.side_of_triangle.as_slice());
                let mut faces = self.cad_faces.take().unwrap_or_default();
                let doubled = if self.mends && volume.is_none() {
                    repair::drop_doubled(&mut surface, &mut faces)?
                } else {
                    None
                };
                let (mut report, mut links) = surface::examine(&mut surface, dropped, sides, cx)?;
                let mut repair = (self.mends && volume.is_none()).then(Repair::default);
                if let Some(doubled) = doubled {
                    repair = Some(repair::repair(&mut surface, &mut faces, doubled, cx)?);
                    let turned = report.turned;
                    (report, links) = surface::examine(&mut surface, dropped, None, cx)?;
                    report.turned += turned;
                }
                if format == Format::Step {
                    report.unit = Unit::Millimeter;
                }
                if let Some(turn) = self.turn {
                    // Adding 0 leaves no -0.
                    let turned = |p: &[f64; 3]| turn.map(|(d, back)| if back { -p[d] + 0.0 } else { p[d] });
                    let mesh = volume.iter_mut().flat_map(|v| &mut v.mesh.points);
                    for point in surface.points.iter_mut().chain(mesh) {
                        *point = turned(point);
                    }
                    (report.min, report.max) = bounds(&surface.points);
                }
                self.part = Some(Part {
                    format,
                    surface,
                    report,
                    volume,
                    repair,
                    links,
                    cad_faces: (format == Format::Step).then_some(faces),
                });
                self.fraction = 1.0;
                Stage::Done
            }
            Stage::Done => return Ok(Status::Done),
        };
        Ok(if matches!(self.stage, Stage::Done) {
            Status::Done
        } else {
            Status::Running
        })
    }
}
