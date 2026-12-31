//! `topo_geom` as a job that reads a file and a part that stays open. Arrays come out as copies.

use crate::arrays::{Float64Array, Uint32Array, float64, uint32};
use crate::part::{GridPlan, numbers, surface};
use crate::{Failure, bad, context, step};
use js_sys::Uint8Array;
use topo_core::discretization::Mesh;
use topo_core::job::try_vec;
use topo_geom::place::{mesh_size, sampling_grid, sampling_layer};
use topo_geom::{Faces, Fitted, Format, OpenFile, Part, Repair, Unit, Volume, body_fitted, flat_fitted};
use wasm_bindgen::prelude::*;

/// The number of nodes of each cell, which says what it is.
pub fn sizes_of(mesh: &Mesh) -> Result<Uint32Array, Failure> {
    let mut sizes = try_vec(0, mesh.kinds.len())?;
    for (size, kind) in sizes.iter_mut().zip(&mesh.kinds) {
        *size = kind.nodes() as u32;
    }
    uint32(&sizes)
}

#[wasm_bindgen]
pub struct OpenFileJob {
    id: u32,
    job: OpenFile,
}

#[wasm_bindgen]
impl OpenFileJob {
    /// Copies the bytes itself: as a `Vec<u8>` a file too large for the memory would end the instance instead of being
    /// refused.
    #[wasm_bindgen(constructor)]
    pub fn new(id: u32, name: &str, bytes: &Uint8Array) -> Result<Self, Failure> {
        let mut copy = try_vec(0, bytes.length() as usize)?;
        bytes.copy_to(&mut copy);
        let job = OpenFile::new(name, copy)?;
        Ok(Self { id, job })
    }

    /// Goes on where OpenCascade has read a STEP file: three coordinates per point, three points and one face of the
    /// CAD model per triangle.
    pub fn from_step(
        id: u32,
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
        faces: &js_sys::Uint32Array,
    ) -> Result<Self, Failure> {
        let surface = surface(points, triangles)?;
        let job = OpenFile::from_step(&surface.points, &surface.triangles, numbers(faces)?)?;
        Ok(Self { id, job })
    }

    /// Comes before the first step, as `turn` does.
    pub fn mend(&mut self) {
        self.job.mend();
    }

    /// As in `OpenFileSpec`.
    pub fn turn(&mut self, x: f64, y: f64, z: f64) -> Result<(), Failure> {
        Ok(self.job.turn([x, y, z])?)
    }

    pub fn step(&mut self) -> Result<bool, Failure> {
        step(&mut self.job, self.id)
    }

    pub fn fraction(&self) -> f64 {
        self.job.fraction()
    }

    pub fn take(&mut self) -> Option<OpenPart> {
        self.job.take().map(OpenPart)
    }
}

#[wasm_bindgen]
pub struct OpenPart(Part);

#[wasm_bindgen]
pub struct PartFaces(Faces);

#[wasm_bindgen]
pub struct PartRepair(Repair);

/// A mesh made for a part, as a part of its own.
#[wasm_bindgen]
pub struct FittedPart(Fitted);

#[wasm_bindgen]
impl OpenPart {
    /// The usual ending of such files, without the dot.
    pub fn format(&self) -> String {
        match self.0.format {
            Format::Stl => "stl",
            Format::Msh => "msh",
            Format::Vtu => "vtu",
            Format::Vtk => "vtk",
            Format::Inp => "inp",
            Format::Bdf => "bdf",
            Format::Step => "step",
        }
        .into()
    }

    pub fn points(&self) -> Result<Float64Array, Failure> {
        float64(self.0.surface.points.as_flattened())
    }

    pub fn triangles(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.surface.triangles.as_flattened())
    }

    pub fn faces(&self, angle: f64) -> Result<PartFaces, Failure> {
        Ok(PartFaces(self.0.faces(angle)?))
    }

    /// One step of the job `id`. `chosen` is as in `PartProblem::keep_symmetric`, `coarse_start` is whether the run is to
    /// have `coarse_iterations`.
    pub fn plan(&self, id: u32, cell: f64, chosen: &[u8], coarse_start: bool) -> Result<GridPlan, Failure> {
        GridPlan::new(&self.0.surface, cell, chosen, coarse_start, id)
    }

    /// As `plan`, with a single layer of cells for a plane problem.
    pub fn plan_layer(&self, id: u32, cell: f64, chosen: &[u8]) -> Result<GridPlan, Failure> {
        GridPlan::of_layer(&self.0.surface, cell, chosen, id)
    }

    /// One step of the job `id`. `angle` is as in `faces`, `layer` as in `FitMeshSpec`.
    pub fn body_fitted(&self, id: u32, cell: f64, angle: f64, layer: bool) -> Result<FittedPart, Failure> {
        let fit = if layer { flat_fitted } else { body_fitted };
        Ok(FittedPart(fit(&self.0, angle, cell, &context(id))?))
    }

    /// The smallest x, y and z, then the largest.
    pub fn bounds(&self) -> Vec<f64> {
        [self.0.report.min, self.0.report.max].concat()
    }

    pub fn area(&self) -> f64 {
        self.0.report.area
    }

    pub fn volume(&self) -> Option<f64> {
        self.0.report.volume
    }

    pub fn bodies(&self) -> usize {
        self.0.report.bodies
    }

    pub fn unit(&self) -> String {
        match self.0.report.unit {
            Unit::Millimeter => "mm",
            Unit::Centimeter => "cm",
            Unit::Meter => "m",
            Unit::Inch => "in",
        }
        .into()
    }

    pub fn dropped(&self) -> usize {
        self.0.report.dropped
    }

    pub fn turned(&self) -> usize {
        self.0.report.turned
    }

    /// Two points per edge, here and below.
    pub fn open_edges(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.report.open_edges.as_flattened())
    }

    pub fn crowded_edges(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.report.crowded_edges.as_flattened())
    }

    pub fn twisted_edges(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.report.twisted_edges.as_flattened())
    }

    pub fn repair(&self) -> Option<PartRepair> {
        self.0.repair.clone().map(PartRepair)
    }

    /// Without a mesh the functions below refuse.
    pub fn has_mesh(&self) -> bool {
        self.0.volume.is_some()
    }

    pub fn mesh_points(&self) -> Result<Float64Array, Failure> {
        float64(self.own_mesh()?.mesh.points.as_flattened())
    }

    pub fn mesh_cell_sizes(&self) -> Result<Uint32Array, Failure> {
        sizes_of(&self.own_mesh()?.mesh)
    }

    pub fn mesh_nodes(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.own_mesh()?.mesh.nodes)
    }

    pub fn node_of_point(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.own_mesh()?.node_of_point)
    }

    pub fn cell_of_triangle(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.own_mesh()?.cell_of_triangle)
    }

    /// Nodes that a cell uses. A file may have others.
    pub fn mesh_used_nodes(&self) -> Result<usize, Failure> {
        Ok(mesh_size(&self.own_mesh()?.mesh)?.0)
    }

    /// Of all cells, also where the surface touches itself and has none.
    pub fn mesh_volume(&self) -> Result<f64, Failure> {
        Ok(mesh_size(&self.own_mesh()?.mesh)?.1)
    }

    pub fn mesh_memory(&self) -> Result<f64, Failure> {
        Ok(topo_core::mesh::memory(&self.own_mesh()?.mesh) as f64)
    }

    /// The grid that shows a density of the mesh in `around`: this part itself, or the one that the mesh was made for.
    pub fn mesh_grid(&self, around: &OpenPart, layer: bool) -> Result<GridPlan, Failure> {
        let volume = self.own_mesh()?;
        let sampling = if layer { sampling_layer } else { sampling_grid };
        let grid = sampling(&around.0.surface, volume)?;
        Ok(GridPlan::of_mesh(grid, volume.mesh.kinds.len()))
    }
}

impl OpenPart {
    fn own_mesh(&self) -> Result<&Volume, Failure> {
        self.0.volume.as_ref().ok_or_else(|| bad("the file has no mesh"))
    }
}

#[wasm_bindgen]
impl FittedPart {
    pub fn lies_on(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.0.lies_on)
    }

    pub fn worst(&self) -> f64 {
        self.0.worst
    }

    pub fn left_out(&self) -> f64 {
        self.0.left_out
    }

    /// Comes last.
    pub fn take(self) -> OpenPart {
        OpenPart(self.0.part)
    }
}

#[wasm_bindgen]
impl PartRepair {
    pub fn removed(&self) -> usize {
        self.0.removed
    }

    pub fn joined(&self) -> usize {
        self.0.joined
    }

    pub fn holes(&self) -> usize {
        self.0.holes
    }

    pub fn hole_area(&self) -> f64 {
        self.0.hole_area
    }

    pub fn cracks(&self) -> usize {
        self.0.cracks
    }

    pub fn separated(&self) -> usize {
        self.0.separated
    }

    pub fn places(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.places.as_flattened())
    }
}

#[wasm_bindgen]
impl PartFaces {
    pub fn of_triangle(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.of_triangle.as_slice())
    }

    pub fn areas(&self) -> Result<Float64Array, Failure> {
        float64(self.0.areas.as_slice())
    }

    pub fn edges(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.edges.as_flattened())
    }
}
