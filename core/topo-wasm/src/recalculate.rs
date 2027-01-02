use crate::arrays::{Float32Array, Float64Array, Uint32Array, float32, float64, uint32};
use crate::geometry::sizes_of;
use crate::optimize::packed;
use crate::part::{PartProblem, surface, swinging_of};
use crate::{Failure, context, step};
use topo_core::job::try_vec;
use topo_geom::place::{Effect, Held};
use topo_geom::recalculate::{Recalculated, Recalculation, by_load, first_size, near_sharp};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct RecalculationJob {
    id: u32,
    job: Recalculation,
    held: Option<(Held, f64)>,
}

#[wasm_bindgen]
pub struct RecalculatedResult(pub(crate) Recalculated, Option<Vec<bool>>);

#[wasm_bindgen]
impl RecalculationJob {
    /// `points` and `triangles` are the surface of the result. Takes the part it was cut with and its conditions out of
    /// `problem`, whose grid is that of the density. The result says which of its points are at most `reach` away from a
    /// support or load. `once`: without a second mesh to compare with.
    #[wasm_bindgen(constructor)]
    pub fn new(
        id: u32,
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
        problem: &mut PartProblem,
        size: f64,
        reach: Option<f64>,
        once: bool,
    ) -> Result<Self, Failure> {
        let part = problem.take()?;
        let result = surface(points, triangles)?;
        let held = match reach {
            Some(reach) => Some((Held::new(&part.surface, &part.conditions, &context(id))?, reach)),
            None => None,
        };
        let job = Recalculation::of_loads(
            result,
            &part.surface,
            part.material,
            by_load(&part.conditions, &part.together),
            size,
            part.grid,
            &context(id),
        )?;
        let job = if once { job.once() } else { job };
        Ok(Self { id, job, held })
    }

    /// Gives up early if no mesh fits.
    pub fn in_search(self) -> RecalculationJob {
        Self {
            job: self.job.in_search(),
            ..self
        }
    }

    /// For a part that is no result of an optimization: looks for a size of cells longer.
    pub fn finished(self) -> RecalculationJob {
        Self {
            job: self.job.finished(),
            ..self
        }
    }

    /// Finds the lowest natural frequency too. `masses`: mass, x, y and z of each, for which `pulls` has a total force of 1 along x on its faces
    pub fn swinging(self, density: f64, masses: &[f64], pulls: &mut PartProblem) -> Result<RecalculationJob, Failure> {
        let swinging = swinging_of(density, masses, pulls)?;
        swinging.check()?;
        Ok(Self {
            job: self.job.swinging(swinging),
            ..self
        })
    }

    pub fn step(&mut self) -> Result<bool, Failure> {
        step(&mut self.job, self.id)
    }

    pub fn fraction(&self) -> f64 {
        self.job.fraction()
    }

    pub fn take(&mut self) -> Result<Option<RecalculatedResult>, Failure> {
        let Some(result) = self.job.take() else {
            return Ok(None);
        };
        let near = |(held, reach): &(Held, f64)| held.near(&result.surface.points, *reach, &context(self.id));
        let near = self.held.as_ref().map(near).transpose()?;
        Ok(Some(RecalculatedResult(result, near)))
    }
}

#[wasm_bindgen]
impl RecalculatedResult {
    pub fn points(&self) -> Result<Float64Array, Failure> {
        float64(self.0.surface.points.as_flattened())
    }

    pub fn triangles(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.surface.triangles.as_flattened())
    }

    pub fn stress(&self) -> Result<Float32Array, Failure> {
        single(&self.0.stress)
    }

    /// 1 for a point close to a support or load
    pub fn near(&self) -> Option<Vec<u8>> {
        let near = self.1.as_ref()?;
        Some(near.iter().map(|near| u8::from(*near)).collect())
    }

    /// Of the loads, how far the place moves that moves farthest
    pub fn farthest(&self) -> f64 {
        self.0.farthest
    }

    /// With `swinging`
    pub fn frequency(&self) -> Option<f64> {
        self.0.frequency
    }

    pub fn displacement(&self) -> Result<Float32Array, Failure> {
        single(self.0.displacement.as_flattened())
    }

    pub fn mesh_points(&self) -> Result<Float64Array, Failure> {
        float64(self.0.volume.mesh.points.as_flattened())
    }

    pub fn mesh_cell_sizes(&self) -> Result<Uint32Array, Failure> {
        sizes_of(&self.0.volume.mesh)
    }

    pub fn mesh_nodes(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.0.volume.mesh.nodes)
    }

    pub fn node_of_point(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.0.volume.node_of_point)
    }

    pub fn cell_of_triangle(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.0.volume.cell_of_triangle)
    }

    pub fn stress_at_nodes(&self) -> Result<Float32Array, Failure> {
        single(&self.0.stress_at_nodes)
    }

    pub fn moved_at_nodes(&self) -> Result<Float32Array, Failure> {
        single(&self.0.moved_at_nodes)
    }

    pub fn in_grid(&self) -> Result<Float32Array, Failure> {
        float32(&self.0.in_grid)
    }

    pub fn moved_in_grid(&self) -> Result<Float32Array, Failure> {
        float32(self.0.moved_in_grid.as_flattened())
    }

    pub fn size(&self) -> f64 {
        self.0.values.size
    }

    pub fn cells(&self) -> usize {
        self.0.values.cells
    }

    /// As in `SolidPart`.
    pub fn effects(&self) -> Result<Float64Array, Failure> {
        all(&self.0.values.effects)
    }

    /// Without larger cells the functions below return nothing.
    pub fn larger_stress(&self) -> Result<Option<Float32Array>, Failure> {
        self.0.larger.as_ref().map(|(stress, _)| single(stress)).transpose()
    }

    pub fn larger_size(&self) -> Option<f64> {
        self.0.larger.as_ref().map(|(_, values)| values.size)
    }

    pub fn larger_cells(&self) -> Option<usize> {
        self.0.larger.as_ref().map(|(_, values)| values.cells)
    }

    pub fn larger_effects(&self) -> Result<Option<Float64Array>, Failure> {
        let larger = self.0.larger.as_ref();
        larger.map(|(_, values)| all(&values.effects)).transpose()
    }
}

/// The size of cells to begin with for a part that is no result of an optimization
#[wasm_bindgen]
pub fn first_cell_size(points: &js_sys::Float64Array, triangles: &js_sys::Uint32Array) -> Result<f64, Failure> {
    Ok(first_size(&surface(points, triangles)?)?)
}

/// 1 for each of the `places` at most `reach` away from a sharp inner edge of the part
#[wasm_bindgen]
pub fn places_near_sharp(
    id: u32,
    points: &js_sys::Float64Array,
    triangles: &js_sys::Uint32Array,
    places: &[f64],
    reach: f64,
) -> Result<Vec<u8>, Failure> {
    let near = near_sharp(&surface(points, triangles)?, places.as_chunks().0, reach, &context(id))?;
    Ok(near.into_iter().map(u8::from).collect())
}

fn single(values: &[f64]) -> Result<Float32Array, Failure> {
    let mut copy = try_vec(0.0, values.len())?;
    copy.iter_mut().zip(values).for_each(|(to, x)| *to = *x as f32);
    float32(&copy)
}

fn all(effects: &[Effect]) -> Result<Float64Array, Failure> {
    let packed: Vec<_> = effects.iter().map(|e| packed(*e)).collect();
    float64(packed.as_flattened())
}
