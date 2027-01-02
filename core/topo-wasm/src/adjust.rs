//! Moves the surface of a result until the strictest limit just holds.

use crate::arrays::{Float32Array, float32};
use crate::part::{IsoSurface, PartProblem, surface};
use crate::recalculate::RecalculatedResult;
use crate::{Failure, bad, context};
use topo_core::job::try_vec;
use topo_geom::place::Body;
use topo_geom::shift::{Adjustment, Limit, Limits, Shape, Tried};
use wasm_bindgen::prelude::*;

/// For as long as it takes: the surface, cut with the part and calculated, and what that teaches.
#[wasm_bindgen]
pub struct SurfaceAdjustment {
    id: u32,
    job: Adjustment,
}

#[wasm_bindgen]
pub struct LearnedFromShift {
    pub is_best: bool,
    pub is_enough: bool,
}

/// What a round has found
#[wasm_bindgen]
pub struct TriedShift(Tried);

#[wasm_bindgen]
impl TriedShift {
    pub fn shift(&self) -> f64 {
        self.0.shift
    }

    pub fn volume(&self) -> f64 {
        self.0.volume
    }

    pub fn stress(&self) -> f64 {
        self.0.stress
    }

    pub fn displacement(&self) -> f64 {
        self.0.displacement
    }

    pub fn frequency(&self) -> Option<f64> {
        self.0.frequency
    }

    pub fn holds(&self) -> bool {
        self.0.holds()
    }

    /// 0 for the stress, 1 for the displacement, 2 for the frequency
    pub fn strictest(&self) -> u32 {
        match self.0.strictest {
            Limit::Stress => 0,
            Limit::Displacement => 1,
            Limit::Frequency => 2,
        }
    }
}

#[wasm_bindgen]
impl SurfaceAdjustment {
    /// One step that the job `id` can cancel. `points` and `triangles` are the surface of the result, cut with the part, which is taken out of
    /// `problem` with its conditions. `pockets`: from, to and radius of each. `cell`: edge of the cells of the optimization
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
        problem: &mut PartProblem,
        pockets: &[f64],
        cell: f64,
        volume: f64,
        beside: f64,
        thickness: f64,
        stress: Option<f64>,
        displacement: Option<f64>,
        frequency: Option<f64>,
    ) -> Result<Self, Failure> {
        let part = problem.take()?;
        let (pockets, rest) = pockets.as_chunks::<7>();
        if !rest.is_empty() {
            return Err(bad("each pocket needs two places and a radius"));
        }
        let pockets = pockets.iter().map(|[a, b, c, d, e, f, radius]| Body::Cylinder {
            from: [*a, *b, *c],
            to: [*d, *e, *f],
            radius: *radius,
        });
        let pockets: Vec<Body> = pockets.collect();
        let shape = Shape {
            surface: &surface(points, triangles)?,
            part: &part.surface,
            conditions: &part.conditions,
            together: &part.together,
            pockets: &pockets,
            cell,
        };
        let limits = Limits {
            thickness,
            stress,
            displacement,
            frequency,
        };
        let job = Adjustment::new(&shape, limits, volume, beside, &context(id))?;
        Ok(Self { id, job })
    }

    /// Of the cells to calculate the part with
    pub fn size(&self) -> f64 {
        self.job.size()
    }

    /// Edge of the cells that the surface is made on
    pub fn fineness(&self) -> f64 {
        self.job.fineness()
    }

    /// Of this round, not cut with the part yet; none for that of the result as it is
    pub fn surface(&self) -> Result<Option<IsoSurface>, Failure> {
        Ok(self.job.surface(&context(self.id))?.map(IsoSurface))
    }

    pub fn learn(&mut self, volume: f64, values: &RecalculatedResult) -> Result<LearnedFromShift, Failure> {
        let learned = self.job.learn(volume, &values.0, &context(self.id))?;
        Ok(LearnedFromShift {
            is_best: learned.is_best,
            is_enough: learned.is_enough,
        })
    }

    /// Whether a shape without a mesh may be given up early
    pub fn can_go_back(&self) -> bool {
        self.job.can_go_back()
    }

    /// In the place of `learn` if the part came apart; false if another shift is not worth its time.
    pub fn learn_apart(&mut self) -> bool {
        self.job.learn_apart()
    }

    /// In the place of `learn` if no mesh fits the part; false if another shift is not worth its time.
    pub fn vary(&mut self) -> bool {
        self.job.vary()
    }

    /// The result as it was
    pub fn first(&self) -> Option<TriedShift> {
        self.job.tried().first().copied().map(TriedShift)
    }

    pub fn best(&self) -> Option<TriedShift> {
        self.job.best().copied().map(TriedShift)
    }

    /// For points of the best part, x, y and z of each: from where they have come, to where they are
    pub fn ways(&self, points: &js_sys::Float64Array) -> Result<Float32Array, Failure> {
        let mut places = try_vec([0.0; 3], points.length() as usize / 3)?;
        if points.length() as usize != 3 * places.len() {
            return Err(bad("each point needs three values"));
        }
        points.copy_to(places.as_flattened_mut());
        let ways = self.job.ways(&places, &context(self.id))?;
        let mut single = try_vec(0.0, 3 * ways.len())?;
        single
            .iter_mut()
            .zip(ways.as_flattened())
            .for_each(|(to, x)| *to = *x as f32);
        float32(&single)
    }

    pub fn rounds(&self) -> usize {
        self.job.tried().len()
    }

    pub fn has_reserve(&self) -> bool {
        self.job.has_reserve()
    }
}
