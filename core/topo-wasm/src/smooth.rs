//! A result as few curved faces.

use crate::arrays::{Float64Array, Uint8Array, Uint32Array, float64, uint8, uint32};
use crate::part::{bodies, surface};
use crate::{Failure, context};
use topo_geom::shift::Shape;
use topo_geom::smooth::{Skin, smooth};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct SmoothFaces(Skin);

#[wasm_bindgen]
impl SmoothFaces {
    /// One step that the job `id` can cancel. `points` and `triangles` are the surface of the result, cut with the part and without loose bodies,
    /// those of `uncut` as it was before. `pockets`: from, to and radius of each. `cell`: edge of the cells of the optimization
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
        uncut_points: &js_sys::Float64Array,
        uncut_triangles: &js_sys::Uint32Array,
        part_points: &js_sys::Float64Array,
        part_triangles: &js_sys::Uint32Array,
        pockets: &[f64],
        cell: f64,
        deviation: f64,
    ) -> Result<Self, Failure> {
        let shape = Shape {
            surface: &surface(points, triangles)?,
            part: &surface(part_points, part_triangles)?,
            conditions: &[],
            together: &[],
            pockets: &bodies(pockets)?,
            cell,
        };
        let uncut = surface(uncut_points, uncut_triangles)?;
        Ok(Self(smooth(&shape, &uncut, deviation, &context(id))?))
    }

    /// 16 of each face
    pub fn poles(&self) -> Result<Float64Array, Failure> {
        float64(self.0.poles.as_flattened())
    }

    /// 4 of each edge
    pub fn edges(&self) -> Result<Float64Array, Failure> {
        float64(self.0.edges.as_flattened())
    }

    /// 4 of each face, whose bits are those of numbers with a sign
    pub fn sides(&self) -> Result<Uint32Array, Failure> {
        let sides: Vec<u32> = self
            .0
            .sides
            .as_flattened()
            .iter()
            .map(|side| side.cast_unsigned())
            .collect();
        uint32(&sides)
    }

    /// 1 for faces of a hollow
    pub fn hollow(&self) -> Result<Uint8Array, Failure> {
        let hollow: Vec<u8> = self.0.hollow.iter().map(|is| u8::from(*is)).collect();
        uint8(&hollow)
    }

    pub fn more(&self) -> f64 {
        self.0.more
    }

    pub fn farthest(&self) -> f64 {
        self.0.farthest
    }
}
