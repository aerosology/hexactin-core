//! The struts of a result, and the part that is made of them.

use crate::arrays::{Float64Array, Uint8Array, Uint32Array, float64, uint8, uint32};
use crate::part::{IsoSurface, PartProblem, copied, numbers, surface};
use crate::{Failure, bad, context, step};
use topo_core::job::try_vec;
use topo_geom::Surface;
use topo_geom::struts::{Bar, Design, Form, Layout, Part, Strut, Struts, Wanted, read, smooth, whole, with_bars};
use wasm_bindgen::prelude::*;

/// All struts of the part, in its place
#[wasm_bindgen]
pub struct StrutLayout {
    joints: Vec<[f64; 3]>,
    bars: Vec<[u32; 2]>,
    diameters: Vec<f64>,
    added: Vec<u8>,
    images: Vec<u32>,
}

impl StrutLayout {
    fn new(struts: &Struts, share: &Layout) -> Self {
        let all = whole(share, struts.case.planes);
        let middle = struts.middle;
        let place = |p: &[f64; 3]| [0, 1, 2].map(|d| p[d] + middle[d]);
        Self {
            joints: all.layout.joints.iter().map(place).collect(),
            bars: all.layout.bars.iter().map(|bar| bar.map(|j| j as u32)).collect(),
            diameters: all.layout.diameters,
            added: all.layout.added.into_iter().map(u8::from).collect(),
            images: all.from.into_iter().map(|n| n as u32).collect(),
        }
    }
}

#[wasm_bindgen]
impl StrutLayout {
    pub fn joints(&self) -> Result<Float64Array, Failure> {
        float64(self.joints.as_flattened())
    }

    pub fn ends(&self) -> Result<Uint32Array, Failure> {
        uint32(self.bars.as_flattened())
    }

    pub fn diameters(&self) -> Result<Float64Array, Failure> {
        float64(&self.diameters)
    }

    pub fn added(&self) -> Result<Uint8Array, Failure> {
        uint8(&self.added)
    }

    /// The same number for struts that are images of each other
    pub fn images(&self) -> Result<Uint32Array, Failure> {
        uint32(&self.images)
    }
}

#[wasm_bindgen]
pub struct ReadStruts(Struts);

#[wasm_bindgen]
impl ReadStruts {
    /// One step that the job `id` can cancel. Takes the part with its conditions out of `problem`, whose grid is that of the density.
    /// `least`: the least thickness that struts will have
    #[wasm_bindgen(constructor)]
    pub fn new(
        id: u32,
        problem: &mut PartProblem,
        density: &js_sys::Float32Array,
        level: f64,
        least: f64,
    ) -> Result<Self, Failure> {
        let part = problem.take()?;
        let part = Part {
            surface: &part.surface,
            conditions: &part.conditions,
            together: &part.together,
            grid: &part.grid,
            density: &copied(density)?,
            level,
            plate: least,
            material: part.material,
        };
        Ok(Self(read(&part, &context(id))?))
    }

    pub fn layout(&self) -> StrutLayout {
        StrutLayout::new(&self.0, &self.0.layout)
    }

    pub fn covered(&self) -> f64 {
        self.0.quality.covered
    }

    pub fn slender(&self) -> f64 {
        self.0.quality.slender
    }

    pub fn across(&self) -> f64 {
        self.0.quality.across
    }

    pub fn is_good(&self) -> bool {
        self.0.quality.is_good()
    }

    /// Takes these struts instead, as in `StrutLayout`.
    pub fn with(
        self,
        joints: &[f64],
        ends: &js_sys::Uint32Array,
        diameters: &[f64],
        added: &[u8],
    ) -> Result<ReadStruts, Failure> {
        let (joints, rest) = joints.as_chunks::<3>();
        let ends = numbers(ends)?;
        let (bars, odd) = ends.as_chunks::<2>();
        if !rest.is_empty() || !odd.is_empty() || bars.len() != diameters.len() || bars.len() != added.len() {
            return Err(bad(
                "each joint needs three values, each strut two joints, a thickness and whether it was added",
            ));
        }
        let layout = Layout {
            joints: joints.to_vec(),
            pads: vec![],
            bars: bars.iter().map(|bar| bar.map(|j| j as usize)).collect(),
            diameters: diameters.to_vec(),
            added: added.iter().map(|a| *a != 0).collect(),
        };
        Ok(Self(self.0.with(layout)?))
    }

    pub fn design(self, id: u32, least: f64, stress: f64, buckling: f64, search: bool) -> Result<DesignJob, Failure> {
        let wanted = Wanted {
            least,
            stress,
            buckling,
            search,
        };
        Ok(DesignJob {
            id,
            job: Design::new(self.0, wanted)?,
        })
    }
}

/// Step it until it is done. Then, for as long as it takes: the solid, cut with the part and calculated, and what that teaches.
#[wasm_bindgen]
pub struct DesignJob {
    id: u32,
    job: Design,
}

#[wasm_bindgen]
pub struct LearnedFromPart {
    pub stress: f64,
    pub holds: bool,
    pub is_best: bool,
    pub is_enough: bool,
}

#[wasm_bindgen]
impl DesignJob {
    pub fn step(&mut self) -> Result<bool, Failure> {
        step(&mut self.job, self.id)
    }

    /// Ends the search with the next step.
    pub fn stop(&mut self) {
        self.job.stop();
    }

    pub fn fraction(&self) -> f64 {
        self.job.fraction()
    }

    pub fn layout(&self) -> StrutLayout {
        StrutLayout::new(&self.job.struts, self.job.layout())
    }

    /// How many times a load may grow before the struts buckle; 0 before any are sized.
    pub fn buckling(&self) -> f64 {
        self.job.found().map_or(0.0, |found| found.buckling)
    }

    pub fn is_stable(&self) -> bool {
        self.job.found().is_some_and(|found| found.stable)
    }

    pub fn is_inside(&self) -> bool {
        self.job.found().is_some_and(|found| found.inside)
    }

    pub fn thinnest(&self) -> f64 {
        self.job.thinnest()
    }

    pub fn cell(&self) -> f64 {
        self.job.cell()
    }

    pub fn solid(&self) -> Result<IsoSurface, Failure> {
        Ok(IsoSurface(self.job.solid(&context(self.id))?))
    }

    /// What `solid` is made of, for [`smooth_struts`]. None if a zone has no exact faces
    pub fn shape(&self) -> Result<Option<Float64Array>, Failure> {
        self.job.form().map(|form| float64(&form.numbers())).transpose()
    }

    /// In the place of `learn` if no mesh fits the part; false if another one is not worth its time.
    pub fn vary(&mut self) -> bool {
        self.job.vary()
    }

    /// `volume` of the part, size of the cells it was calculated with, and the stress at points of it
    pub fn learn(
        &mut self,
        volume: f64,
        cell: f64,
        points: &js_sys::Float64Array,
        stress: &js_sys::Float32Array,
    ) -> Result<LearnedFromPart, Failure> {
        let mut places = try_vec([0.0; 3], points.length() as usize / 3)?;
        if points.length() != 3 * stress.length() {
            return Err(bad("the stress needs one value for each point"));
        }
        points.copy_to(places.as_flattened_mut());
        let stress: Vec<f64> = copied(stress)?.into_iter().map(f64::from).collect();
        let learned = self.job.learn(volume, cell, &places, &stress, &context(self.id))?;
        Ok(LearnedFromPart {
            stress: learned.stress,
            holds: learned.holds,
            is_best: learned.is_best,
            is_enough: learned.is_enough,
        })
    }
}

/// A part made of struts with few triangles, those of its straight round bars at the end
#[wasm_bindgen]
pub struct StrutFaces(Surface, Vec<Bar>);

#[wasm_bindgen]
impl StrutFaces {
    /// One step that the job `id` can cancel. `points` and `triangles` are the surface that a `DesignJob` made, the struts as in `StrutLayout`.
    #[wasm_bindgen(constructor)]
    pub fn new(
        id: u32,
        points: &js_sys::Float64Array,
        triangles: &js_sys::Uint32Array,
        joints: &[f64],
        ends: &js_sys::Uint32Array,
        diameters: &[f64],
        deviation: f64,
    ) -> Result<Self, Failure> {
        let joint = |n: u32| joints.as_chunks::<3>().0.get(n as usize).copied();
        let ends = numbers(ends)?;
        let bars = ends.as_chunks::<2>().0.iter().zip(diameters);
        let struts = bars.map(|([a, b], diameter)| {
            Some(Strut {
                ends: [joint(*a)?, joint(*b)?],
                diameter: *diameter,
            })
        });
        let struts: Option<Vec<Strut>> = struts.collect();
        let struts = struts.ok_or_else(|| bad("a strut ends at a joint that is not there"))?;
        let (surface, bars) = with_bars(&surface(points, triangles)?, &struts, deviation, &context(id))?;
        Ok(Self(surface, bars))
    }

    pub fn points(&self) -> Result<Float64Array, Failure> {
        float64(self.0.points.as_flattened())
    }

    pub fn triangles(&self) -> Result<Uint32Array, Failure> {
        uint32(self.0.triangles.as_flattened())
    }

    /// Of each bar its first triangle and the number of its sides, which have two triangles each
    pub fn bars(&self) -> Result<Uint32Array, Failure> {
        let bars: Vec<u32> = self.1.iter().flat_map(|bar| [bar.first_triangle, bar.sides]).collect();
        uint32(&bars)
    }
}

/// One step that the job `id` can cancel. A part with smooth faces from the `shape` of a [`DesignJob`], as `module/src/strut-shape.ts` reads it. None if
/// such faces do not fit it, or if the shape is one of a later version
#[wasm_bindgen]
pub fn smooth_struts(id: u32, shape: &[f64]) -> Result<Option<Float64Array>, Failure> {
    let Some(form) = Form::of_numbers(shape) else {
        return Ok(None);
    };
    smooth(&form, &context(id))?
        .map(|of| float64(&of.numbers()))
        .transpose()
}
