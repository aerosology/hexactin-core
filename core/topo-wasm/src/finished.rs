//! Jobs that examine a finished part.

use crate::arrays::{Float32Array, float32};
use crate::graphics::Graphics;
use crate::part::{PartProblem, copied};
use crate::{Failure, context};
use js_sys::Function;
use topo_core::job::{JobError, try_collect};
use topo_geom::finished::{FindBuckling, FinishedPart, Found};
use wasm_bindgen::prelude::*;

enum Stage<S> {
    /// The card waits for the solver.
    Part(Box<FinishedPart>, Option<Graphics>),
    Searching(Box<S>),
    /// A step to the next stage ended with an error.
    Failed,
}

fn finished(
    problem: &mut PartProblem,
    density: &js_sys::Float32Array,
    level: f64,
    load: usize,
) -> Result<Box<FinishedPart>, Failure> {
    let density = copied(density)?;
    Ok(Box::new(FinishedPart {
        part: problem.take()?,
        load,
        density: try_collect(density.into_iter().map(f64::from))?,
        level,
    }))
}

#[wasm_bindgen]
pub struct FindBucklingJob {
    id: u32,
    stage: Stage<FindBuckling>,
    found: Option<Found>,
}

#[wasm_bindgen]
impl FindBucklingJob {
    /// Takes the part out of `problem`. `density`: of each node of its grid
    #[wasm_bindgen(constructor)]
    pub fn new(
        id: u32,
        problem: &mut PartProblem,
        density: &js_sys::Float32Array,
        level: f64,
        load: usize,
    ) -> Result<Self, Failure> {
        Ok(Self {
            id,
            stage: Stage::Part(finished(problem, density, level, load)?, None),
            found: None,
        })
    }

    /// As in `OptimizationJob`
    pub fn accelerate(&mut self, set: Function, solve: Function) {
        if let Stage::Part(_, graphics) = &mut self.stage {
            *graphics = Some(Graphics { set, solve });
        }
    }

    pub fn step(&mut self) -> Result<bool, Failure> {
        let cx = &context(self.id);
        match std::mem::replace(&mut self.stage, Stage::Failed) {
            Stage::Part(part, graphics) => {
                let graphics = graphics.map(|graphics| Box::new(graphics) as Box<_>);
                self.stage = Stage::Searching(Box::new(part.buckling(graphics, cx)?));
            }
            Stage::Searching(mut search) => {
                self.found = search.step(cx)?;
                self.stage = Stage::Searching(search);
            }
            Stage::Failed => return Err(Failure(JobError::BadInput("this job has failed before".into()))),
        }
        Ok(self.found.is_some())
    }

    pub fn fraction(&self) -> f64 {
        match &self.stage {
            Stage::Searching(search) => search.fraction(),
            _ => 0.0,
        }
    }

    /// Of the shapes found, the smallest first
    pub fn factors(&self) -> Vec<f64> {
        let found = self.found.iter().flat_map(|found| &found.bucklings);
        found.map(|one| one.factor).collect()
    }

    pub fn at_most(&self) -> Option<f64> {
        self.found.as_ref()?.at_most
    }

    pub fn thickness(&self, number: usize) -> Option<f64> {
        self.found.as_ref()?.bucklings.get(number)?.thickness
    }

    /// Three values for each node of the grid
    pub fn shape(&self, number: usize) -> Result<Float32Array, Failure> {
        let found = self.found.iter().flat_map(|found| &found.bucklings);
        float32(found.skip(number).next().map_or(&[], |one| one.shape.as_flattened()))
    }

    /// One value for each node of the grid
    pub fn strain(&self, number: usize) -> Result<Float32Array, Failure> {
        let found = self.found.iter().flat_map(|found| &found.bucklings);
        float32(found.skip(number).next().map_or(&[], |one| &one.strain))
    }
}
