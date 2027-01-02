//! Jobs that examine a finished part.

use crate::arrays::{Float32Array, float32};
use crate::graphics::Graphics;
use crate::part::{PartProblem, copied, swinging_of};
use crate::{Failure, context};
use js_sys::Function;
use topo_core::accelerator::Accelerator;
use topo_core::finished::buckling::Buckling;
use topo_core::finished::vibrations::Vibrations;
use topo_core::job::{Context, JobError, try_collect};
use topo_geom::finished::{Bucklings, Find, FinishedPart, Vibration};
use wasm_bindgen::prelude::*;

type Card = Option<Box<dyn Accelerator>>;

enum Stage<S> {
    /// The card waits for the solver.
    Part(Box<FinishedPart>, Card),
    Searching(Box<Find<S>>),
    /// A step to the next stage ended with an error.
    Failed,
}

impl<S> Stage<S> {
    fn new(
        problem: &mut PartProblem,
        density: &js_sys::Float32Array,
        level: f64,
        load: usize,
    ) -> Result<Self, Failure> {
        let density = copied(density)?;
        let part = FinishedPart {
            part: problem.take()?,
            load,
            density: try_collect(density.into_iter().map(f64::from))?,
            level,
        };
        Ok(Self::Part(Box::new(part), None))
    }

    fn accelerate(&mut self, set: Function, solve: Function) {
        if let Self::Part(_, card) = self {
            *card = Some(Box::new(Graphics { set, solve }));
        }
    }

    /// Places the part first, and then solves for one force each time. What is found at the end
    fn step<T>(
        &mut self,
        start: impl FnOnce(FinishedPart, Card) -> Result<Find<S>, JobError>,
        step: impl FnOnce(&mut Find<S>) -> Result<Option<T>, JobError>,
    ) -> Result<Option<T>, Failure> {
        match std::mem::replace(self, Self::Failed) {
            Self::Part(part, card) => {
                *self = Self::Searching(Box::new(start(*part, card)?));
                Ok(None)
            }
            Self::Searching(mut search) => {
                let found = step(&mut search)?;
                *self = Self::Searching(search);
                Ok(found)
            }
            Self::Failed => Err(Failure(JobError::BadInput("this job has failed before".into()))),
        }
    }
}

#[wasm_bindgen]
pub struct FindBucklingJob {
    id: u32,
    stage: Stage<Buckling>,
    found: Option<Bucklings>,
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
            stage: Stage::new(problem, density, level, load)?,
            found: None,
        })
    }

    /// As in `OptimizationJob`
    pub fn accelerate(&mut self, set: Function, solve: Function) {
        self.stage.accelerate(set, solve);
    }

    pub fn step(&mut self) -> Result<bool, Failure> {
        let cx: &Context<'_> = &context(self.id);
        self.found = self
            .stage
            .step(|part, card| part.buckling(card, cx), |search| search.step(cx))?;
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
        let found = self.found.iter().flat_map(|found| &found.all);
        found.map(|one| one.factor).collect()
    }

    pub fn at_most(&self) -> Option<f64> {
        self.found.as_ref()?.at_most
    }

    pub fn thickness(&self, number: usize) -> Option<f64> {
        self.found.as_ref()?.all.get(number)?.thickness
    }

    /// Three values for each node of the grid
    pub fn shape(&self, number: usize) -> Result<Float32Array, Failure> {
        let one = self.found.as_ref().and_then(|found| found.all.get(number));
        float32(one.map_or(&[], |one| one.shape.as_flattened()))
    }

    /// One value for each node of the grid
    pub fn strain(&self, number: usize) -> Result<Float32Array, Failure> {
        let one = self.found.as_ref().and_then(|found| found.all.get(number));
        float32(one.map_or(&[], |one| &one.strain))
    }
}

#[wasm_bindgen]
pub struct FindFrequenciesJob {
    id: u32,
    stage: Stage<Vibrations>,
    found: Vec<Vibration>,
}

#[wasm_bindgen]
impl FindFrequenciesJob {
    /// Takes the part out of `problem`, and out of `pulls` the faces of the `masses`, as in [`swinging_of`]. `mass_density`: per volume. `density`: of
    /// each node of the grid
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        problem: &mut PartProblem,
        density: &js_sys::Float32Array,
        level: f64,
        load: usize,
        mass_density: f64,
        masses: &[f64],
        pulls: &mut PartProblem,
    ) -> Result<Self, Failure> {
        let mut stage = Stage::new(problem, density, level, load)?;
        if let Stage::Part(finished, _) = &mut stage {
            finished.part.swinging = Some(swinging_of(mass_density, masses, pulls)?);
        }
        Ok(Self {
            id,
            stage,
            found: vec![],
        })
    }

    /// As in `OptimizationJob`
    pub fn accelerate(&mut self, set: Function, solve: Function) {
        self.stage.accelerate(set, solve);
    }

    pub fn step(&mut self) -> Result<bool, Failure> {
        let cx: &Context<'_> = &context(self.id);
        let found = self
            .stage
            .step(|part, card| part.vibrations(card, cx), |search| search.step(cx))?;
        let is_end = found.is_some();
        self.found = found.unwrap_or_default();
        Ok(is_end)
    }

    pub fn fraction(&self) -> f64 {
        match &self.stage {
            Stage::Searching(search) => search.fraction(),
            _ => 0.0,
        }
    }

    /// Of the vibrations found, the slowest first
    pub fn frequencies(&self) -> Vec<f64> {
        self.found.iter().map(|one| one.frequency).collect()
    }

    /// Of all the mass, the share that swings along when the supports are shaken along x, y and z
    pub fn moving(&self, number: usize) -> Vec<f64> {
        self.found.get(number).map_or(vec![], |one| one.moving.to_vec())
    }

    /// Three values for each node of the grid
    pub fn shape(&self, number: usize) -> Result<Float32Array, Failure> {
        float32(self.found.get(number).map_or(&[], |one| one.shape.as_flattened()))
    }
}
