//! Small cubes near the material only, which move along with it: one optimization takes over from another.

use super::{PartInGrid, Run, Start, View, spare};
use crate::place::{Acts, Placed, place, symmetry};
use std::ops::{Deref, DerefMut};
use topo_core::accelerator::Accelerator;
use topo_core::job::{Context, JobError, try_collect};
use topo_core::opt::{Kept, Near, Optimization, Remains, State};
use topo_core::problem::Parameters;
use topo_core::symmetry::Symmetry;

/// After every so many iterations it is determined anew which cubes are near the material.
const RENEWED: usize = 10;
/// The small cubes near the material start with at most this β, as a design with a larger one hardly moves any more: in trials the part got
/// 2 % heavier.
pub(super) const SOFT: f64 = 2.0;

/// Without one only while other cells take over, and after an error in that.
pub(super) struct Current(pub(super) Option<Optimization>);

impl Current {
    pub(super) fn take(&mut self) -> Result<Remains, JobError> {
        let job = self.0.take();
        job.map(Optimization::into_state)
            .ok_or_else(|| JobError::BadInput("this run has failed before".into()))
    }
}

impl Deref for Current {
    type Target = Optimization;

    fn deref(&self) -> &Optimization {
        self.0.as_ref().expect("a run is over after an error")
    }
}

impl DerefMut for Current {
    fn deref_mut(&mut self) -> &mut Optimization {
        self.0.as_mut().expect("a run is over after an error")
    }
}

pub(super) struct Around {
    pub(super) small: Small,
    pub(super) reach: f64,
    /// Before these everything is computed.
    pub(super) from: usize,
    /// The number of iterations after which it was determined last what is near
    pub(super) renewed: Option<usize>,
}

/// What it takes to place the small cubes, more than once
pub(super) struct Small {
    pub(super) part: PartInGrid,
    pub(super) symmetry: Symmetry,
    /// Of the whole run
    pub(super) parameters: Parameters,
    pub(super) keeps_best: bool,
}

impl Small {
    pub(super) fn place(&self, cx: &Context<'_>) -> Result<Placed, JobError> {
        let Self {
            part,
            symmetry,
            parameters,
            ..
        } = self;
        let mut placed = place(
            &part.surface,
            &part.grid,
            part.material,
            &part.conditions,
            Some(symmetry),
            cx,
        )?
        .split(&part.together, &part.weights, part.worst)?;
        spare(
            &mut placed.problem,
            &part.surface,
            None,
            &part.grid,
            &part.conditions,
            parameters.max_stress.map(|_| parameters.filter_radius),
            cx,
        )?;
        Ok(placed)
    }

    pub(super) fn start(
        &self,
        Placed { inside, problem, acts }: Placed,
        from: Option<State>,
        near: Option<Near>,
        kept: Option<Kept>,
    ) -> Result<(Optimization, Acts), JobError> {
        let Self {
            part,
            symmetry,
            parameters,
            keeps_best,
        } = self;
        let mut job = match near {
            Some(near) => Optimization::near_material(&part.grid, inside, problem, symmetry, *parameters, from, near)?,
            None => Optimization::on_symmetric_grid(&part.grid, Some(inside), problem, symmetry, *parameters, from)?,
        };
        if *keeps_best {
            job.keep_best(kept)?;
        }
        Ok((job, acts.mirrored(&part.grid, symmetry)?))
    }
}

impl Run {
    /// With small cubes from the start: the run goes on from one that had them already, or cannot have large ones.
    pub(super) fn around(
        part: PartInGrid,
        mut start: Start,
        from: usize,
        reach: f64,
        cx: &Context<'_>,
    ) -> Result<Self, JobError> {
        let symmetry = symmetry(
            &part.surface,
            &part.conditions,
            &part.together,
            &part.chosen,
            part.mirror_each,
            cx,
        )?;
        start.take_half(&part.conditions, &part.grid, &symmetry)?;
        let Start {
            parameters,
            from: state,
            keeps_best,
            kept,
            ..
        } = start;
        let small = Small {
            part,
            symmetry,
            parameters,
            keeps_best,
        };
        let (job, acts) = small.start(small.place(cx)?, state, Some(Near::Design), kept)?;
        Ok(Self {
            job: Current(Some(job)),
            view: View::of(&small.part.grid, &small.symmetry),
            acts: Some(acts),
            finer: None,
            around: Some(Around {
                small,
                reach,
                from,
                renewed: None,
            }),
        })
    }

    /// Whether the last iteration also took the time to change the cells.
    pub fn changed_cells(&self) -> bool {
        let changed = self.around.as_ref().and_then(|around| around.renewed);
        changed.is_some_and(|after| self.job.state().iterations == after + 1)
    }

    /// Determines anew which cells are near the material, if it is time to.
    pub(super) fn renew(&mut self, cx: &Context<'_>) -> Result<(), JobError> {
        let Some(Around {
            small,
            reach,
            from,
            renewed,
        }) = &mut self.around
        else {
            return Ok(());
        };
        let iterations = self.job.state().iterations;
        let is_due = iterations >= *from && iterations.is_multiple_of(RENEWED);
        if !is_due || *renewed == Some(iterations) || iterations >= small.parameters.max_iterations {
            return Ok(());
        }
        let mut physical = try_collect(self.job.densities(cx)?.iter().map(|x| *x as f32))?;
        // The result may be the best design, which then is analyzed on these cells.
        if let Some(kept) = self.job.kept() {
            for (here, kept) in physical.iter_mut().zip(&kept.physical) {
                *here = here.max(*kept as f32);
            }
        }
        let near = Near::Material {
            physical,
            reach: *reach,
            goes_on: true,
        };
        let placed = small.place(cx)?;
        // Two solvers at a time would take twice the memory.
        let (state, kept, accelerator) = self.job.take()?;
        *renewed = Some(iterations);
        let (job, acts) = small.start(placed, Some(state), Some(near), kept)?;
        self.put(job, acts, accelerator);
        Ok(())
    }

    pub(super) fn put(&mut self, mut job: Optimization, acts: Acts, accelerator: Option<Box<dyn Accelerator>>) {
        if let Some(accelerator) = accelerator {
            job.accelerate(accelerator);
        }
        self.acts = Some(acts);
        self.job = Current(Some(job));
    }
}
