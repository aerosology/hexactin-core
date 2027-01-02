//! What swings with a part: its own mass, and those of devices on its faces.

use super::{Acts, FaceCondition, refuse_loads};
use crate::scan::bad;
use crate::vector::Vec3;
use topo_core::job::JobError;
use topo_core::masses::Component;
use topo_core::problem::{self, Problem};

/// A mass on faces of the part that it does not stiffen
#[derive(Clone, Debug)]
pub struct Mass {
    pub mass: f64,
    /// Its center of gravity
    pub at: Vec3,
    /// A force of 1 along x, in total, on its faces: what acts on a node is the share of that.
    pub pull: FaceCondition,
}

#[derive(Clone, Debug)]
pub struct Swinging {
    /// Mass per volume of the material
    pub density: f64,
    pub masses: Vec<Mass>,
}

impl Swinging {
    pub fn check(&self) -> Result<(), JobError> {
        if !(self.density.is_finite() && self.density > 0.0) {
            return bad("the mass per volume has to be above zero");
        }
        let is_sound = |one: &Mass| one.mass.is_finite() && one.mass >= 0.0 && one.at.iter().all(|x| x.is_finite());
        if !self.masses.iter().all(is_sound) {
            return bad("a mass must not be below zero, and needs a place");
        }
        Ok(())
    }
}

/// Which forces act together and how much each group counts, as in [`PartInGrid`](crate::run::PartInGrid)
#[derive(Clone, Copy)]
pub(crate) struct Together<'a> {
    pub groups: &'a [Vec<usize>],
    pub weights: &'a [f64],
    pub worst: bool,
    pub swinging: Option<&'a Swinging>,
}

pub(crate) fn is_load(condition: &FaceCondition) -> bool {
    match condition {
        FaceCondition::Within { condition, .. } => is_load(condition),
        FaceCondition::Force { force, .. } | FaceCondition::ForceAt { force, .. } => *force != [0.0; 3],
        _ => false,
    }
}

impl Together<'_> {
    /// What has to be placed: the `conditions`, and the pulls of the masses after them
    pub fn with_pulls(self, conditions: &[FaceCondition]) -> Vec<FaceCondition> {
        let masses = self.swinging.iter().flat_map(|swinging| &swinging.masses);
        let pulls = masses.map(|one| one.pull.clone());
        conditions.iter().cloned().chain(pulls).collect()
    }

    /// Of placing [them](Together::with_pulls), for somebody who knows the pulls as masses only
    pub fn told(conditions: &[FaceCondition], why: JobError) -> JobError {
        let JobError::BadInput(what) = &why else {
            return why;
        };
        if what.starts_with("all forces act on") && !conditions.iter().any(is_load) {
            return JobError::BadInput("all masses are on faces that are held, where they do not swing".into());
        }
        let parts = what
            .strip_prefix("condition ")
            .and_then(|rest| rest.split_once(" (force)"));
        let of_mass =
            parts.and_then(|(number, rest)| Some((number.parse::<usize>().ok()?.checked_sub(conditions.len())?, rest)));
        match of_mass {
            Some((number, rest)) if number > 0 => JobError::BadInput(format!("mass {number}{rest}")),
            _ => why,
        }
    }

    /// Divides what was placed for [`Together::with_pulls`] into the loads and the masses.
    pub fn split(self, conditions: &[FaceCondition], acts: &mut Acts, problem: &mut Problem) -> Result<(), JobError> {
        let Self {
            groups,
            weights,
            worst,
            swinging,
        } = self;
        let Some(Swinging { density, masses }) = swinging else {
            return acts.split(problem, groups, weights, worst);
        };
        // The pulls are not for anybody else.
        refuse_loads(0, |n| n < conditions.len(), |_| false, groups)?;
        let mut all = groups.to_vec();
        if all.is_empty() {
            all.push((0..conditions.len()).filter(|n| is_load(&conditions[*n])).collect());
        }
        let loads = all.len();
        all.extend((0..masses.len()).map(|n| vec![conditions.len() + n]));
        acts.split(problem, &all, weights, worst)?;
        acts.keep_loads(loads);
        let size = problem.fixed.len();
        let carried = problem.load[size * loads..].chunks_exact(size).zip(masses);
        let carried = carried.map(|(pull, one)| {
            let along = pull.as_chunks::<3>().0.iter().map(|f| f[0]);
            Component {
                mass: one.mass,
                at: one.at,
                shares: (0u32..).zip(along).filter(|(_, share)| *share > 0.0).collect(),
            }
        });
        problem.swinging = Some(problem::Swinging {
            density: *density,
            carried: carried.collect(),
        });
        if problem
            .swinging
            .iter()
            .flat_map(|s| &s.carried)
            .any(|one| one.shares.is_empty())
        {
            return bad("a mass is not joined to the part");
        }
        problem.load.truncate(size * loads);
        problem.load.shrink_to_fit();
        if problem.body_force.len() > 1 {
            problem.body_force.truncate(loads);
        }
        Ok(())
    }
}
