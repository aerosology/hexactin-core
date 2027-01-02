//! The slowest natural vibrations of a finished part in a grid of cubes, and how it moves with each: K u = ω² M u with the stiffness K and the
//! masses M. The search finds the largest 1 / ω² first.

use super::{Acts, Moving, loose, with_material};
use crate::at_part::AtPart;
use crate::discretization::Grid;
use crate::eigen::{Found, Search};
use crate::job::{Context, JobError};
use crate::masses::{Bearers, Masses};
use crate::opt::Optimization;
use crate::opt::vibration::frequency_of;
use crate::symmetry::{Loads, Mirrored};
use crate::vector::dot;

/// Of values that are 0 but for rounding, relative to the first, nothing moves.
const NOTHING: f64 = 1e-6;

/// The masses of the material and those on it
struct Swinging {
    own: Masses,
    carried: Masses,
    bearers: Bearers,
    kinds: Vec<Mirrored>,
}

impl Acts for Swinging {
    fn on(&self, cx: &Context<'_>, kind: usize, u: &[f64]) -> Result<Vec<f64>, JobError> {
        let mut forces = self.own.on(cx.pool, u)?;
        self.bearers.add(cx, &self.carried, &self.kinds[kind], u, &mut forces)?;
        Ok(forces)
    }
}

#[derive(Clone, Debug)]
pub struct Vibration {
    pub frequency: f64,
    /// Which of the [kinds](Optimization::kinds) of movements
    pub kind: usize,
    /// For each node of the grid, and 0 beside the part
    pub shape: Vec<f64>,
    /// Of all the mass, the share that swings along when the supports are shaken along x, y and z: 0 to 1, and over all vibrations at most 1
    pub moving: [f64; 3],
}

/// The search for the lowest frequencies
pub struct Vibrations {
    part: Moving<Swinging>,
    search: Search,
    /// Of all that is computed
    mass: f64,
}

impl Vibrations {
    /// Of the part that is solid where the `density`, one value for each node of the `grid`, exceeds `level`, with the contacts under the first
    /// load. The `job` is one on this grid, which may be a share of the part, with [masses](crate::problem::Problem::swinging).
    pub fn new(
        cx: &Context<'_>,
        mut job: Optimization,
        grid: &Grid,
        (density, level): (Vec<f64>, f64),
        wanted: usize,
    ) -> Result<Self, JobError> {
        let volumes = job.place_density(cx, density, level)?;
        let Some(masses) = job.vibration.take() else {
            return Err(JobError::BadInput("the mass per volume is missing".into()));
        };
        let (_, nodes) = with_material(grid, &volumes.in_cells)?;
        let at = AtPart::new(nodes, grid.node_count())?;
        let (own, bearers, carried) = masses.of_material(&volumes.of_nodes, &at)?;
        drop((masses, volumes));
        let kinds = job.kinds().to_vec();
        let copies = 1 << kinds[0].iter().flatten().count();
        let mass = own.iter().sum::<f64>() + carried.iter().map(|one| one.mass).sum::<f64>() / f64::from(copies);
        let acts = Swinging {
            own: Masses::new(own, &[], &[])?,
            carried: Masses::new(vec![], &bearers.places, &carried)?,
            bearers,
            kinds,
        };
        let part = Moving { job, at, acts };
        let others = part.smooth(grid)?;
        let search = Search::new(cx, &part, (wanted, 0.0), vec![], &others)?;
        Ok(Self { search, part, mass })
    }

    /// Solves for one force. Those found at the end, the slowest first
    pub fn step(&mut self, cx: &Context<'_>) -> Result<Option<Vec<Vibration>>, JobError> {
        let Some(found) = self.search.step(cx, &mut self.part)? else {
            return Ok(None);
        };
        let first = found.first().map_or(0.0, |one| one.value);
        let moves = found.into_iter().filter(|one| one.value > NOTHING * first);
        moves
            .map(|one| self.vibration(cx, one.by_1()))
            .collect::<Result<_, _>>()
            .map(Some)
    }

    fn vibration(&mut self, cx: &Context<'_>, Found { value, kind, shape }: Found) -> Result<Vibration, JobError> {
        let forces = self.part.acts.on(cx, kind, &shape)?;
        let swings = dot(cx.pool, &shape, &forces);
        let whole = self.part.of_all(cx, &shape)?;
        let number = self.part.number(kind);
        if !self.part.job.is_carried(cx, number, &whole, swings / value)? {
            return Err(loose());
        }
        // What moves against its image beyond a plane cancels out.
        let like = self.part.job.kinds()[kind];
        let cancels =
            |along: usize| (0..3).any(|d| like[d].is_some_and(|like| (like == Loads::Reversed) != (d == along)));
        // (φ · M e)² / (φ · M φ) with a movement e of everything by 1 along one axis
        let moving = [0, 1, 2].map(|along| {
            if cancels(along) {
                return 0.0;
            }
            let all: f64 = forces.iter().skip(along).step_by(3).sum();
            all * all / (self.mass * swings)
        });
        Ok(Vibration {
            frequency: frequency_of(value),
            kind,
            shape: whole,
            moving,
        })
    }

    /// Those of the grid that are at the part
    pub fn nodes(&self) -> &[u32] {
        &self.part.at.nodes
    }

    /// As [`Optimization::kinds`]
    pub fn kinds(&self) -> &[Mirrored] {
        self.part.job.kinds()
    }
}
